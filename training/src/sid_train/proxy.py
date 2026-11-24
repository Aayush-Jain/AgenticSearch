"""Policy proxy: a fixed model name in front of ART's vLLM, whose served name changes every step.

ART serves each LoRA checkpoint as ``<model>@<step>``. The gateway profiles (qwen4b-tb*) and the
coordinator ask for ``tb-policy`` at TB_LLM_BASE_URL (this proxy, :8300); the training loop points
the alias at the newest checkpoint after each step, and switches the sampling temperature for
checkpoint evaluations. Nothing else is rewritten: requests and responses pass through unchanged.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

log = logging.getLogger("sid_train.proxy")

Scope = dict[str, Any]


class PolicyProxy:
    def __init__(self, upstream: str, alias: str, api_key: str | None = None, timeout_s: float = 1800.0) -> None:
        self.upstream = upstream.rstrip("/")
        self.alias = alias
        self.api_key = api_key
        self.target: str | None = None
        self.temperature: float | None = None  # None: the request's own (training); set: evaluation
        self.requests = 0
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0))

    def point(self, target: str, temperature: float | None = None) -> None:
        self.target, self.temperature = target, temperature
        log.info("policy proxy: %s -> %s (temperature %s)", self.alias, target, temperature or "as requested")

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def rewrite(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.target is None:
            raise RuntimeError("policy proxy has no checkpoint yet")
        if body.get("model") in (self.alias, None, ""):
            body = {**body, "model": self.target}
        if self.temperature is not None:
            body = {**body, "temperature": self.temperature}
        if body.get("logprobs"):
            body = {
                **body,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
                "nvext": {"extra_fields": ["engine_data"]},
                "chat_template_kwargs": {"preserve_thinking": True, **(body.get("chat_template_kwargs") or {})},
            }
        return body

    async def __call__(self, scope: Scope, receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while (await receive())["type"] != "lifespan.shutdown":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
            return
        if scope["type"] != "http":
            return
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        status, payload = await self.handle(scope["method"], scope["path"], body)
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": payload})

    async def handle(self, method: str, path: str, body: bytes) -> tuple[int, bytes]:
        root = self.upstream.removesuffix("/v1")
        if path == "/health":
            if self.target is None:
                return 503, b'{"status": "no checkpoint yet"}'
            try:
                r = await self._client.get(f"{root}/health", headers=self._headers())
            except httpx.HTTPError as exc:
                return 503, json.dumps({"status": repr(exc)}).encode()
            return r.status_code, r.content or b"{}"
        if path == "/v1/models":
            data = {"object": "list", "data": [{"id": self.alias, "object": "model", "owned_by": "sid-train", "target": self.target}]}
            return 200, json.dumps(data).encode()
        if path == "/v1/chat/completions" and method == "POST":
            try:
                request = self.rewrite(json.loads(body))
            except (ValueError, RuntimeError) as exc:
                return 503, json.dumps({"error": str(exc)}).encode()
            self.requests += 1
            try:
                r = await self._client.post(f"{self.upstream}/chat/completions", json=request, headers=self._headers())
            except httpx.HTTPError as exc:
                return 502, json.dumps({"error": repr(exc)}).encode()
            if r.status_code == 200:
                try:
                    resp_data = r.json()
                    engine_data = ((resp_data.get("nvext") or {}).get("engine_data") or {}) if isinstance(resp_data.get("nvext"), dict) else {}
                    prompt_ids = resp_data.get("prompt_token_ids")
                    if prompt_ids is None and isinstance(engine_data, dict):
                        prompt_ids = engine_data.get("prompt_token_ids")
                    choices = resp_data.get("choices")
                    usage_ct = (resp_data.get("usage") or {}).get("completion_tokens")
                    if isinstance(choices, list) and choices:
                        changed = False
                        for ch in choices:
                            if not isinstance(ch, dict):
                                continue
                            if prompt_ids is not None and "prompt_token_ids" not in ch:
                                ch["prompt_token_ids"] = prompt_ids
                                changed = True
                            if "art_completion_tokens" not in ch:
                                tids = ch.get("token_ids")
                                if isinstance(tids, list):
                                    ch["art_completion_tokens"] = len(tids)
                                    changed = True
                                elif len(choices) == 1 and isinstance(usage_ct, int):
                                    ch["art_completion_tokens"] = usage_ct
                                    changed = True
                        if changed:
                            return r.status_code, json.dumps(resp_data).encode()
                except ValueError:
                    pass
            return r.status_code, r.content
        return 404, b'{"error": "not found"}'


async def serve(proxy: PolicyProxy, port: int) -> asyncio.Task[None]:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(proxy, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve(), name="policy-proxy")
    while not server.started:
        if task.done():
            task.result()
        await asyncio.sleep(0.05)
    return task
