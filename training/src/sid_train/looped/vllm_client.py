"""Managed vLLM OpenAI server + lightweight policy proxy for Looped Qwen3 SFT/RL/Eval.

Runs standard ``vllm serve`` on an internal port (default 8301) with:
  - ``LoopedQwen3ForCausalLM`` (via ``--hf-overrides``)
  - ``--enable-auto-tool-choice --tool-call-parser hermes``
  - ``--enable-lora --max-lora-rank 32`` + runtime LoRA updating
  - ``--enable-prefix-caching`` + ``--enable-sleep-mode`` + ``VLLM_SERVER_DEV_MODE=1``
  - ``--worker-extension-cls sid_train.looped.vllm_worker_ext.LoopedWorkerExtension``

And exposes a thin OpenAI-compatible proxy on port 8300 (mapping ``tb-policy`` -> active
LoRA adapter and optional temperature override) so the existing gateway and orchestrator
work completely unchanged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .config import LOOP_GATE_FILENAME, LoopConfig

log = logging.getLogger("sid_train.looped.vllm_client")


class SimplePolicyProxy:
    """Thin ASGI proxy mapping ``tb-policy`` -> active vLLM model/LoRA + optional temperature."""

    def __init__(self, upstream: str, alias: str = "tb-policy", timeout_s: float = 1800.0) -> None:
        self.upstream = upstream.rstrip("/")
        self.alias = alias
        self.target: str | None = None
        self.temperature: float | None = None
        self.requests = 0
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=15.0))

    def point(self, target: str, temperature: float | None = None) -> None:
        self.target = target
        self.temperature = temperature
        log.info("proxy: %s -> %s (temperature=%s)", self.alias, target, temperature)

    async def aclose(self) -> None:
        await self._client.aclose()

    def rewrite(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.target is None:
            raise RuntimeError("proxy target not set")
        out = dict(body)
        if out.get("model") in (self.alias, None, ""):
            out["model"] = self.target
        if self.temperature is not None:
            out["temperature"] = self.temperature
        return out

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while (await receive())["type"] != "lifespan.shutdown":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
            return
        if scope["type"] != "http":
            return
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body"):
                break
        status, payload = await self.handle(scope["method"], scope["path"], body)
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": payload})

    async def handle(self, method: str, path: str, body: bytes) -> tuple[int, bytes]:
        if path == "/health":
            try:
                r = await self._client.get(f"{self.upstream}/health")
                return r.status_code, r.content or b"{}"
            except httpx.HTTPError as exc:
                return 503, json.dumps({"status": repr(exc)}).encode()
        if path == "/v1/models":
            return 200, json.dumps(
                {"object": "list", "data": [{"id": self.alias, "object": "model", "target": self.target}]}
            ).encode()
        if path == "/v1/chat/completions" and method == "POST":
            try:
                req = self.rewrite(json.loads(body))
            except (ValueError, RuntimeError) as exc:
                return 503, json.dumps({"error": str(exc)}).encode()
            self.requests += 1
            try:
                r = await self._client.post(f"{self.upstream}/v1/chat/completions", json=req)
            except httpx.HTTPError as exc:
                return 502, json.dumps({"error": repr(exc)}).encode()
            return r.status_code, r.content
        return 404, b'{"error": "not found"}'


async def start_proxy(proxy: SimplePolicyProxy, port: int = 8300) -> asyncio.Task[None]:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(proxy, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve(), name="looped-policy-proxy")
    while not server.started:
        if task.done():
            task.result()
        await asyncio.sleep(0.05)
    return task


class ManagedLoopedVLLM:
    """Lifecycle + runtime LoRA / gate / pass-count / sleep controller for ``vllm serve``."""

    def __init__(
        self,
        *,
        base_model: str,
        loop_config: LoopConfig | None,
        vllm_python: str | None = None,
        vllm_port: int = 8301,
        proxy_port: int = 8300,
        max_model_len: int = 12288,
        gpu_memory_utilization: float = 0.82,
        max_lora_rank: int = 32,
        enforce_eager: bool = True,
        log_path: Path | None = None,
        pythonpath: str | None = None,
    ) -> None:
        self.base_model = base_model
        self.loop_config = loop_config
        self.vllm_python = vllm_python or sys.executable
        self.vllm_port = vllm_port
        self.proxy_port = proxy_port
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_lora_rank = max_lora_rank
        self.enforce_eager = enforce_eager
        self.log_path = log_path
        self.pythonpath = pythonpath

        self.upstream = f"http://127.0.0.1:{vllm_port}"
        self.proxy = SimplePolicyProxy(self.upstream, alias="tb-policy")
        self._proxy_task: asyncio.Task[None] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
        self._loaded_loras: list[str] = []
        self._sleeping = False
        self._last_ckpt_dir: Path | None = None
        self._last_lora_name: str | None = None
        self._active_passes: int = loop_config.num_passes if loop_config else 1

    async def start(self, initial_ckpt_dir: Path | None = None, lora_name: str = "init") -> None:
        if self._proxy_task is None:
            self._proxy_task = await start_proxy(self.proxy, self.proxy_port)
        await self._spawn_vllm()
        if initial_ckpt_dir is not None:
            await self.load_checkpoint(initial_ckpt_dir, lora_name=lora_name)
        else:
            self.proxy.point(self.base_model)

    async def _spawn_vllm(self) -> None:
        cmd = [
            self.vllm_python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.base_model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.vllm_port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--enable-lora",
            "--max-lora-rank",
            str(self.max_lora_rank),
            "--max-loras",
            "2",
            "--enable-prefix-caching",
            "--enable-sleep-mode",
            "--disable-log-requests",
        ]
        if self.enforce_eager:
            cmd.append("--enforce-eager")
        if self.loop_config is not None:
            cmd.extend(["--hf-overrides", json.dumps(self.loop_config.to_hf_overrides())])
            cmd.extend(
                ["--worker-extension-cls", "sid_train.looped.vllm_worker_ext.LoopedWorkerExtension"]
            )

        env = os.environ.copy()
        env["VLLM_SERVER_DEV_MODE"] = "1"
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
        env.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        if self.pythonpath:
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{self.pythonpath}:{existing}" if existing else self.pythonpath

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("ab")
            out_dst = self._log_file
        else:
            out_dst = subprocess.DEVNULL

        log.info("starting vLLM server on :%d (looped=%s)", self.vllm_port, self.loop_config is not None)
        self._proc = subprocess.Popen(cmd, env=env, stdout=out_dst, stderr=subprocess.STDOUT)
        self._sleeping = False
        self._loaded_loras.clear()
        await self._wait_ready(timeout_s=360.0)

    async def _wait_ready(self, timeout_s: float = 360.0) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited early with code {self._proc.returncode}")
            try:
                r = await self._http.get(f"{self.upstream}/health")
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2.0)
        raise TimeoutError(f"vLLM server did not become ready within {timeout_s:.0f}s")

    async def reset_prefix_cache(self) -> None:
        r = await self._http.post(f"{self.upstream}/reset_prefix_cache")
        if r.status_code not in (200, 204):
            log.warning("reset_prefix_cache returned %d: %s", r.status_code, r.text[:200])

    async def set_passes(self, num_passes: int) -> None:
        if self.loop_config is None:
            return
        if num_passes == self._active_passes:
            return
        r = await self._http.post(
            f"{self.upstream}/collective_rpc",
            json={"method": "set_active_passes", "args": [str(int(num_passes))]},
        )
        r.raise_for_status()
        await self.reset_prefix_cache()
        self._active_passes = int(num_passes)
        log.info("vLLM active_passes -> %d", self._active_passes)

    async def load_checkpoint(self, ckpt_dir: Path, lora_name: str, temperature: float | None = None) -> None:
        """Hot-load LoRA adapter and (if looped) sidecar ``loop_gate.safetensors``."""
        ckpt_dir = Path(ckpt_dir).resolve()
        # Unload older LoRAs if we're at capacity
        while len(self._loaded_loras) >= 1:
            old = self._loaded_loras.pop(0)
            if old == lora_name:
                try:
                    await self._http.post(f"{self.upstream}/v1/unload_lora_adapter", json={"lora_name": old})
                except httpx.HTTPError:
                    pass
                continue
            try:
                await self._http.post(f"{self.upstream}/v1/unload_lora_adapter", json={"lora_name": old})
            except httpx.HTTPError:
                pass

        r = await self._http.post(
            f"{self.upstream}/v1/load_lora_adapter",
            json={"lora_name": lora_name, "lora_path": str(ckpt_dir)},
        )
        r.raise_for_status()
        self._loaded_loras.append(lora_name)

        gate_file = ckpt_dir / LOOP_GATE_FILENAME
        if self.loop_config is not None and gate_file.exists():
            gr = await self._http.post(
                f"{self.upstream}/collective_rpc",
                json={"method": "reload_loop_gate", "args": [str(gate_file)]},
            )
            gr.raise_for_status()

        await self.reset_prefix_cache()
        self._last_ckpt_dir = ckpt_dir
        self._last_lora_name = lora_name
        self.proxy.point(lora_name, temperature=temperature)

    async def sleep(self) -> None:
        """Release GPU VRAM so PyTorch training gets the full GPU; falls back to stop() if needed."""
        if self._sleeping or self._proc is None:
            return
        try:
            r = await self._http.post(f"{self.upstream}/sleep", params={"level": "1"})
            if r.status_code == 200:
                self._sleeping = True
                log.info("vLLM entered sleep(level=1)")
                return
            log.warning("vLLM sleep returned %d (%s); falling back to process stop", r.status_code, r.text[:200])
        except httpx.HTTPError as exc:
            log.warning("vLLM sleep failed (%r); falling back to process stop", exc)
        await self._stop_vllm_proc()

    async def wake_up(self) -> None:
        """Restore vLLM after PyTorch training finishes."""
        if self._proc is None:
            await self._spawn_vllm()
            if self._last_ckpt_dir is not None and self._last_lora_name is not None:
                await self.load_checkpoint(self._last_ckpt_dir, self._last_lora_name, temperature=self.proxy.temperature)
            if self.loop_config is not None and self._active_passes != self.loop_config.num_passes:
                target_p = self._active_passes
                self._active_passes = self.loop_config.num_passes
                await self.set_passes(target_p)
            return
        if not self._sleeping:
            return
        try:
            r = await self._http.post(f"{self.upstream}/wake_up")
            if r.status_code == 200:
                self._sleeping = False
                log.info("vLLM woke up")
                return
            log.warning("vLLM wake_up returned %d; restarting server", r.status_code)
        except httpx.HTTPError as exc:
            log.warning("vLLM wake_up failed (%r); restarting server", exc)
        await self._stop_vllm_proc()
        await self._spawn_vllm()
        if self._last_ckpt_dir is not None and self._last_lora_name is not None:
            await self.load_checkpoint(self._last_ckpt_dir, self._last_lora_name, temperature=self.proxy.temperature)

    async def _stop_vllm_proc(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                await asyncio.to_thread(self._proc.wait, 20)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                await asyncio.to_thread(self._proc.wait, 10)
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self._sleeping = False
        self._loaded_loras.clear()

    async def close(self) -> None:
        await self._stop_vllm_proc()
        if self._proxy_task is not None:
            self._proxy_task.cancel()
            try:
                await self._proxy_task
            except asyncio.CancelledError:
                pass
            self._proxy_task = None
        await self.proxy.aclose()
        await self._http.aclose()
