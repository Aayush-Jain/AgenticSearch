"""Observation-only wrappers around the harness's LLM and search clients.

The wrappers never alter messages, tool schemas, sampling or search results. Their only
behavioural effect is cooperative stopping: before a new model call (never during one) the
LLM wrapper can return ``(None, None)``, which the harness handles as ``llm_error``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from retriever_agent.clients.llm import extract_reasoning

from sid_contracts import Usage

from .telemetry import TELEMETRY


def prompt_sha256(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    raw = json.dumps({"messages": messages, "tools": tools or []}, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def raw_message(message: Any) -> dict[str, Any]:
    """The model's output as returned: content, reasoning and tool calls with unparsed arguments."""
    return {
        "content": getattr(message, "content", None),
        "reasoning": extract_reasoning(message),
        "tool_calls": [
            {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
            for tc in (getattr(message, "tool_calls", None) or [])
        ],
    }


@dataclass
class SessionControl:
    deadline: float | None = None  # time.monotonic() value
    cancel_event: threading.Event = field(default_factory=threading.Event)
    stop_reason: str | None = None

    def check(self) -> str | None:
        if self.cancel_event.is_set():
            return "cancelled"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "deadline_exceeded"
        return None


@dataclass
class CallLedger:
    model_calls: list[dict[str, Any]] = field(default_factory=list)
    http_calls: list[dict[str, Any]] = field(default_factory=list)
    search_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_sets: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    tags: dict[str, Any] = field(default_factory=dict)  # who is calling, copied into telemetry records

    def tool_set(self, tools: list[dict[str, Any]] | None) -> str:
        """Keeps each distinct tool-schema list once; call records refer to it by this sha256."""
        raw = json.dumps(tools or [], ensure_ascii=False, sort_keys=True, default=str)
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        self.tool_sets.setdefault(sha, copy.deepcopy(tools or []))
        return sha

    def usage(self) -> Usage:
        u = Usage()
        for call in self.model_calls:
            u.model_calls += 1
            u.failed_model_calls += int(call["failed"])
            u.prompt_tokens += call.get("prompt_tokens", 0)
            u.completion_tokens += call.get("completion_tokens", 0)
            u.model_ms += call["ms"]
        for http in self.http_calls:
            t = http.get("timings") or {}
            u.processed_prompt_tokens += int(t.get("prompt_n", 0))
            u.cached_prompt_tokens += int(t.get("cache_n", 0))
            u.draft_tokens += int(t.get("draft_n", 0))
            u.draft_tokens_accepted += int(t.get("draft_n_accepted", 0))
            u.prefill_ms += float(t.get("prompt_ms", 0.0))
            u.decode_ms += float(t.get("predicted_ms", 0.0))
        for call in self.search_calls:
            u.search_calls += 1
            u.search_errors += int(call["error"] is not None)
            u.search_ms += call["ms"]
        return u


class InstrumentedLLM:
    """Implements the harness ``LLMClient`` protocol by delegating to ``OpenAILLMClient``."""

    def __init__(self, inner: Any, control: SessionControl, ledger: CallLedger) -> None:
        self._inner = inner
        self._control = control
        self._ledger = ledger
        self._round_list: list[dict[str, Any]] | None = None
        self._round = 0

    def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[Any | None, Any | None]:
        reason = self._control.check()
        if reason is not None:
            self._control.stop_reason = reason
            return None, None
        if messages is not self._round_list:  # the harness builds a fresh list for every round
            self._round_list, self._round = messages, self._round + 1
        n_messages, sha = len(messages), prompt_sha256(messages, tools)
        started, t0 = time.time(), time.perf_counter()
        message, usage = self._inner.call(messages, tools)
        record: dict[str, Any] = {
            "t": started,
            "ms": (time.perf_counter() - t0) * 1000,
            "failed": message is None,
            "round": self._round,
            "n_messages": n_messages,
            "prompt_sha256": sha,
            "tools": [t["function"]["name"] for t in tools],
            "tools_sha256": self._ledger.tool_set(tools),
        }
        if usage is not None:
            record["prompt_tokens"] = int(getattr(usage, "prompt_tokens", 0) or 0)
            record["completion_tokens"] = int(getattr(usage, "completion_tokens", 0) or 0)
        if message is not None:
            record["tool_calls"] = [tc.function.name for tc in (message.tool_calls or [])]
            record["raw"] = raw_message(message)
        self._ledger.model_calls.append(record)
        return message, usage


class InstrumentedSearch:
    """Implements the harness ``SearchClient`` protocol; results pass through untouched."""

    def __init__(self, inner: Any, ledger: CallLedger) -> None:
        self._inner = inner
        self._ledger = ledger

    def search(self, query: str, top_k: int) -> str:
        t0 = time.perf_counter()
        error: str | None = None
        try:
            out: str = self._inner.search(query, top_k)
            return out
        except Exception as exc:  # the harness retries and surfaces the error to the model
            error = repr(exc)
            raise
        finally:
            self._ledger.search_calls.append(
                {"query": query, "top_k": top_k, "ms": (time.perf_counter() - t0) * 1000, "error": error}
            )


class RecordingTransport(httpx.BaseTransport):
    """Pins chat requests to the session's leased llama-server slot and records server timings.

    ``id_slot`` and ``cache_prompt`` are llama-server scheduling hints; the model input is unchanged.
    The wrapped transport (connection pool) is shared across sessions and owned by the gateway.
    """

    def __init__(
        self,
        inner: httpx.BaseTransport,
        slot_id: int | None | Callable[[], int | None],
        ledger: CallLedger,
        llamacpp_hints: bool = True,
    ) -> None:
        self._inner = inner
        self._slot_id = slot_id  # a callable when the lease can move (team agents yield slots while waiting)
        self._ledger = ledger
        self._hints = llamacpp_hints  # False for vLLM (SID_GATEWAY_LLM_BACKEND=openai): it has no slots

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return self._inner.handle_request(request)
        slot_id = self._slot_id() if callable(self._slot_id) else self._slot_id
        body = json.loads(request.read())
        if not self._hints:
            slot_id = None
        elif slot_id is not None:
            body["id_slot"] = slot_id
        if self._hints:
            body["cache_prompt"] = True
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
        pinned = httpx.Request(request.method, request.url, headers=headers, content=raw, extensions=request.extensions)
        record: dict[str, Any] = {"request_sha256": hashlib.sha256(raw).hexdigest(), "slot_id": slot_id}
        endpoint = f"{request.url.host}:{request.url.port}"
        flight = TELEMETRY.begin(endpoint)
        started, t0 = time.time(), time.perf_counter()
        extra: dict[str, Any] = {}
        try:
            response = self._inner.handle_request(pinned)
            content = response.read()
        except Exception as exc:
            record.update(ms=(time.perf_counter() - t0) * 1000, error=repr(exc))
            self._ledger.http_calls.append(record)
            self._emit(endpoint, body, len(raw), started, flight, record, extra)
            raise
        record.update(ms=(time.perf_counter() - t0) * 1000, status=response.status_code)
        try:
            data = json.loads(content)
            record["timings"] = data.get("timings")
            record["usage"] = data.get("usage")
            choice = (data.get("choices") or [{}])[0]
            record["finish_reason"] = choice.get("finish_reason")
            msg = choice.get("message") or {}
            record["reasoning_chars"] = len(msg.get("reasoning_content") or "")
            record["content_chars"] = len(msg.get("content") or "")
            extra["n_tool_calls"] = len(msg.get("tool_calls") or [])
        except (ValueError, AttributeError, IndexError):
            record["unparsed_response"] = True
        self._ledger.http_calls.append(record)
        self._emit(endpoint, body, len(raw), started, flight, record, extra)
        drop = {b"content-length", b"content-encoding", b"transfer-encoding"}
        resp_headers = [(k, v) for k, v in response.headers.raw if k.lower() not in drop]
        return httpx.Response(
            response.status_code,
            headers=resp_headers,
            content=content,
            request=pinned,
            extensions={k: v for k, v in response.extensions.items() if k != "network_stream"},
        )

    def _emit(
        self,
        endpoint: str,
        body: dict[str, Any],
        size: int,
        started: float,
        flight: Any,
        record: dict[str, Any],
        extra: dict[str, Any],
    ) -> None:
        TELEMETRY.end(endpoint, flight)
        TELEMETRY.emit(
            "llm_calls",
            {
                **self._ledger.tags,
                "endpoint": endpoint,
                "model": body.get("model"),
                "t_start": started,
                "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens"),
                "n_messages": len(body.get("messages") or []),
                "n_tools": len(body.get("tools") or []),
                "request_bytes": size,
                "inflight_start": flight.start,
                "inflight_peak": flight.peak,
                **{k: v for k, v in record.items() if k != "request_sha256"},
                **extra,
            },
        )

    def close(self) -> None:
        """The shared inner pool outlives each session."""
