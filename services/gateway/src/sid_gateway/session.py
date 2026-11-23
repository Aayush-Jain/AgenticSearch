"""Runs one unchanged ``RetrieverAgent.retrieve()`` session on a leased llama-server slot."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI
from retriever_agent import HttpSearchClient, OpenAILLMClient, RetrievalResult, RetrieverAgent

from sid_contracts import CorpusInfo, RankedChunk, WorkerResult, WorkerTask, canonical_id

from .instrumentation import CallLedger, InstrumentedLLM, InstrumentedSearch, RecordingTransport, SessionControl
from .profiles import Profile
from .settings import GatewaySettings
from .telemetry import TELEMETRY, peak_context

LLMFactory = Callable[[Profile, int | None, CallLedger], Any]
SearchFactory = Callable[[str], Any]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def write_trace(path: Path, trace: dict[str, Any]) -> tuple[str, str]:
    """Writes a gzipped JSON trace atomically: a crash mid-write never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(trace, ensure_ascii=False, default=str).encode("utf-8")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(gzip.compress(raw))
    os.replace(tmp, path)
    return str(path), hashlib.sha256(raw).hexdigest()


def emit_agent_end(ledger: CallLedger, wr: WorkerResult, **extra: Any) -> None:
    TELEMETRY.emit(
        "agents",
        {
            **ledger.tags,
            **extra,
            "status": wr.status,
            "termination": wr.termination_reason,
            "finalized": wr.finalized,
            "rounds": wr.rounds_completed,
            "queue_ms": wr.queue_ms,
            "elapsed_ms": wr.elapsed_ms,
            "peak_context_tokens": peak_context(ledger.http_calls),
            "finish_reasons": [c.get("finish_reason") for c in ledger.http_calls],
            "usage": wr.usage.model_dump(),
        },
    )


def doc_of(chunk_id: str, separator: str | None) -> str:
    if separator and separator in chunk_id:
        return chunk_id.rsplit(separator, 1)[0]
    return chunk_id


def chunk_reasons(result: RetrievalResult) -> dict[str, str]:
    """T-Search's reason per chunk: the saved-set reason, superseded by its finalize_ranking reasons."""
    reasons = {str(s["chunk_id"]): str(s.get("reason") or "") for s in result.persistent_saved_final}
    for message in result.messages:
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") != "finalize_ranking":
                continue
            args = fn.get("arguments") or {}
            try:
                items = (json.loads(args) if isinstance(args, str) else args).get("ranking", [])
            except (ValueError, AttributeError):
                continue
            for item in items if isinstance(items, list) else []:
                if isinstance(item, dict) and item.get("chunk_id") and item.get("reason"):
                    reasons[str(item["chunk_id"])] = str(item["reason"])
    return reasons


class SessionRunner:
    def __init__(
        self,
        settings: GatewaySettings,
        profiles: dict[str, Profile],
        corpora: dict[str, CorpusInfo],
        llm_pool: httpx.BaseTransport | None = None,
        llm_factory: LLMFactory | None = None,
        search_factory: SearchFactory | None = None,
    ) -> None:
        self._settings = settings
        self._profiles = profiles
        self._corpora = corpora
        self._pool = llm_pool
        self._llm_factory = llm_factory or self._openai_llm
        self._search_factory = search_factory or self._http_search
        self._trace_dir = settings.state_dir / "traces"

    # -- default clients: upstream OpenAILLMClient and HttpSearchClient, unmodified

    def _openai_llm(self, profile: Profile, slot_id: int | None, ledger: CallLedger) -> tuple[Any, Callable[[], None]]:
        assert self._pool is not None
        http_client = httpx.Client(
            transport=RecordingTransport(self._pool, slot_id, ledger),
            timeout=httpx.Timeout(self._settings.llm_timeout_s, connect=10.0),
        )

        def factory(**kwargs: Any) -> OpenAI:
            kwargs["timeout"] = self._settings.llm_timeout_s
            return OpenAI(**kwargs, http_client=http_client, max_retries=0)

        client = OpenAILLMClient([self._settings.llm_base_url], profile.config, openai_factory=factory)
        return client, http_client.close

    def _http_search(self, corpus_id: str) -> Any:
        return HttpSearchClient(
            f"{self._settings.search_base_url}/corpora/{corpus_id}", timeout=self._settings.search_timeout_s
        )

    # -- session

    def run(self, task: WorkerTask, slot_id: int | None, control: SessionControl, queue_ms: float) -> WorkerResult:
        profile = self._profiles[task.profile]
        corpus = self._corpora[task.corpus_id]
        ledger = CallLedger(
            tags={"source": "session", "owner": task.request_id, "run_id": task.run_id, "profile": task.profile}
        )
        made = self._llm_factory(profile, slot_id, ledger)
        base_llm, close = made if isinstance(made, tuple) else (made, lambda: None)
        llm = InstrumentedLLM(base_llm, control, ledger)
        search = InstrumentedSearch(self._search_factory(task.corpus_id), ledger)
        agent = RetrieverAgent(profile.config, llm, search)

        t0 = time.perf_counter()
        result: RetrievalResult | None = None
        error: str | None = None
        try:
            result = agent.retrieve(task.query)
        except Exception as exc:  # the harness handles tool/LLM errors itself; this is a last resort
            error = repr(exc)
        finally:
            close()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        trace = {
            "task": task.model_dump(),
            "slot_id": slot_id,
            "profile": profile.describe(),
            "corpus": corpus.model_dump(),
            "stop_reason": control.stop_reason,
            "error": error,
            "ledger": {
                "model": ledger.model_calls,
                "http": ledger.http_calls,
                "search": ledger.search_calls,
                "tool_sets": ledger.tool_sets,
            },
            "result": result.to_dict() if result is not None else None,
        }
        trace_ref, trace_sha = self._write_trace(task, trace)
        wr = self._to_worker_result(
            task, profile, corpus, result, control, ledger, slot_id, queue_ms, elapsed_ms, error, trace_ref, trace_sha
        )
        emit_agent_end(ledger, wr, slots=[slot_id])
        return wr

    def _write_trace(self, task: WorkerTask, trace: dict[str, Any]) -> tuple[str, str]:
        path = self._trace_dir / _safe(task.run_id) / f"{_safe(task.task_id)}-a{task.attempt}.json.gz"
        return write_trace(path, trace)

    @staticmethod
    def _to_worker_result(
        task: WorkerTask,
        profile: Profile,
        corpus: CorpusInfo,
        result: RetrievalResult | None,
        control: SessionControl,
        ledger: CallLedger,
        slot_id: int | None,
        queue_ms: float,
        elapsed_ms: float,
        error: str | None,
        trace_ref: str,
        trace_sha: str,
    ) -> WorkerResult:
        base: dict[str, Any] = dict(
            run_id=task.run_id,
            task_id=task.task_id,
            attempt=task.attempt,
            corpus_id=task.corpus_id,
            corpus_version=corpus.version,
            profile=profile.name,
            profile_hash=profile.hash,
            usage=ledger.usage(),
            slot_id=slot_id,
            queue_ms=queue_ms,
            elapsed_ms=elapsed_ms,
            trace_ref=trace_ref,
            trace_sha256=trace_sha,
        )
        if result is None:
            return WorkerResult(**base, status="error", error=error or "no_result")

        if control.stop_reason is not None:
            status, error = control.stop_reason, control.stop_reason
        elif result.termination_reason == "llm_error":
            status, error = "error", "llm_error"
        else:
            status = "ok"

        coverage = result.final_coverage_declaration or (result.round_summaries[-1] if result.round_summaries else {})
        sep = corpus.chunk_separator
        reasons = chunk_reasons(result)
        ranked = [
            RankedChunk(
                rank=d.rank,
                chunk_id=d.chunk_id,
                canonical_id=canonical_id(task.corpus_id, d.chunk_id),
                doc_id=doc_of(d.chunk_id, sep),
                backend_score=float(d.score),
                retrieval_query=d.retrieval_query,
                reason=reasons.get(d.chunk_id, ""),
                text=d.text,
            )
            for d in result.documents
        ]
        return WorkerResult(
            **base,
            status=status,
            error=error,
            finalized=result.termination_reason == "finalized",
            termination_reason=result.termination_reason,
            ranked=ranked,
            rounds_completed=result.rounds_completed,
            tool_calls=dict(result.tool_call_counts),
            total_search_calls=result.total_search_calls,
            total_search_turns=result.total_search_turns,
            finalize_reject_count=result.finalize_reject_count,
            save_and_advance_count=result.save_and_advance_count,
            search_duplicate_count=result.search_duplicate_count,
            retrieved_docids=list(result.retrieved_docids),
            covered_concepts=list(coverage.get("covered_concepts", [])),
            unresolved_concepts=list(coverage.get("unresolved_concepts", [])),
        )
