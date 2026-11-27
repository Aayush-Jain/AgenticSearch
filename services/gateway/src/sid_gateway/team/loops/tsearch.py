"""A T-Search team agent: the unchanged upstream ``RetrieverAgent.retrieve()`` driven through
``TeamLLM``, on the same harness profile, LLM client and search client path as B/C/D sessions."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from retriever_agent import RetrievalResult, RetrieverAgent

from sid_contracts import WorkerResult

from ...instrumentation import InstrumentedLLM, InstrumentedSearch, SessionControl
from ...session import SessionRunner, chunk_reasons
from ..bus import CANCEL_STATUS
from ..team_llm import TeamLLM

if TYPE_CHECKING:
    from ..context import AgentContext

log = logging.getLogger(__name__)


class _HarnessSearch:
    def __init__(self, corpus: Any) -> None:
        self._corpus = corpus

    def search(self, query: str, top_k: int) -> str:
        out: str = self._corpus.search_json(query, top_k)
        return out


def run(ctx: AgentContext) -> tuple[WorkerResult, dict[str, Any]]:
    rt = ctx.rt
    hp = rt.harness_profile
    assert hp is not None
    made = rt.deps.llm_factory(hp, lambda: ctx.slot, ctx.ledger)
    base_llm, close = made if isinstance(made, tuple) else (made, lambda: None)
    team_llm = TeamLLM(InstrumentedLLM(base_llm, ctx.control, ctx.ledger), ctx, rt.corpus_info.chunk_separator)
    agent = RetrieverAgent(hp.config, team_llm, InstrumentedSearch(_HarnessSearch(rt.corpus), ctx.ledger))

    t0 = time.perf_counter()
    result: RetrievalResult | None = None
    error: str | None = None
    try:
        result = agent.retrieve(ctx.rec.query)
    except Exception as exc:  # the harness handles tool/LLM errors itself; this is a last resort
        log.exception("agent %s crashed", ctx.owner)
        error = repr(exc)
    finally:
        close()
    reasons = chunk_reasons(result) if result is not None else {}
    try:
        team_llm.finish(result, reasons)
    except Exception:  # noqa: BLE001 - sharing is best effort once the agent is done
        log.exception("final share of %s failed", ctx.owner)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    reason = ctx.control.stop_reason
    shim = SessionControl()
    shim.stop_reason = CANCEL_STATUS.get(reason) if reason else None
    wr = SessionRunner._to_worker_result(
        rt.worker_task(ctx.rec),
        hp,
        rt.corpus_info,
        result,
        shim,
        ctx.ledger,
        ctx.slot_history[0] if ctx.slot_history else None,
        rt.queue_ms(ctx),
        elapsed_ms,
        error,
        "",
        "",
    )
    if reason and reason not in CANCEL_STATUS and result is not None:
        wr.status, wr.error, wr.termination_reason = "ok", None, f"stopped:{reason}"
    wr.profile, wr.profile_hash = rt.profile.name, rt.profile.hash
    wr.tool_calls.update({f"team_{k}": v for k, v in team_llm.team_tool_calls.items()})
    extra = {
        "harness_profile": hp.describe(),
        "result": result.to_dict() if result is not None else None,
        "addendum": team_llm.addendum,
        "error": error,
    }
    return wr, extra
