"""The unchanged upstream harness driven by scripted tool calls (no model server needed)."""

from __future__ import annotations

import gzip
import json
import time

from conftest import CORPUS, FakeSearch, ScriptedLLM, doc_for, tool, turn

from sid_contracts import WorkerTask
from sid_gateway.instrumentation import SessionControl
from sid_gateway.session import SessionRunner

REASON = "contributes the key entity fact"
SUMMARY = "Searched five angles on alpha and found one solid supporting chunk for it."
GOAL = "Find direct evidence for the beta constraint."


def _runner(settings, profiles, llm: ScriptedLLM, search: FakeSearch) -> SessionRunner:
    return SessionRunner(
        settings,
        profiles,
        {CORPUS.corpus_id: CORPUS},
        llm_factory=lambda profile, slot, ledger: llm,
        search_factory=lambda corpus_id: search,
    )


def _task(**kw) -> WorkerTask:
    return WorkerTask(run_id="run-1", task_id="t1", query="Which alpha satisfies beta?", corpus_id="toy-v1", **kw)


def test_save_then_finalize_across_rounds(settings, profiles):
    searches = [tool("search_corpus", query=f"q{i}", top_k=3) for i in range(1, 6)]
    save = tool(
        "save_and_advance",
        saved_chunks=[{"chunk_id": doc_for("q1", 0), "reason": REASON}],
        drop_from_saved=[],
        covered_concepts=["alpha"],
        unresolved_concepts=["beta"],
        round_summary=SUMMARY,
        next_round_goal=GOAL,
    )
    final = tool(
        "finalize_ranking",
        ranking=[
            {"chunk_id": doc_for("q1", 0), "reason": REASON},
            {"chunk_id": doc_for("q6", 1), "reason": REASON},
        ],
        covered_concepts=["alpha", "beta"],
        unresolved_concepts=[],
    )
    llm = ScriptedLLM([turn(*searches), turn(save), turn(tool("search_corpus", query="q6", top_k=3)), turn(final)])
    search = FakeSearch()
    result = _runner(settings, profiles, llm, search).run(_task(), slot_id=1, control=SessionControl(), queue_ms=5.0)

    assert result.status == "ok" and result.finalized and result.termination_reason == "finalized"
    assert [c.chunk_id for c in result.ranked] == [doc_for("q1", 0), doc_for("q6", 1)]
    assert result.ranked[0].canonical_id == f"toy-v1:{doc_for('q1', 0)}"
    assert result.save_and_advance_count == 1 and result.total_search_calls == 6
    assert result.covered_concepts == ["alpha", "beta"] and result.unresolved_concepts == []
    assert result.usage.model_calls == 4 and result.usage.search_calls == 6
    assert result.slot_id == 1 and result.queue_ms == 5.0
    assert all("save_and_advance" in tools for tools in llm.seen_tools)
    trace = json.loads(gzip.decompress(open(result.trace_ref, "rb").read()))
    assert trace["result"]["termination_reason"] == "finalized"
    assert len(trace["ledger"]["search"]) == 6


def test_ranked_chunks_carry_tsearch_reasons(settings, profiles):
    searches = [tool("search_corpus", query=f"q{i}", top_k=3) for i in range(1, 6)]
    save = tool(
        "save_and_advance",
        saved_chunks=[
            {"chunk_id": doc_for("q1", 0), "reason": "saved: names the alpha entity"},
            {"chunk_id": doc_for("q2", 0), "reason": "saved: dates the beta event"},
        ],
        drop_from_saved=[],
        covered_concepts=["alpha"],
        unresolved_concepts=["beta"],
        round_summary=SUMMARY,
        next_round_goal=GOAL,
    )
    final = tool(
        "finalize_ranking",
        ranking=[
            {"chunk_id": doc_for("q1", 0), "reason": "final: confirms alpha and beta together"},
            {"chunk_id": doc_for("q2", 0), "reason": ""},
            {"chunk_id": doc_for("q6", 1), "reason": "final: the beta constraint"},
        ],
        covered_concepts=["alpha", "beta"],
        unresolved_concepts=[],
    )
    llm = ScriptedLLM([turn(*searches), turn(save), turn(tool("search_corpus", query="q6", top_k=3)), turn(final)])
    result = _runner(settings, profiles, llm, FakeSearch()).run(_task(), 0, SessionControl(), 0.0)
    reasons = {c.chunk_id: c.reason for c in result.ranked}
    assert reasons[doc_for("q1", 0)] == "final: confirms alpha and beta together"
    assert reasons[doc_for("q6", 1)] == "final: the beta constraint"
    assert reasons.get(doc_for("q2", 0), "saved: dates the beta event") == "saved: dates the beta event"
    assert all(c.retrieval_query for c in result.ranked)


def test_rejected_finalize_then_accepted(settings, profiles):
    reject = tool(
        "finalize_ranking",
        ranking=[{"chunk_id": doc_for("q1", 0), "reason": REASON}],
        covered_concepts=["a"],
        unresolved_concepts=["b", "c"],
    )
    accept = tool(
        "finalize_ranking",
        ranking=[{"chunk_id": doc_for("q1", 0), "reason": REASON}],
        covered_concepts=["a", "b"],
        unresolved_concepts=["c"],
    )
    llm = ScriptedLLM([turn(tool("search_corpus", query="q1", top_k=2)), turn(reject), turn(accept)])
    result = _runner(settings, profiles, llm, FakeSearch()).run(_task(), 0, SessionControl(), 0.0)
    assert result.finalized and result.finalize_reject_count == 1
    assert result.unresolved_concepts == ["c"]


def test_free_text_loop_falls_back_to_seen_chunks(settings, profiles):
    llm = ScriptedLLM([turn(tool("search_corpus", query="q1", top_k=3)), turn(content="hmm"), turn(content="hmm")])
    result = _runner(settings, profiles, llm, FakeSearch()).run(_task(), 0, SessionControl(), 0.0)
    assert result.status == "ok" and not result.finalized
    assert result.termination_reason == "free_text_loop"
    assert [c.chunk_id for c in result.ranked] == [doc_for("q1", i) for i in range(3)]


def test_cancel_stops_before_next_model_call(settings, profiles):
    control = SessionControl()
    control.cancel_event.set()
    llm = ScriptedLLM([turn(tool("search_corpus", query="q1", top_k=3))])
    result = _runner(settings, profiles, llm, FakeSearch()).run(_task(), 0, control, 0.0)
    assert result.status == "cancelled" and result.termination_reason == "llm_error"
    assert llm.seen_tools == [] and result.ranked == []


def test_deadline_is_cooperative(settings, profiles):
    control = SessionControl(deadline=time.monotonic() - 1)
    result = _runner(settings, profiles, ScriptedLLM([]), FakeSearch()).run(_task(deadline_s=1), 0, control, 0.0)
    assert result.status == "deadline_exceeded"


def test_recall20_profile_is_declared_deviation(profiles):
    assert profiles["recall20"].config.max_results == 20
    assert profiles["reference"].config.max_results == 10
    assert profiles["reference"].hash != profiles["recall20"].hash
