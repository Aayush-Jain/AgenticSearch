from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_scoring import CORPUS, worker

from sid_contracts import WorkerTask
from sid_eval.runner import _append, _drop_torn_tail, derive_c_matched, needs_retry, read_results, retry_run_id
from sid_orchestrator import Deps, FakeWorkerRunner, Orchestrator, RunConfig, rrf, sqlite_checkpointer


def test_torn_final_line_is_skipped_and_cut_before_the_next_append(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    _append(path, {"query_id": "q1", "status": "ok"})
    with path.open("a") as f:
        f.write('{"query_id": "q2", "sta')
    assert list(read_results(path)) == ["q1"]
    _drop_torn_tail(path)
    _append(path, {"query_id": "q3", "status": "ok"})
    assert list(read_results(path)) == ["q1", "q3"]
    path.write_text('{"query_id": "q1"\n{"query_id": "q3"}\n')
    with pytest.raises(json.JSONDecodeError):
        read_results(path)


def test_needs_retry_covers_exceptions_and_infrastructure_errors_only() -> None:
    assert needs_retry({"query_id": "q", "exception": "CoordinatorUnavailable()"})
    assert needs_retry({"query_id": "q", "results": [{"error": None}, {"error": "gateway_unavailable"}]})
    assert not needs_retry({"query_id": "q", "results": [{"error": "llm_error"}]})
    assert not needs_retry({"query_id": "q", "status": "partial", "results": [{"error": None}]})


async def test_infra_failed_run_is_retried_under_a_new_run_id(tmp_path: Path) -> None:
    def lost(task: WorkerTask):
        result = worker(task)
        return result.model_copy(update={"status": "error", "error": "gateway_unavailable", "ranked": []})

    cfg = RunConfig(variant="B", corpus_id=CORPUS, max_attempts=1)
    async with sqlite_checkpointer(tmp_path / "ckpt.sqlite") as saver:
        down = Orchestrator(Deps(FakeWorkerRunner(lost)), saver)
        assert await retry_run_id(down, "e/B/q1") == "e/B/q1"
        await down.run("e/B/q1", "question", cfg)
        assert await retry_run_id(down, "e/B/q1") == "e/B/q1/retry1"
        up = Orchestrator(Deps(FakeWorkerRunner(worker)), saver)
        out = await up.run("e/B/q1/retry1", "question", cfg)
        assert out.status == "ok" and await retry_run_id(up, "e/B/q1") == "e/B/q1/retry1"


async def test_derived_c_matched_is_rrf_over_first_k_workers() -> None:
    c = await Orchestrator(Deps(FakeWorkerRunner(worker))).run(
        "e/C/q1", "question", RunConfig(variant="C", corpus_id=CORPUS, max_agents=3), query_id="q1"
    )
    row = c.model_dump(mode="json")
    for k in (1, 2, 3):
        cfg = RunConfig(variant="C-matched", corpus_id=CORPUS, max_agents=3, matched_agents=k)
        derived = derive_c_matched(row, k, cfg, "e/C-matched/q1")
        kept = [r for r in c.results if r.task_id in {f"w{i}" for i in range(k)}]
        assert [t["task_id"] for t in derived["tasks"]] == [f"w{i}" for i in range(k)]
        assert [f["doc_id"] for f in derived["fused"]] == [f.doc_id for f in rrf({r.task_id: r.ranked for r in kept})]
        assert derived["variant"] == "C-matched" and derived["plan_source"] == "derived:C"
    with pytest.raises(ValueError):
        derive_c_matched(row, 4, RunConfig(variant="C-matched", corpus_id=CORPUS, max_agents=4, matched_agents=4), "x")
