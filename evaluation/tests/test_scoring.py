from __future__ import annotations

from sid_contracts import RankedChunk, Usage, WorkerResult, WorkerTask, canonical_id
from sid_eval.datasets import Dataset
from sid_eval.scoring import aggregate, score_query
from sid_orchestrator import Deps, FakeWorkerRunner, Orchestrator, RunConfig

CORPUS = "toy-v1"
DS = Dataset("toy", CORPUS, {"q1": "question"}, {"q1": {"d1": 1, "d9": 1}}, {"gold": {"q1": {"d1": 1}}})
REGISTRY = {f"d{i}" for i in range(20)}


def worker(task: WorkerTask) -> WorkerResult:
    docs = ["d1", "d2", "d3"] if task.task_id == "w0" else ["d2", "d4", "d77"]
    return WorkerResult(
        run_id=task.run_id,
        task_id=task.task_id,
        attempt=task.attempt,
        corpus_id=CORPUS,
        profile=task.profile,
        status="ok",
        finalized=task.task_id == "w0",
        termination_reason="finalized" if task.task_id == "w0" else "max_rounds",
        ranked=[
            RankedChunk(rank=i, chunk_id=d, canonical_id=canonical_id(CORPUS, d), doc_id=d)
            for i, d in enumerate(docs, 1)
        ],
        retrieved_docids=docs + ["d9"],
        tool_calls={"search": 2, "finalize": 1},
        usage=Usage(model_calls=3, prompt_tokens=1000, completion_tokens=200, cached_prompt_tokens=600),
        elapsed_ms=1000.0,
    )


async def test_graph_output_scores_end_to_end() -> None:
    out = await Orchestrator(Deps(FakeWorkerRunner(worker))).run(
        "r", "question", RunConfig(variant="C", corpus_id=CORPUS, max_agents=2), query_id="q1"
    )
    rec = score_query("q1", out.model_dump(mode="json"), DS, REGISTRY)
    assert rec["recall@10"] == 0.5 and rec["gold_recall@10"] == 1.0
    assert rec["trajectory_recall"] == 1.0
    assert rec["invalid_ids"] == 1
    assert rec["n_agents"] == 2 and rec["workers_finalized"] == 1 and rec["tool_calls"] == {"search": 4, "finalize": 2}
    agg = aggregate([rec])
    assert agg["finalized_rate"] == 0.5 and agg["prefix_cache_rate"] == 0.6 and agg["agent_count_hist"] == {2: 1}


def test_missing_and_failed_queries_score_zero() -> None:
    missing = score_query("q1", None, DS, REGISTRY)
    failed = score_query("q1", {"query_id": "q1", "variant": "B", "status": "failed", "exception": "boom"}, DS, REGISTRY)
    assert missing["recall@10"] == failed["recall@10"] == 0.0
    agg = aggregate([missing, failed])
    assert agg["n_present"] == 1 and not agg["complete"] and agg["recall@10"] == 0.0
