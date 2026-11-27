from __future__ import annotations

from pathlib import Path

import pytest
from conftest import CORPUS, FakeCoordinator, make_plan, result_for

from sid_contracts import AssessDecision, Assignment, WorkerTask
from sid_orchestrator import (
    CoordinatorUnavailable,
    Deps,
    FakeWorkerRunner,
    GatewayUnavailable,
    Orchestrator,
    RunConfig,
    sqlite_checkpointer,
)
from sid_orchestrator.coordinator import CoordinatorCall, d_query
from sid_orchestrator.reading import FakeDocs, chunk_text

Q = "Which award-winning director was born in a river city and later founded a film school?"


def cfg(variant: str, **kw: object) -> RunConfig:
    return RunConfig(variant=variant, corpus_id=CORPUS, **kw)  # type: ignore[arg-type]


async def run(variant: str, coordinator: FakeCoordinator | None = None, runner: FakeWorkerRunner | None = None, **kw):
    runner = runner or FakeWorkerRunner(result_for)
    out = await Orchestrator(Deps(runner, coordinator)).run(f"r-{variant}", Q, cfg(variant, **kw), query_id="q1")
    return out, runner


async def test_variant_b_single_raw_question() -> None:
    out, runner = await run("B")
    assert [t.query for t in runner.calls] == [Q]
    assert out.status == "ok" and out.plan_source == "single"
    assert [f.doc_id for f in out.fused] == [c.doc_id for c in out.results[0].ranked]


async def test_variant_c_replicates_max_agents_and_fuses() -> None:
    out, runner = await run("C", max_agents=4)
    assert sorted(t.task_id for t in runner.calls) == ["w0", "w1", "w2", "w3"]
    assert {t.query for t in runner.calls} == {Q}
    assert len(out.fused) <= 10 and out.fused[0].score >= out.fused[-1].score
    assert out.usage.model_calls == 0 and len(out.results) == 4


async def test_variant_c_reuses_seeded_worker() -> None:
    seed_task = WorkerTask(run_id="r-B", task_id="w0", query=Q, corpus_id=CORPUS)
    seed = result_for(seed_task)
    runner = FakeWorkerRunner(result_for)
    out = await Orchestrator(Deps(runner)).run("r-C", Q, cfg("C"), query_id="q1", seed_results=[seed])
    assert sorted(t.task_id for t in runner.calls) == ["w1", "w2"]
    assert next(r for r in out.results if r.task_id == "w0") == seed
    assert any(e["kind"] == "seeded" and e["from_runs"] == ["r-B"] for e in out.events)
    assert "w0" in {s for f in out.fused for s in f.sources}


async def test_variant_c_matched_uses_d1_count() -> None:
    _, runner = await run("C-matched", max_agents=3, matched_agents=2)
    assert len(runner.calls) == 2


async def test_d1_cap_is_passed_and_queries_use_template() -> None:
    coord = FakeCoordinator(make_plan("birthplace on a river", "film school founder"))
    out, runner = await run("D1", coord, max_agents=5)
    assert coord.plan_caps == [5]
    assert out.plan_source == "qwen" and out.plan is not None and out.plan.num_agents == 2
    assert sorted(t.query for t in runner.calls) == sorted(
        [d_query(Q, "birthplace on a river"), d_query(Q, "film school founder")]
    )
    assert {t.focus for t in runner.calls} == {"birthplace on a river", "film school founder"}


async def test_d1_dedups_near_identical_assignments() -> None:
    coord = FakeCoordinator(make_plan("director born in a river city", "the director born in river city", "film school"))
    out, runner = await run("D1", coord)
    assert len(runner.calls) == 2
    assert any(e["kind"] == "plan_dedup" for e in out.events)


async def test_d1_invalid_plan_falls_back_to_single_raw_question() -> None:
    out, runner = await run("D1", FakeCoordinator(None))
    assert out.plan_source == "fallback" and [t.query for t in runner.calls] == [Q]
    assert any(e["kind"] == "plan_fallback" for e in out.events)


class DownCoordinator(FakeCoordinator):
    async def plan(self, question: str, cap: int):
        raise CoordinatorUnavailable("coordinator unavailable for 600s")


async def test_coordinator_outage_fails_the_run_instead_of_falling_back() -> None:
    with pytest.raises(CoordinatorUnavailable):
        await run("D1", DownCoordinator())


async def test_d2_reserves_one_agent_and_admits_followup() -> None:
    decision = AssessDecision(stop=False, rationale="", followup=Assignment(focus="founding year of the school"))
    coord = FakeCoordinator(make_plan("birthplace on a river", "award history"), decision)
    out, runner = await run("D2", coord, max_agents=3)
    assert coord.plan_caps == [2]
    assert [t.task_id for t in runner.calls][-1] == "f0" and len(runner.calls) == 3
    seen = coord.assess_inputs[0]
    assert seen["remaining"] == 1 and seen["unresolved"] == ["missing clue"] and len(seen["evidence"]) == 5
    doc_id, text = seen["evidence"][0]
    assert text == f"text {doc_id}"
    assert out.assessment is not None and not out.assessment.stop
    assert set(out.fused[0].sources) <= {"w0", "w1", "f0"}
    assert {r.task_id for r in out.results} == {"w0", "w1", "f0"}


async def test_d2_rejects_duplicate_followup_and_honours_stop() -> None:
    dup = AssessDecision(stop=False, followup=Assignment(focus="the birthplace on a river"))
    out, runner = await run("D2", FakeCoordinator(make_plan("birthplace on a river"), dup))
    assert len(runner.calls) == 1 and any(e["kind"] == "followup_duplicate" for e in out.events)
    out, runner = await run("D2", FakeCoordinator(make_plan("a clue"), AssessDecision(stop=True)))
    assert len(runner.calls) == 1 and any(e["kind"] == "assess_stop" for e in out.events)


async def test_d2_with_cap_one_skips_followup() -> None:
    out, runner = await run("D2", FakeCoordinator(make_plan("a clue"), AssessDecision(stop=False)), max_agents=1)
    assert len(runner.calls) == 1 and any(e["kind"] == "cap_hit" for e in out.events)


def test_chunks_keep_line_breaks_and_the_passages_that_match_the_question() -> None:
    text = "intro line\nsecond " + " ".join(f"w{i}" for i in range(18)) + " river city director " + "x " * 10
    assert chunk_text("a b\nc d e", 2, 5, "q") == ["a b", "c d", "e"]
    parts = chunk_text(text, 10, 1, "director born in a river city")
    assert parts == [" ".join(text.split()[20:30])] and "river city director" in parts[0]


class DeepCoordinator(FakeCoordinator):
    """Clue 1 is supported by every chunk that mentions 'river'; clue 2 never is."""

    def __init__(self, plan, decision, clues: list[str] | None = None) -> None:
        super().__init__(plan, decision)
        self._clues = clues
        self.reads: list[tuple[str, str]] = []
        self.deep_inputs: list[dict] = []

    async def clues(self, question):
        return self._clues, CoordinatorCall("clues", self._clues is not None, error=None if self._clues else "schema: no clues")

    async def read(self, question, clues, doc_id, title, passage):
        self.reads.append((doc_id, passage))
        hit = [{"clue": 1, "quote": "born in a river city"}] if "river" in passage else []
        return {"supported": hit, "names": ["Ada Director"] if hit else []}, CoordinatorCall("read", True)

    async def assess_deep(self, question, n_docs, coverage, names, agents, remaining):
        self.deep_inputs.append({"n_docs": n_docs, "coverage": coverage, "names": names, "agents": agents, "remaining": remaining})
        return self._decision, CoordinatorCall("assess", self._decision is not None)


def _deep_parts(first_wave: tuple[str, ...] = ("birthplace on a river", "award history", "film school")):
    decision = AssessDecision(stop=False, rationale="", followup=Assignment(focus="year Ada Director founded the school"))
    coord = DeepCoordinator(make_plan(*first_wave), decision, clues=["born in a river city", "founded a film school"])
    texts = {f"d{i}": "---\ntitle: Doc\n---\n" + "plain " * 1000 + "river city story " * 267 for i in range(50)}
    return coord, FakeDocs(texts)


async def test_d2_deep_reads_documents_in_chunks_and_adds_one_followup_beyond_the_cap() -> None:
    coord, docs = _deep_parts()
    runner = FakeWorkerRunner(result_for)
    out = await Orchestrator(Deps(runner, coord, None, docs)).run("r-deep", Q, cfg("D2-deep", max_agents=3), query_id="q1")
    assert coord.plan_caps == [3] and coord.assess_inputs == []  # full first wave; no brief assessment
    assert [t.task_id for t in runner.calls] == ["w0", "w1", "w2", "f0"] and len(out.tasks) == 4
    assert len(docs.calls) == 1 and len(docs.calls[0]) == 5
    assert len(coord.reads) == 10 and all(not p.startswith("---") for _, p in coord.reads)  # 1,801 words: 2 chunks each
    seen = coord.deep_inputs[0]
    assert seen["remaining"] == 1 and seen["n_docs"] == 5 and seen["names"] == "Ada Director"
    assert '1. born in a river city\n   Supported: [doc ' in seen["coverage"]
    assert "2. founded a film school\n   NOT SUPPORTED" in seen["coverage"]
    assert "- Focus: birthplace on a river\n  Unresolved: missing clue\n  Saved documents: [doc " in seen["agents"]
    reading = next(e for e in out.events if e["kind"] == "assess_reading")
    assert reading["unsupported"] == [2] and reading["chunks"] == 10 and len(reading["support"]["1"]) == 5
    assert any(e["kind"] == "followup_admitted" for e in out.events)
    assert sum(c["kind"] == "read" for c in out.coordinator_usage["calls"]) == 10


async def test_d2_deep_reuses_a_finished_first_wave_without_planning() -> None:
    coord, docs = _deep_parts()
    wave = await Orchestrator(Deps(FakeWorkerRunner(result_for), coord)).run("r-D1", Q, cfg("D1"), query_id="q1")
    seed = {"plan": wave.plan.model_dump(mode="json"), "plan_source": wave.plan_source,  # type: ignore[union-attr]
            "tasks": [t.model_dump(mode="json") for t in wave.tasks], "from": wave.run_id}  # fmt: skip
    runner = FakeWorkerRunner(result_for)
    out = await Orchestrator(Deps(runner, coord, None, docs)).run(
        "r-deep", Q, cfg("D2-deep"), query_id="q1", seed_results=wave.results, seed_plan=seed
    )
    assert coord.plan_caps == [3] and [t.task_id for t in runner.calls] == ["f0"]  # planned once, by D1
    assert out.plan == wave.plan and out.plan_source == "qwen" and {t.run_id for t in out.tasks} == {"r-deep"}
    assert [r for r in out.results if r.task_id != "f0"] == wave.results
    assert any(e["kind"] == "wave_reused" and e["from_run"] == "r-D1" for e in out.events)


async def test_d2_deep_falls_back_to_the_brief_assessment_without_clues() -> None:
    coord, docs = _deep_parts()
    coord._clues = None
    runner = FakeWorkerRunner(result_for)
    out = await Orchestrator(Deps(runner, coord, None, docs)).run("r-deep", Q, cfg("D2-deep"), query_id="q1")
    assert coord.reads == [] and len(coord.assess_inputs) == 1 and coord.assess_inputs[0]["remaining"] == 1
    assert any(e["kind"] == "deep_assess_fallback" for e in out.events) and runner.calls[-1].task_id == "f0"


def test_d1_and_d2_configs_dump_without_the_new_settings() -> None:
    assert "deep_assess" not in cfg("D2").model_dump() and cfg("D2").initial_cap == 2 and cfg("D2").total_cap == 3
    deep = cfg("D2-deep")
    assert deep.model_dump()["deep_assess"]["chunk_words"] == 1000 and deep.initial_cap == 3 and deep.total_cap == 4


async def test_gateway_unavailable_retries_as_new_attempt() -> None:
    def flaky(task: WorkerTask):
        if task.attempt == 1:
            raise GatewayUnavailable("gateway_restart")
        return result_for(task)

    out, runner = await run("B", runner=FakeWorkerRunner(flaky))
    assert [t.attempt for t in runner.calls] == [1, 2]
    assert out.results[0].attempt == 2 and out.tasks[0].attempt == 2 and out.status == "ok"


async def test_exhausted_retries_mark_run_failed_not_dropped() -> None:
    def down(task: WorkerTask):
        raise GatewayUnavailable("503")

    out, runner = await run("C", runner=FakeWorkerRunner(down), max_agents=2, max_attempts=2)
    assert len(runner.calls) == 4 and out.status == "failed" and out.fused == []
    assert all(r.error == "gateway_unavailable" for r in out.results)


async def test_partial_when_one_worker_times_out() -> None:
    def mixed(task: WorkerTask):
        return result_for(task, status="deadline_exceeded") if task.task_id == "w1" else result_for(task)

    out, _ = await run("C", runner=FakeWorkerRunner(mixed))
    assert out.status == "partial" and out.fused


async def test_finished_run_is_returned_from_checkpoint(tmp_path: Path) -> None:
    async with sqlite_checkpointer(tmp_path / "ckpt.sqlite") as saver:
        runner = FakeWorkerRunner(result_for)
        orch = Orchestrator(Deps(runner), saver)
        first = await orch.run("run-1", Q, cfg("C"))
        again = await orch.run("run-1", Q, cfg("C"))
        assert len(runner.calls) == 3 and again == first
        with pytest.raises(ValueError):
            await orch.run("run-1", Q, cfg("C", max_agents=2))
