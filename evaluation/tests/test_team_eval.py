"""Team rows in evaluation: collaboration/spawn metrics, preflight, manifest pins, C-matched:<variant>
and the compare cost columns."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_scoring import CORPUS, DS, REGISTRY, worker

from sid_contracts import RunManifest, TeamAgent, TeamDelivery, TeamEvent, TeamMessage, TeamResult, TeamTask, WorkerTask
from sid_eval import compare, runner
from sid_eval.runner import ExperimentSpec, PINNED_IF_RECORDED, _check_manifest, matched_counts, preflight, run_config, variant_config
from sid_eval.scoring import aggregate, score_query
from sid_orchestrator import Deps, FakeTeamRunner, FakeWorkerRunner, Orchestrator, RunConfig


def _ev(seq: int, t: float, kind: str, agent: str | None = None, **data) -> TeamEvent:  # type: ignore[no-untyped-def]
    return TeamEvent(seq=seq, t=t, kind=kind, agent=agent, data=data)


def team_behaviour(task: TeamTask) -> TeamResult:
    def agent(agent_id: str, parent: str | None = None, abstained: bool = False) -> TeamAgent:
        wt = WorkerTask(run_id=task.run_id, task_id="w0" if agent_id == "root" else "w1", query="q", corpus_id=CORPUS)
        res = worker(wt).model_copy(update={"task_id": agent_id})
        if abstained:
            res = res.model_copy(update={"ranked": []})
        return TeamAgent(agent_id=agent_id, parent=parent, depth=0 if parent is None else 1, query="q", spawned=parent is not None, state="done", abstained=abstained, result=res)

    # root ranks d1,d2,d3 and retrieves d9; root.1 ranks d2,d4,d77. root.1 tells root about d4 and d9.
    msg = TeamMessage(msg_id="m1", seq=0, sender="root.1", sender_attempt=1, sender_turn=2, recipients=["root"], kind="model",
                      body="look for monastery records near d4", doc_ids=["d4", "d9"], created_at=100.0)  # fmt: skip
    late = TeamMessage(msg_id="m2", seq=1, sender="root", sender_attempt=1, sender_turn=3, recipients=["root.1"], kind="report",
                       body="final ranking: d1", doc_ids=["d1"], created_at=101.0)  # fmt: skip
    events = [
        _ev(0, 99.0, "team_start"),
        _ev(1, 99.5, "spawn", "root", child="root.1"),
        _ev(2, 99.6, "spawn_refused", "root", reason="the team is full (2 of 2 agents)"),
        _ev(3, 99.7, "spawn_refused", "root", reason="the task duplicates root's focus"),
        _ev(4, 100.0, "message", "root.1", msg_id="m1", recipient_turns={"root": 2}),
        _ev(5, 100.5, "message_undeliverable", "root", to=["root.1"]),
        _ev(6, 101.0, "message", "root", msg_id="m2", recipient_turns={"root.1": 4}),
        _ev(7, 102.0, "agent_cancel", "root.1", reason="parent_done"),
        _ev(8, 102.25, "agent_done", "root.1", queries=[[1, "alpha"], [2, "Beta  gamma"]]),
        _ev(9, 103.0, "agent_done", "root", queries=[[1, "beta gamma"], [4, "monastery records"]]),
    ]
    return TeamResult(
        run_id=task.run_id,
        team_id=task.team_id,
        attempt=task.attempt,
        status="ok",
        stop_reason="all_done",
        agent_profile=task.agent_profile,
        agents=[agent("root"), agent("root.1", parent="root")],
        messages=[msg, late],
        deliveries=[TeamDelivery(msg_id="m1", recipient="root", recipient_attempt=1, turn=4, mode="tool_result", delivered_at=101.5)],
        events=events,
    )


async def test_team_metrics_from_a_team_row() -> None:
    out = await Orchestrator(Deps(FakeWorkerRunner(worker), None, FakeTeamRunner(team_behaviour))).run(
        "r", "question", RunConfig(variant="F", corpus_id=CORPUS), query_id="q1"
    )
    rec = score_query("q1", out.model_dump(mode="json"), DS, REGISTRY)
    assert rec["n_agents"] == 2 and rec["messages_sent"] == 2 and rec["deliveries"] == 1
    assert rec["delivered_rate"] == 0.5 and rec["undeliverable"] == 2  # one refused send + m2 never delivered
    assert rec["delivery_lag_turns"] == 1 and rec["delivery_lag_s"] == 1.5
    assert rec["team_unique_docs"] == 6 and rec["unique_docs_per_agent"] == 4.0
    assert rec["pairwise_overlap"] == pytest.approx(2 / 6)
    assert rec["dup_query_rate"] == 0.5  # "beta gamma" ran by both agents
    assert rec["uptake_rate"] == 1.0  # root searched "monastery records" after m1 arrived at turn 4
    assert rec["ranked_from_messages"] == 0 and rec["useful_messages"] == 1  # m1 names d9 (relevant)
    assert rec["spawns"] == 1 and rec["spawn_refusals"] == 2 and rec["refusal_kinds"] == {"cap": 1, "duplicate": 1}
    assert rec["child_unique_top10"] == 2 and rec["child_unique_relevant_top10"] == 0  # d4, d77
    assert rec["max_depth"] == 1 and rec["admission_violations"] == 0 and rec["cancel_latency_ms"] == 250.0
    agg = aggregate([rec])
    assert agg["team_rows"] == 1 and agg["mean_messages_sent"] == 2 and agg["admission_violations"] == 0
    assert agg["refusal_kinds"] == {"cap": 1, "duplicate": 1} and agg["team_stop"] == {"all_done": 1}
    assert "recall@10_lead" not in rec  # no cited ids recorded (tool-report agents)


@pytest.mark.parametrize(("cited", "recall", "n"), [(["d9", "d3"], 0.5, 2), ([], 0.0, 0)])
async def test_lead_only_recall_scores_the_roots_cited_documents(cited: list[str], recall: float, n: int) -> None:
    def behaviour(task: TeamTask) -> TeamResult:
        result = team_behaviour(task)
        root = result.agents[0]
        res = root.result.model_copy(update={"cited_ids": cited})  # type: ignore[union-attr]
        return result.model_copy(update={"agents": [root.model_copy(update={"result": res}), *result.agents[1:]]})

    out = await Orchestrator(Deps(FakeWorkerRunner(worker), None, FakeTeamRunner(behaviour))).run(
        "r", "question", RunConfig(variant="F-tree", corpus_id=CORPUS), query_id="q1"
    )
    rec = score_query("q1", out.model_dump(mode="json"), DS, REGISTRY)
    assert rec["recall@10"] == 0.5 and rec["recall@10_lead"] == recall and rec["lead_cited"] == n  # team: d1
    agg = aggregate([rec])
    assert agg["mean_recall@10_lead"] == recall and agg["mean_lead_cited"] == n


INFO = {
    "slots": 3,
    "llm": {"total_slots": 3, "model_alias": "t-tech/T-Search"},
    "team_relay": False,
    "profiles": {"reference": {"config": {"model": "t-tech/T-Search"}}},
    "agent_profiles": {
        "tsearch-team": {"loop": "tsearch", "model": "t-tech/T-Search", "base_url": None},
        "searchswarm-sid": {"loop": "generic", "model": "SearchSwarm/SearchSwarm-30B-A3B", "base_url": None},
    },
}


def test_preflight_checks_slots_profile_model_and_concurrency() -> None:
    f = RunConfig(variant="F", corpus_id=CORPUS)
    assert preflight("F", f, INFO, None) == 1
    assert preflight("B", RunConfig(variant="B", corpus_id=CORPUS), INFO, None) == 2
    with pytest.raises(SystemExit, match="exceeds slots // team slots = 1"):
        preflight("F", f, INFO, 2)
    with pytest.raises(SystemExit, match="--parallel 2"):
        preflight("B", RunConfig(variant="B", corpus_id=CORPUS), INFO | {"llm": {"total_slots": 2}}, None)
    with pytest.raises(SystemExit, match="serves 't-tech/T-Search'"):
        preflight("F-ss", RunConfig(variant="F-ss", corpus_id=CORPUS), INFO, None)
    swapped = INFO | {"llm": {"total_slots": 3, "model_alias": "SearchSwarm/SearchSwarm-30B-A3B"}}
    with pytest.raises(SystemExit, match="harness profile reference expects 't-tech/T-Search'"):
        preflight("B", RunConfig(variant="B", corpus_id=CORPUS), swapped, None)
    assert preflight("F-ss", RunConfig(variant="F-ss", corpus_id=CORPUS), swapped, None) == 1
    with pytest.raises(SystemExit, match="needs 3 gateway slots"):
        preflight("F", f, INFO | {"slots": 2, "llm": {"total_slots": 2}}, None)
    relay = INFO | {"slots": 1, "llm": {"total_slots": 1}, "team_relay": True}
    assert preflight("F", f, relay, None) == 1
    two = RunConfig(variant="F", corpus_id=CORPUS, max_agents=2)
    assert preflight("F", two, INFO | {"slots": 6, "llm": {"total_slots": 6}}, None) == 3
    round_start = RunConfig.model_validate(
        {"variant": "F-ss", "corpus_id": CORPUS, "team": {**RunConfig(variant="F-ss", corpus_id=CORPUS).team.model_dump(), "collab": {"enabled": True, "delivery": "round_start"}}}
    )
    with pytest.raises(SystemExit, match="round_start"):
        preflight("F-ss", round_start, INFO, None)
    with pytest.raises(SystemExit, match="no agent profile"):
        preflight("F-ss-tree", RunConfig(variant="F-ss-tree", corpus_id=CORPUS), INFO, None)


def test_tree_team_slots_leave_out_the_waiting_root() -> None:
    ws = RunConfig(variant="F-ws-tree", corpus_id=CORPUS, max_agents=101)
    assert (ws.team_cap, ws.team_slots) == (101, 10)
    info = INFO | {
        "slots": 10,
        "llm": {"total_slots": 10, "model_alias": "WideSeek-R1/WideSeek-R1-4b"},
        "agent_profiles": {"wideseek-native": {"loop": "generic", "model": "WideSeek-R1/WideSeek-R1-4b", "base_url": None}},
    }
    assert preflight("F-ws-tree", ws, info, None) == 1
    with pytest.raises(SystemExit, match="needs 10 gateway slots"):
        preflight("F-ws-tree", ws, info | {"slots": 9, "llm": {"total_slots": 9, "model_alias": "WideSeek-R1/WideSeek-R1-4b"}}, None)
    assert RunConfig(variant="F-tree", corpus_id=CORPUS).team_slots == 2
    assert RunConfig(variant="E-C", corpus_id=CORPUS).team_slots == 3


def test_planned_variants_default_to_one_query_per_wave_of_slots() -> None:
    for variant in ("D1", "D2-deep"):
        assert preflight(variant, RunConfig(variant=variant, corpus_id=CORPUS), INFO, None) == 1  # 3 agents, 3 slots
    assert preflight("D1", RunConfig(variant="D1", corpus_id=CORPUS), INFO | {"slots": 6, "llm": {"total_slots": 6}}, None) == 2


def test_d2_deep_reuses_complete_d1_rows_and_records_its_own_prompts() -> None:
    spec = ExperimentSpec("e", "toy", "s")
    deep, d2 = variant_config(spec, "D2-deep", CORPUS), variant_config(spec, "D2", CORPUS)
    assert "reused from D1" in deep["first_wave"] and deep["deep_assess"]["docs"] == 5
    assert "first_wave" not in d2 and "deep_assess" not in d2
    assert runner.prompts_hash(True) != runner.prompts_hash(False)

    tasks = [{"task_id": "w0", "focus": "a"}, {"task_id": "w1", "focus": "b"}]
    results = [worker(WorkerTask(run_id="e/D1/q1", task_id=t["task_id"], query="q", corpus_id=CORPUS)).model_dump(mode="json") for t in tasks]
    row = {"run_id": "e/D1/q1", "plan": {"num_agents": 2}, "plan_source": "qwen", "tasks": tasks, "results": results}
    seeds, seed = runner.reusable_wave(row)  # type: ignore[misc]
    assert [r.task_id for r in seeds] == ["w0", "w1"] and seed == {"plan": {"num_agents": 2}, "plan_source": "qwen", "tasks": tasks, "from": "e/D1/q1"}
    assert runner.reusable_wave(row | {"results": results[:1]}) is None  # a worker missing
    assert runner.reusable_wave(row | {"exception": "boom"}) is None
    lost = [results[0], results[1] | {"error": "gateway_unavailable"}]
    assert runner.reusable_wave(row | {"results": lost}) is None and runner.reusable_wave(None) is None


def _manifest(gateway: dict) -> RunManifest:  # type: ignore[type-arg]
    return RunManifest(experiment_id="e", created_at="now", variant="F", variant_config={"variant": "F"}, dataset={}, gateway=gateway,
                       search={}, coordinator={}, orchestrator={}, hardware={}, code={})  # fmt: skip


def test_new_manifest_pins_apply_once_recorded(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    old = _manifest({"slots": 3})
    path.write_text(json.dumps(old.model_dump(mode="json")))
    _check_manifest(path, _manifest({"slots": 3, "served_model": {"sha256": "a"}, "agent_profile": {"hash": "x"}}))

    path.unlink()
    _check_manifest(path, _manifest({"slots": 3, "served_model": {"sha256": "a"}, "agent_profile": {"hash": "x"}}))
    for section, key in PINNED_IF_RECORDED[:2]:
        changed = {"slots": 3, "served_model": {"sha256": "a"}, "agent_profile": {"hash": "x"}} | {key: {"sha256": "b"}}
        with pytest.raises(SystemExit, match=f"{section}.{key} changed"):
            _check_manifest(path, _manifest(changed))


def test_a_model_added_to_the_lock_does_not_block_a_resume(tmp_path: Path) -> None:
    tsearch = {"role": "tsearch", "sha256": "a"}
    lock = {"llama_cpp": {"release": "b1"}, "artifacts": [tsearch]}
    path = tmp_path / "manifest.json"
    _check_manifest(path, _manifest({"slots": 3, "models": lock}))
    _check_manifest(path, _manifest({"slots": 3, "models": {**lock, "artifacts": [tsearch, {"role": "searchswarm", "sha256": "s"}]}}))
    for changed in ({**lock, "artifacts": [{"role": "tsearch", "sha256": "b"}]}, {**lock, "llama_cpp": {"release": "b2"}}):
        with pytest.raises(SystemExit, match="gateway.models changed"):
            _check_manifest(path, _manifest({"slots": 3, "models": changed}))


RUN = {"corpus_id": "bcp-v1", "profile": "reference", "max_agents": 3, "matched_agents": None, "deadline_s": 1800.0, "rrf_k": 60,
       "fused_k": 10, "max_attempts": 3, "dedup_jaccard": 0.8, "assess_evidence_docs": 5, "assess_evidence_chars": 1200}  # fmt: skip
RECORDED = {  # variant_config of runs/bcp-dev manifests, written before the variant registry existed
    "A": {"variant": "A", "backend": "search-svc /rank", "depth": 1000, "query": "raw question"},
    "B": {"variant": "B", **RUN},
    "C": {"variant": "C", **RUN, "w0": "reused from B when B has a model-level result (same raw-question task, i.i.d. rollout)"},
    "C-matched": {"variant": "C-matched", **RUN, "matched_agents": "per-query: number of agents used by D1", "mode": "derive",
                  "derived_from": "C: RRF over workers w0..w{k-1} (i.i.d. raw-question rollouts)"},  # fmt: skip
    "D1": {"variant": "D1", **RUN},
    "D2": {"variant": "D2", **RUN},
}


@pytest.mark.parametrize("variant", sorted(RECORDED))
def test_registry_keeps_recorded_variant_configs_byte_identical(variant: str) -> None:
    spec = ExperimentSpec("bcp-dev", "bcp", "dev:20", max_agents=3, profile="reference", deadline_s=1800.0)
    assert json.dumps(variant_config(spec, variant, "bcp-v1")) == json.dumps(RECORDED[variant])


def test_team_variant_config_records_team_settings_and_overrides() -> None:
    spec = ExperimentSpec("e", "bcp", "dev")
    body = variant_config(spec, "E-C", CORPUS, overrides={"collab.delivery": "next_turn", "max_attempts": 2})
    assert body["team"]["collab"]["delivery"] == "next_turn" and body["overrides"] == {"collab.delivery": "next_turn", "max_attempts": 2}
    assert "team" not in variant_config(spec, "C", CORPUS, overrides={"collab.delivery": "next_turn"})
    cfg = run_config(spec, "C-matched:F", CORPUS, matched=2)
    assert cfg.variant == "C-matched:F" and cfg.matched_agents == 2 and cfg.team is None


def test_c_matched_counts_spawned_agents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    (tmp_path / "e" / "F").mkdir(parents=True)
    for qid, n in (("q1", 1), ("q2", 3), ("q3", 5)):
        tasks = [{"task_id": f"t{i}"} for i in range(n)]
        runner._append(tmp_path / "e" / "F" / "results.jsonl", {"query_id": qid, "tasks": tasks})
    spec = ExperimentSpec("e", "bcp", "dev", max_agents=3)
    assert matched_counts(spec, "C-matched:F", ["q1", "q2", "q3"]) == {"q1": 1, "q2": 3, "q3": 3}
    with pytest.raises(SystemExit, match="needs F results first"):
        matched_counts(spec, "C-matched:F", ["q4"])


async def test_compare_reports_agents_tokens_and_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    monkeypatch.setattr(compare, "load_dataset", lambda name: DS)
    monkeypatch.setattr(compare, "registry_ids", lambda corpus: REGISTRY)
    team = await Orchestrator(Deps(FakeWorkerRunner(worker), None, FakeTeamRunner(team_behaviour))).run(
        "r", "question", RunConfig(variant="F", corpus_id=CORPUS), query_id="q1"
    )
    c = await Orchestrator(Deps(FakeWorkerRunner(worker))).run("c", "question", RunConfig(variant="C", corpus_id=CORPUS, max_agents=2), query_id="q1")
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "experiment.json").write_text(json.dumps({"dataset": "toy", "slice": "dev"}))
    for variant, out in (("C", c), ("F", team)):
        (tmp_path / "e" / variant).mkdir()
        runner._append(tmp_path / "e" / variant / "results.jsonl", out.model_dump(mode="json"))
    text = compare.build_compare(["e:C", "e:F"])
    assert "| Spec | Agents | Model calls | Tokens | Messages |" in text
    assert "| e:C | 2.00 | 6.00 | 2,400 | – |" in text and "| e:F | 2.00 | 6.00 | 2,400 | 2.00 |" in text
