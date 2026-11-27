"""The training loop's ART-free parts: config freezing, question order, warm-start selection and
hint stripping, R0's pool filter, the stop slope, checkpoint digests and pruning, and one offline
episode through the real orchestrator graph (fake gateway) into reward and histories."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import agent_trace, write_trace

from sid_contracts import TeamAgent, TeamResult, WorkerResult
from sid_orchestrator import FakeTeamRunner
from sid_train import settings
from sid_train.evaluate import choose_temperature, slope_per_20, write_filtered_pool
from sid_train.prune import local_checkpoint, manifest, protected_steps, prune, pull_plan, step_digest, verify
from sid_train.rollout import Rollouts, episode_row
from sid_train.runtime import Question, step_questions
from sid_train.settings import REPO_ROOT, TrackB, append_jsonl, arm_dir, freeze_config
from sid_train.train import fork_source, warm_start_of
from sid_train.trajectory import episode_histories
from sid_train.warmstart import fork_hint, select

CFG = TrackB.load()


def test_config_loads_and_arms_resolve():
    assert CFG.arm("r2b").variant == "TB-nomsg" and CFG.arm("r2c").max_agents == 3 and CFG.arm("r1").variant == "TB-swarm"
    assert CFG.proxy_url == "http://127.0.0.1:8300/v1"
    with pytest.raises(SystemExit):
        CFG.arm("r9")


def test_a_run_refuses_a_changed_config(track_b: Path):
    freeze_config(CFG, "r2a")
    freeze_config(CFG, "r2a")
    changed = TrackB({**CFG.raw, "rl": {**CFG["rl"], "learning_rate": 1.0}})
    with pytest.raises(SystemExit, match="changed"):
        freeze_config(changed, "r2a")


def test_step_questions_are_fixed_and_cycle():
    pool = [Question(f"q{i}", "t", {}) for i in range(20)]
    first = [q.qid for q in step_questions(pool, 1, 8)]
    assert len(set(first)) == 8 and [q.qid for q in step_questions(pool, 1, 8)] == first
    seen = [q.qid for s in (1, 2, 3) for q in step_questions(pool, s, 8)]
    assert sorted(set(seen[:20])) == sorted(q.qid for q in pool) and seen[20:] == seen[:4]


def test_fork_hint_strips_to_the_swarm_prompt():
    def body(name: str) -> str:
        lines = (REPO_ROOT / "configs" / "prompts" / "trackb" / name).read_text().splitlines()
        return "\n".join(ln for ln in lines if not ln.strip().startswith("<!--")).strip()

    hint = fork_hint()
    assert hint.startswith("Start by splitting") and "<!--" not in hint
    assert body("tb_system_warm.md").replace("\n\n" + hint, "") == body("tb_system.md")


def test_warm_start_selection():
    rows = [{"qid": q, "attempt": a, "reward": r, "malformed": m, "forks": f, "conversations": [{}]}
            for q, a, r, m, f in [("a", 0, 0.9, 1, 1), ("a", 1, 0.9, 0, 2), ("a", 2, 0.8, 0, 1), ("b", 0, 1.0, 0, 0),
                                  ("c", 0, 0.0, 0, 1), ("d", 0, 0.5, 0, 1)]]  # fmt: skip
    kept = select(rows, keep=10, require_fork=True, per_question=2)
    assert [(r["qid"], r["attempt"]) for r in kept] == [("a", 1), ("a", 0), ("d", 0)]
    assert [r["qid"] for r in select(rows, keep=2, require_fork=False, per_question=1)] == ["b", "a"]


def test_filtered_pool_and_temperature_choice(track_b: Path):
    for qid, recalls in [("easy", [1, 1, 1, 1]), ("never", [0, 0, 0, 0]), ("some", [0.5, 0, 0, 0]), ("most", [1, 1, 1, 0.4])]:
        append_jsonl(arm_dir("r0") / "pool.jsonl", {"qid": qid, "recalls": recalls})
    assert write_filtered_pool(CFG, "r0")["qids"] == ["some", "most"]
    for t, recall in [(0.3, 0.4), (0.7, 0.45), (1.0, 0.45)]:
        append_jsonl(arm_dir("r0") / "evals.jsonl", {"tag": f"sweep-t{t:g}", "temperature": t, "recall": recall})
    assert choose_temperature("r0") == 0.7
    assert json.loads((arm_dir("r0") / "eval_temperature.json").read_text())["temperature"] == 0.7


def test_stop_slope():
    assert slope_per_20([(0, 0.4), (20, 0.5), (40, 0.6)]) is None
    assert slope_per_20([(0, 0.4), (20, 0.5), (40, 0.6), (60, 0.7)]) == pytest.approx(0.1)
    assert slope_per_20([(60, 0.5), (80, 0.5), (100, 0.501), (120, 0.5)]) < 0.005


def _checkpoint(model: str, step: int, payload: bytes = b"w") -> Path:
    d = settings.ART_DIR / CFG["project"] / "models" / model / "checkpoints" / f"{step:04d}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(payload * step)
    (d / "adapter_config.json").write_text("{}")
    return d


def test_prune_deletes_only_verified_unprotected_steps(track_b: Path):
    for s in (0, 1, 20, 21, 40, 41):
        _checkpoint("tb-r2a", s)
    settings.arm_dir("r1").mkdir(parents=True)
    (arm_dir("r1") / "warmstart.json").write_text(json.dumps({"model": "tb-r2a", "step": 1, "start_step": 0}))
    assert warm_start_of(CFG, "tb-r2a")["step"] == 1 and fork_source(CFG, CFG.arm("r2b")) == ("tb-r2a", 1)
    assert protected_steps(CFG, "tb-r2a") == {0, 1, 41}
    digests = manifest(CFG, "r2a")["steps"]
    append_jsonl(arm_dir("r2a") / "evals.jsonl", {"step": 20, "recall": 0.5})
    verified = {"1": digests["1"], "20": digests["20"], "40": "0" * 64, "41": digests["41"]}
    (arm_dir("r2a") / "verified.json").write_text(json.dumps({"steps": verified}))
    dry = prune(CFG, "r2a")
    assert dry["would_delete"] == [20] and dry["digest_mismatch"] == [40] and (track_b / "art").exists()
    done = prune(CFG, "r2a", drop_unevaluated=True, apply=True)
    assert done["deleted"] == [20, 21]
    left = sorted(int(p.name) for p in (settings.ART_DIR / CFG["project"] / "models" / "tb-r2a" / "checkpoints").iterdir())
    assert left == [0, 1, 40, 41]


def test_step_digest_covers_paths_and_contents(tmp_path: Path):
    import hashlib

    d = tmp_path / "0003"
    (d / "sub").mkdir(parents=True)
    (d / "b.bin").write_bytes(b"bb")
    (d / "sub" / "a.json").write_text("{}")
    lines = "".join(f"{p}\t{hashlib.sha256((d / p).read_bytes()).hexdigest()}\n" for p in ("b.bin", "sub/a.json"))
    assert step_digest(d) == hashlib.sha256(lines.encode()).hexdigest()


def test_manifest_reuses_digests_until_a_step_changes(track_b: Path):
    d = _checkpoint("tb-r2a", 2)
    first = manifest(CFG, "r2a")["steps"]["2"]
    cache = json.loads((track_b / "digests.json").read_text())
    cache["tb-r2a/0002"]["digest"] = "cached"
    (track_b / "digests.json").write_text(json.dumps(cache))
    assert manifest(CFG, "r2a")["steps"]["2"] == "cached"
    (d / "optimizer.pt").write_bytes(b"still writing")
    assert manifest(CFG, "r2a")["steps"]["2"] == step_digest(d) != first


def test_host_pull_plan_and_verify(track_b: Path):
    """Local controller side: which steps to copy, then a verified list for the GPU host's prune."""
    import shutil

    for s in (0, 5, 20, 33):
        _checkpoint("tb-r2a", s)
    append_jsonl(arm_dir("r2a") / "evals.jsonl", {"tag": "step0020", "step": 20, "recall": 0.4})
    (arm_dir("r2a") / "manifest.json").write_text(json.dumps(manifest(CFG, "r2a")))
    settings.arm_dir("r1").mkdir(parents=True)
    (arm_dir("r1") / "warmstart.json").write_text(json.dumps({"model": "tb-r2a", "step": 5, "start_step": 0}))
    assert pull_plan(CFG, "r2a") == [0, 5, 20, 33]
    for s in (5, 20):
        shutil.copytree(settings.ART_DIR / CFG["project"] / "models" / "tb-r2a" / "checkpoints" / f"{s:04d}", local_checkpoint("tb-r2a", s))
    (local_checkpoint("tb-r2a", 20) / "adapter_config.json").write_text("{corrupt")
    body = verify(CFG, "r2a")
    assert list(body["steps"]) == ["5"] and body["mismatched"] == [20]
    assert pull_plan(CFG, "r2a") == [0, 20, 33]


async def test_offline_episode_runs_the_graph_and_builds_trajectories(tmp_path: Path):
    traces = {"root": write_trace(tmp_path / "root.json.gz", agent_trace("root", ("r",))),
              "root.1": write_trace(tmp_path / "root.1.json.gz", agent_trace("root.1", ("Error: unknown tool 'x'",)))}  # fmt: skip

    def behaviour(task):  # type: ignore[no-untyped-def]
        def agent(name: str, docs: list[str], parent: str | None = None) -> TeamAgent:
            result = WorkerResult(run_id=task.run_id, task_id=name, attempt=1, corpus_id=task.corpus_id, profile=task.agent_profile,
                                  status="ok", finalized=True, termination_reason="reported", trace_ref=traces[name],
                                  ranked=[{"rank": i, "chunk_id": d, "canonical_id": f"wiki18-v1:{d}", "doc_id": d}
                                          for i, d in enumerate(docs, 1)])  # fmt: skip
            return TeamAgent(agent_id=name, query=task.question, parent=parent, spawned=parent is not None, state="done", result=result)

        agents = [agent("root", ["d1", "x"]), agent("root.1", ["d2"], parent="root")]
        return TeamResult(run_id=task.run_id, team_id=task.team_id, attempt=task.attempt, status="ok", agent_profile=task.agent_profile,
                          agents=agents)  # fmt: skip

    rollouts = Rollouts("http://gw", "http://search", "http://proxy/v1", "tb-policy", "wiki18-v1")
    await rollouts.team_runner.aclose()
    rollouts.team_runner = FakeTeamRunner(behaviour)  # type: ignore[assignment]
    [a, b] = await rollouts.group("track-b/test", "q1", "question", {"d1": 1, "d2": 1}, 2, "TB-swarm", 4, 10, 0.1)
    for client in (rollouts.worker_runner, rollouts.docs, rollouts.http):
        await client.aclose()
    assert a.infra_error is None and a.root == "root" and a.reward is not None
    assert a.reward.recall == 1.0 and a.reward.malformed == 1 and a.reward.reward == pytest.approx(1.0 - 0.1 * 1 / 4)
    assert a.stats()["agents"] == 2 and a.stats()["forks"] == 1 and b.run_id.endswith("/a1")
    built = episode_histories(a.traces, a.root, a.coordinator)
    assert [h.owner for h in built.histories] == ["root", "root", "root.1", "root.1"] and built.trained_calls == 4
    row = episode_row(a)
    assert row["recall"] == 1.0 and "question" not in json.dumps(row)
