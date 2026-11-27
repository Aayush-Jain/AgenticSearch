"""Team variants in the graph: the TeamTask built from the plan, spawned agents folded into the
run, RRF over reports (or the root's report), gateway retries and resume onto the same team job."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from conftest import CORPUS, FakeCoordinator, make_plan, result_for

from sid_contracts import TeamAgent, TeamResult, TeamTask, WorkerTask
from sid_orchestrator import Deps, FakeTeamRunner, FakeWorkerRunner, GatewayUnavailable, Orchestrator, RunConfig, sqlite_checkpointer
from sid_orchestrator.coordinator import d_query
from sid_orchestrator.runners import GatewayTeamRunner

Q = "Which award-winning director was born in a river city and later founded a film school?"


def _agent(task: TeamTask, agent_id: str, query: str, parent: str | None = None, docs: list[str] | None = None) -> TeamAgent:
    wt = WorkerTask(run_id=task.run_id, task_id=agent_id, query=query, corpus_id=task.corpus_id, profile=task.agent_profile)
    return TeamAgent(
        agent_id=agent_id,
        label=agent_id,
        parent=parent,
        depth=0 if parent is None else 1,
        query=query,
        focus=None if parent is None else f"focus of {agent_id}",
        spawned=parent is not None,
        state="done",
        turns=3,
        result=result_for(wt, docs),
    )


def _team(task: TeamTask, agents: list[TeamAgent], status: str = "ok") -> TeamResult:
    return TeamResult(
        run_id=task.run_id,
        team_id=task.team_id,
        attempt=task.attempt,
        status=status,  # type: ignore[arg-type]
        stop_reason="all_done",
        agent_profile=task.agent_profile,
        agents=agents,
    )


def replicate_behaviour(task: TeamTask) -> TeamResult:
    return _team(task, [_agent(task, a.name, a.query) for a in task.agents])


def spawn_behaviour(task: TeamTask) -> TeamResult:
    root = task.agents[0]
    return _team(
        task,
        [
            _agent(task, root.name, root.query, docs=["root-a", "shared"]),
            _agent(task, "root.1", d_query(task.question, "focus of root.1"), parent="root", docs=["kid-a", "shared"]),
        ],
    )


async def _run(variant: str, team_runner: FakeTeamRunner, coordinator: FakeCoordinator | None = None, saver=None, **kw):  # type: ignore[no-untyped-def]
    cfg = RunConfig(variant=variant, corpus_id=CORPUS, **kw)  # type: ignore[arg-type]
    deps = Deps(FakeWorkerRunner(result_for), coordinator, team_runner)
    return await Orchestrator(deps, saver).run(f"r-{variant}", Q, cfg, query_id="q1")


async def test_e_c_runs_one_team_job_over_replicated_agents() -> None:
    runner = FakeTeamRunner(replicate_behaviour)
    out = await _run("E-C", runner)
    [task] = runner.calls
    assert task.request_id == "r-E-C/team/a1" and task.agent_profile == "tsearch-team"
    assert [a.name for a in task.agents] == ["w0", "w1", "w2"] and {a.query for a in task.agents} == {Q}
    assert task.collab.enabled and task.collab.share_on == ["save", "finalize"] and task.spawn.max_agents == 3
    assert out.status == "ok" and out.team is not None and out.team.agents[0].result is None
    assert {r.task_id for r in out.results} == {"w0", "w1", "w2"}
    assert {s for f in out.fused for s in f.sources} == {"w0", "w1", "w2"}
    assert any(e["kind"] == "team_done" and e["agents"] == 3 for e in out.events)


async def test_e_d1_uses_planner_foci() -> None:
    coord = FakeCoordinator(make_plan("birthplace on a river", "film school founder"))
    runner = FakeTeamRunner(replicate_behaviour)
    await _run("E-D1", runner, coord)
    assert sorted(a.query for a in runner.calls[0].agents) == sorted([d_query(Q, "birthplace on a river"), d_query(Q, "film school founder")])
    assert {a.focus for a in runner.calls[0].agents} == {"birthplace on a river", "film school founder"}


async def test_f_spawned_agents_join_tasks_results_and_fusion() -> None:
    runner = FakeTeamRunner(spawn_behaviour)
    out = await _run("F", runner)
    [task] = runner.calls
    assert [a.name for a in task.agents] == ["root"] and task.spawn.enabled and task.spawn.style == "peer"
    assert [t.task_id for t in out.tasks] == ["root", "root.1"]
    assert out.tasks[1].focus == "focus of root.1" and out.tasks[1].profile == "tsearch-team"
    assert out.fused[0].doc_id == "shared" and set(out.fused[0].sources) == {"root", "root.1"}
    assert out.team is not None and sum(a.spawned for a in out.team.agents) == 1


async def test_tree_fusion_uses_the_root_report_only() -> None:
    out = await _run("F-tree", FakeTeamRunner(spawn_behaviour))
    assert [f.doc_id for f in out.fused] == ["root-a", "shared"]
    assert all(f.sources == ["root"] for f in out.fused)


async def test_tree_fusion_falls_back_to_all_reports_when_the_root_is_empty() -> None:
    def behaviour(task: TeamTask) -> TeamResult:
        team = spawn_behaviour(task)
        team.agents[0].result.ranked = []  # type: ignore[union-attr]
        return team

    out = await _run("F-tree", FakeTeamRunner(behaviour))
    assert {f.doc_id for f in out.fused} == {"kid-a", "shared"}
    assert any(e["kind"] == "root_report_empty" for e in out.events)


async def test_gateway_outage_retries_as_new_team_attempts() -> None:
    def down(task: TeamTask) -> TeamResult:
        if task.attempt < 2:
            raise GatewayUnavailable("connection refused")
        return replicate_behaviour(task)

    runner = FakeTeamRunner(down)
    out = await _run("E-C", runner, max_attempts=2)
    assert [t.request_id for t in runner.calls] == ["r-E-C/team/a1", "r-E-C/team/a2"]
    assert out.status == "ok" and any(e["kind"] == "gateway_unavailable" for e in out.events)

    always = FakeTeamRunner(lambda t: (_ for _ in ()).throw(GatewayUnavailable("down")))
    failed = await _run("E-C", always, max_attempts=2)
    assert failed.status == "failed" and all(r.error == "gateway_unavailable" for r in failed.results)


async def test_gateway_team_runner_submits_and_long_polls() -> None:
    task = RunConfig(variant="E-C", corpus_id=CORPUS)
    team_task = TeamTask(run_id="r", question=Q, corpus_id=CORPUS, agent_profile="tsearch-team", agents=[{"name": "w0", "query": Q}])
    done = _team(team_task, [_agent(team_task, "w0", Q)])
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        job = {"request_id": team_task.request_id, "task": team_task.model_dump(mode="json"), "submitted_at": 1.0}
        if request.method == "POST":
            return httpx.Response(202, json=job | {"status": "queued"})
        if len(seen) < 3:
            return httpx.Response(200, json=job | {"status": "running"})
        return httpx.Response(200, json=job | {"status": "done", "result": done.model_dump(mode="json")})

    runner = GatewayTeamRunner("http://gw", poll_s=0.01, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    result = await runner.run(team_task)
    assert result == done and task.kind == "team"
    assert seen[0] == ("POST", "http://gw/v1/teams")
    assert seen[1] == ("GET", "http://gw/v1/teams/r/team/a1?wait_s=0.01") and len(seen) == 3


class Crash(BaseException):
    """Stands in for the process dying while the team job runs."""


async def test_resume_resubmits_the_identical_team_task(tmp_path: Path) -> None:
    db = tmp_path / "ckpt.sqlite"

    def crash(task: TeamTask) -> TeamResult:
        raise Crash()

    first = FakeTeamRunner(crash)
    async with sqlite_checkpointer(db) as saver:
        with pytest.raises(Crash):
            await _run("F", first, saver=saver)
    second = FakeTeamRunner(spawn_behaviour)
    async with sqlite_checkpointer(db) as saver:
        out = await _run("F", second, saver=saver)
    assert first.calls == second.calls and second.calls[0].request_id == "r-F/team/a1"
    assert out.status == "ok" and [t.task_id for t in out.tasks] == ["root", "root.1"]
    async with sqlite_checkpointer(db) as saver:
        again = FakeTeamRunner(spawn_behaviour)
        assert (await _run("F", again, saver=saver)) == out and again.calls == []
