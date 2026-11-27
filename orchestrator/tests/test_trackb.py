"""Track B in the orchestrator: the TB variants, TB-coord's workers as one-agent gateway teams, and
the coordinator recording its calls (unseeded, without llama.cpp fields) for training."""

from __future__ import annotations

import json

import httpx
import pytest
from conftest import CORPUS, result_for
from test_graph import Q, _deep_parts, cfg
from test_team_graph import _agent, _team

from sid_contracts import WorkerTask
from sid_orchestrator import Deps, FakeTeamRunner, FakeWorkerRunner, Orchestrator, QwenCoordinator
from sid_orchestrator.graph import solo_team
from sid_orchestrator.variants import VariantDef, resolve


def test_tb_variants_resolve() -> None:
    swarm, nomsg, coord = resolve("TB-swarm"), resolve("TB-nomsg"), resolve("TB-coord")
    assert swarm.team is not None and swarm.team.agent_profile == "qwen4b-tb" and swarm.team.collab.enabled
    assert nomsg.team is not None and not nomsg.team.collab.enabled and nomsg.team.spawn.max_agents == 4
    assert resolve("TB-swarm-warm").team.agent_profile == "qwen4b-tb-warm"  # type: ignore[union-attr]
    assert coord.kind == "planned" and coord.worker_profile == "qwen4b-tb-searcher" and coord.deep_assess is not None
    assert resolve("TB-width").team.n_agents == 4 and resolve("TB-single").team.spawn.max_agents == 1  # type: ignore[union-attr]


def test_worker_profile_is_only_for_worker_variants() -> None:
    with pytest.raises(ValueError, match="worker_profile"):
        VariantDef.model_validate({"name": "x", "kind": "bm25", "worker_profile": "qwen4b-tb-searcher"})


def _solo(task):  # type: ignore[no-untyped-def]
    a = task.agents[0]
    return _team(task, [_agent(task, a.name, a.query)])


async def test_tb_coord_runs_every_worker_as_a_one_agent_team() -> None:
    coord, docs = _deep_parts()
    teams, workers = FakeTeamRunner(_solo), FakeWorkerRunner(result_for)
    out = await Orchestrator(Deps(workers, coord, teams, docs)).run("r-tb", Q, cfg("TB-coord", max_agents=3), query_id="q1")
    assert workers.calls == [] and [t.team_id for t in teams.calls] == ["w0", "w1", "w2", "f0"]
    first = teams.calls[0]
    assert first.agent_profile == "qwen4b-tb-searcher" and [a.name for a in first.agents] == ["w0"]
    assert first.agents[0].focus == "birthplace on a river" and not first.collab.enabled
    assert not first.spawn.enabled and first.spawn.max_agents == 1
    assert out.status == "ok" and {r.task_id for r in out.results} == {"w0", "w1", "w2", "f0"}
    assert len(docs.calls[0]) == 5 and len(coord.reads) == 5  # 5 passages, one chunk each


async def test_solo_team_without_the_agent_is_an_error_result() -> None:
    task = WorkerTask(run_id="r", task_id="w0", query=Q, corpus_id=CORPUS, profile="qwen4b-tb-searcher")
    out = await solo_team(FakeTeamRunner(lambda t: _team(t, [], status="error")), task, "qwen4b-tb-searcher")
    assert out.status == "error" and out.error == "no_agent_result" and out.task_id == "w0"


def _coordinator(**kw):  # type: ignore[no-untyped-def]
    bodies: list[dict] = []
    reply = {"rationale": "r", "num_agents": 1, "assignments": [{"focus": "aaa", "rationale": ""}]}
    choice = {"index": 0, "message": {"role": "assistant", "content": json.dumps(reply)}, "finish_reason": "stop",
              "logprobs": {"content": [{"token": "token_id:5", "logprob": -0.1, "top_logprobs": []}]}}  # fmt: skip

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [choice], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    return QwenCoordinator("http://p/v1", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kw), bodies


async def test_recording_coordinator_keeps_messages_and_choice_and_sends_no_seed() -> None:
    coord, bodies = _coordinator(model="tb-policy", seed=None, record=True, llamacpp_hints=False)
    plan, call = await coord.plan("question", cap=3)
    assert plan is not None and call.ok
    assert "seed" not in bodies[0] and "cache_prompt" not in bodies[0] and bodies[0]["logprobs"] is True
    [rec] = coord.records
    assert rec["kind"] == "plan" and rec["ok"] and rec["messages"] == bodies[0]["messages"]
    assert rec["choice"]["logprobs"]["content"][0]["token"] == "token_id:5"

    plain, bodies = _coordinator()
    await plain.plan("question", cap=3)
    assert bodies[0]["seed"] == 0 and bodies[0]["cache_prompt"] is True and "logprobs" not in bodies[0] and plain.records == []
