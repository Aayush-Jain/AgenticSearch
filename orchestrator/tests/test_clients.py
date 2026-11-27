from __future__ import annotations

import json
import time

import httpx
import pytest
from conftest import CORPUS, result_for

from sid_contracts import RetrievalJob, WorkerTask
from sid_orchestrator import (
    CoordinatorUnavailable,
    GatewayUnavailable,
    GatewayWorkerRunner,
    QwenCoordinator,
)

TASK = WorkerTask(run_id="r", task_id="w0", query="q", corpus_id=CORPUS)


def job(status: str, result=None) -> dict:
    return RetrievalJob(
        request_id=TASK.request_id, status=status, task=TASK, submitted_at=time.time(), result=result
    ).model_dump(mode="json")


def gateway(script: list[httpx.Response]) -> tuple[GatewayWorkerRunner, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return script.pop(0)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GatewayWorkerRunner("http://gw", poll_s=0.01, client=client, max_unavailable_s=0.5), seen


async def test_submit_backs_off_on_429_then_long_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sid_orchestrator.runners.asyncio.sleep", _no_sleep)
    done = result_for(TASK)
    runner, seen = gateway(
        [
            httpx.Response(429, headers={"Retry-After": "1"}),
            httpx.Response(202, json=job("queued")),
            httpx.Response(200, json=job("running")),
            httpx.Response(200, json=job("done", done)),
        ]
    )
    assert await runner.run(TASK) == done
    assert [r.method for r in seen] == ["POST", "POST", "GET", "GET"]
    assert json.loads(seen[0].content)["task_id"] == "w0"
    assert seen[2].url.path == "/v1/retrievals/r/w0/a1"


async def test_restart_and_outage_raise_gateway_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sid_orchestrator.runners.asyncio.sleep", _no_sleep)
    restarted = result_for(TASK, status="error", error="gateway_restart")
    runner, _ = gateway([httpx.Response(200, json=job("done", restarted))])
    with pytest.raises(GatewayUnavailable):
        await runner.run(TASK)
    runner, _ = gateway([httpx.Response(503, headers={"Retry-After": "1"}) for _ in range(5)])
    with pytest.raises(GatewayUnavailable):
        await runner.run(TASK)
    runner, _ = gateway([httpx.Response(422, text="unknown profile")])
    with pytest.raises(RuntimeError, match="422"):
        await runner.run(TASK)


async def _no_sleep(_: float) -> None:
    return None


def coordinator(content: str) -> tuple[QwenCoordinator, list[dict]]:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    return QwenCoordinator("http://coord/v1", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))), bodies


async def test_plan_schema_carries_the_agent_cap() -> None:
    reply = {"rationale": "r", "num_agents": 2, "assignments": [{"focus": "aaa", "rationale": ""}] * 2}
    coord, bodies = coordinator(json.dumps(reply))
    plan, call = await coord.plan("question", cap=4)
    assert plan is not None and plan.num_agents == 2 and call.ok
    schema = bodies[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["assignments"]["maxItems"] == 4
    assert schema["properties"]["num_agents"]["maximum"] == 4
    assert "between 1 and 4 agents" in bodies[0]["messages"][1]["content"]
    assert "never answer" in bodies[0]["messages"][0]["content"]


async def test_invalid_coordinator_output_returns_none() -> None:
    coord, _ = coordinator("not json")
    plan, call = await coord.plan("question", cap=3)
    assert plan is None and not call.ok and call.error.startswith("json")
    coord, _ = coordinator(json.dumps({"rationale": "r", "num_agents": 1, "assignments": []}))
    plan, call = await coord.plan("question", cap=3)
    assert plan is None and call.error.startswith("schema")
    coord, bodies = coordinator(json.dumps({"rationale": "r", "stop": False, "followup": {"focus": "new clue", "rationale": ""}}))
    decision, _ = await coord.assess("q", ["a"], [], [("d1", "t")], remaining=1)
    assert decision is not None and decision.followup is not None and decision.followup.focus == "new clue"
    branches = bodies[0]["response_format"]["json_schema"]["schema"]["anyOf"]
    shapes = {b["properties"]["stop"]["const"]: b["properties"]["followup"] for b in branches}
    assert shapes[True] == {"type": "null"} and shapes[False]["required"] == ["focus", "rationale"]
    user = bodies[0]["messages"][1]["content"]
    assert "[1] d1: t" in user and "- (none reported)" in user


def failing_coordinator(responses: list[httpx.Response | Exception]) -> QwenCoordinator:
    def handler(request: httpx.Request) -> httpx.Response:
        item = responses.pop(0) if len(responses) > 1 else responses[0]
        if isinstance(item, Exception):
            raise item
        return item

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return QwenCoordinator("http://coord/v1", client=client, max_unavailable_s=20.0)


async def test_coordinator_outage_raises_instead_of_falling_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sid_orchestrator.retry.asyncio.sleep", _no_sleep)
    coord = failing_coordinator([httpx.ConnectError("refused")])
    with pytest.raises(CoordinatorUnavailable):
        await coord.plan("question", cap=3)
    coord = failing_coordinator([httpx.Response(503, text="loading model")])
    with pytest.raises(CoordinatorUnavailable):
        await coord.plan("question", cap=3)


async def test_coordinator_recovers_after_transient_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sid_orchestrator.retry.asyncio.sleep", _no_sleep)
    reply = {"rationale": "r", "num_agents": 1, "assignments": [{"focus": "aaa", "rationale": ""}]}
    ok = httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}], "usage": {}})
    coord = failing_coordinator([httpx.ConnectError("refused"), httpx.Response(502), ok])
    plan, call = await coord.plan("question", cap=3)
    assert plan is not None and call.ok


async def test_coordinator_request_error_is_a_recorded_failure_not_an_outage() -> None:
    coord = failing_coordinator([httpx.Response(400, text="context too long")])
    plan, call = await coord.plan("question", cap=3)
    assert plan is None and not call.ok and call.error.startswith("http")
