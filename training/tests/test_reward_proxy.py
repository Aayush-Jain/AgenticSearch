"""Team reward and the policy proxy."""

from __future__ import annotations

import json

import httpx
import pytest
from conftest import agent_trace

from sid_train.proxy import PolicyProxy
from sid_train.reward import malformed_counts, team_reward

QRELS = {"d1": 1, "d2": 1, "d3": 1, "d4": 1}


def _fused(*docs: str) -> dict:
    return {"fused": [{"doc_id": d} for d in docs]}


def test_reward_is_team_recall_minus_the_malformed_share():
    traces = {"root": agent_trace(tool_messages=("ok",)), "root.1": agent_trace("root.1", tool_messages=("ok",))}
    clean = team_reward(_fused("d1", "x", "d2"), traces, QRELS)
    assert clean.recall == 0.5 and clean.reward == 0.5 and clean.calls == 4 and clean.malformed == 0
    traces["root.1"] = agent_trace("root.1", tool_messages=("Error: unknown tool 'serch'",), termination="no_tool_calls")
    bad = team_reward(_fused("d1", "x", "d2"), traces, QRELS)
    assert bad.malformed == 2 and bad.reward == pytest.approx(0.5 - 0.1 * 2 / 4)
    assert bad.metrics()["recall"] == 0.5


def test_coordinator_calls_and_fallbacks_count_as_malformed():
    output = {"coordinator_usage": {"calls": [{"ok": True}, {"ok": False}]}, "events": [{"kind": "plan_fallback"}, {"kind": "x"}]}
    assert malformed_counts({}, output) == (2, 2)
    assert team_reward(output | _fused(), {}, QRELS).reward == pytest.approx(-0.1)


async def test_proxy_maps_the_alias_and_overrides_temperature_only_for_evaluations():
    seen: list[dict] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={})
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": []})

    proxy = PolicyProxy("http://vllm:8000/v1", "tb-policy", api_key="k")
    proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    status, _ = await proxy.handle("GET", "/health", b"")
    assert status == 503
    status, _ = await proxy.handle("POST", "/v1/chat/completions", b'{"model": "tb-policy"}')
    assert status == 503 and seen == []

    proxy.point("tb-r2a@3")
    assert (await proxy.handle("GET", "/health", b""))[0] == 200
    models = json.loads((await proxy.handle("GET", "/v1/models", b""))[1])
    assert models["data"][0]["id"] == "tb-policy" and models["data"][0]["target"] == "tb-r2a@3"
    await proxy.handle("POST", "/v1/chat/completions", json.dumps({"model": "tb-policy", "temperature": 1.0}).encode())
    proxy.point("tb-r2a@3", temperature=0.7)
    await proxy.handle("POST", "/v1/chat/completions", json.dumps({"model": "tb-policy", "temperature": 1.0}).encode())
    await proxy.handle("POST", "/v1/chat/completions", json.dumps({"model": "other", "temperature": 1.0}).encode())
    assert seen == [{"model": "tb-r2a@3", "temperature": 1.0}, {"model": "tb-r2a@3", "temperature": 0.7},
                    {"model": "other", "temperature": 0.7}]  # fmt: skip
    assert (await proxy.handle("GET", "/nope", b""))[0] == 404
    await proxy.aclose()


async def test_proxy_requests_token_ids_for_logprobs_and_copies_prompt_token_ids_to_choices():
    seen: list[dict] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "prompt_token_ids": [10, 11, 12],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "token_ids": [20, 21]}],
            },
        )

    proxy = PolicyProxy("http://vllm:8000/v1", "tb-policy")
    proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    proxy.point("tb-r2a@0")
    status, payload = await proxy.handle(
        "POST", "/v1/chat/completions", json.dumps({"model": "tb-policy", "logprobs": True}).encode()
    )
    assert status == 200 and seen[0]["model"] == "tb-r2a@0" and seen[0]["return_token_ids"] is True
    assert seen[0]["return_tokens_as_token_ids"] is True
    out = json.loads(payload)
    assert out["choices"][0]["prompt_token_ids"] == [10, 11, 12] and out["choices"][0]["token_ids"] == [20, 21]
    assert out["choices"][0]["art_completion_tokens"] == 2
    await proxy.aclose()
