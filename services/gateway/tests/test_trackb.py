"""Track B gateway pieces: ${VAR} profiles, the openai backend mode (vLLM), and team traces that
carry each call's raw choice and the model's own tool-argument text (sid-train trains on them)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from team_fakes import AGENT_PROFILES, REPO_ROOT, ChatScripts, ScriptedChat, chat_tool, chat_turn, make_deps, run_team, team_task
from test_team_generic import _ids, _trace
from test_trajectory_invariant import _checked_calls
from test_transport import COMPLETION

from sid_gateway.app import _openai_summary
from sid_gateway.instrumentation import CallLedger, RecordingTransport
from sid_gateway.team.docview import TEXT, TITLE, parse_doc
from sid_gateway.team.loops.generic import OpenAIChat
from sid_gateway.team.profiles import expand_env, load_agent_profiles, strip_comments

TB = ("qwen4b-tb", "qwen4b-tb-nomsg", "qwen4b-tb-searcher", "qwen4b-tb-warm")
PROMPT_SHA256 = "6b4874323f89de300d27d20be31bcdf4a1fd54444a5234105c583f0fb3324db4"


def test_prompt_hash_is_pinned_for_sid_train():
    from sid_gateway.instrumentation import prompt_sha256

    messages = [{"role": "system", "content": "sys é"}, {"role": "user", "content": "q"}]
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    assert prompt_sha256(messages, tools) == PROMPT_SHA256  # training/tests/test_trajectory.py pins the same value


def test_expand_env(monkeypatch):
    monkeypatch.setenv("TB_X", "a")
    monkeypatch.delenv("TB_UNSET", raising=False)
    assert expand_env("${TB_X}") == "a"
    assert expand_env("p-${TB_X}-${TB_UNSET:-d}") == "p-a-d"
    assert expand_env("${TB_UNSET:-}") == ""
    with pytest.raises(ValueError, match="TB_UNSET"):
        expand_env("${TB_UNSET}")


def test_tb_profiles_follow_the_environment(monkeypatch):
    base = {n: AGENT_PROFILES[n] for n in TB}
    assert all(p.endpoint.model == "tb-policy" and p.sampling.logprobs and p.sampling.temperature == 1.0 for p in base.values())
    assert base["qwen4b-tb"].endpoint.base_url == "http://127.0.0.1:8300/v1"
    assert {"message", "wait"} <= set(base["qwen4b-tb"].tools) and not {"message", "wait"} & set(base["qwen4b-tb-nomsg"].tools)
    assert set(base["qwen4b-tb-searcher"].tools) == {"search", "read", "report"}
    monkeypatch.setenv("TB_POLICY_MODEL", "tb-r2a")
    monkeypatch.setenv("TB_TEMPERATURE", "0.7")
    again = load_agent_profiles(REPO_ROOT / "configs" / "agents", REPO_ROOT / "configs" / "prompts")["qwen4b-tb"]
    assert again.endpoint.model == "tb-r2a" and again.sampling.temperature == 0.7
    assert again.hash != base["qwen4b-tb"].hash


def test_warm_prompt_is_the_swarm_prompt_plus_the_fork_hint():
    prompts = REPO_ROOT / "configs" / "prompts" / "trackb"
    read = lambda name: strip_comments((prompts / name).read_text(encoding="utf-8"))  # noqa: E731
    assert read("tb_system_warm.md") == read("tb_system.md") + "\n\n" + read("tb_fork_hint.md")
    assert AGENT_PROFILES["qwen4b-tb-warm"].text("system") == read("tb_system_warm.md")


def test_dpr_passages_keep_their_quoted_title():
    assert parse_doc('"Aaron"\nAaron is a prophet.') == {TEXT: "Aaron is a prophet.", TITLE: "Aaron"}
    assert parse_doc("---\ntitle: Front\n---\nbody") == {TEXT: "body", TITLE: "Front"}
    assert parse_doc('"just a quote"') == {TEXT: '"just a quote"'}


def test_openai_backend_sends_no_llamacpp_fields():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=COMPLETION)

    for hints in (True, False):
        client = httpx.Client(transport=RecordingTransport(httpx.MockTransport(handler), 1, CallLedger(), llamacpp_hints=hints))
        client.post("http://llm/v1/chat/completions", json={"model": "m", "messages": []})
    assert seen[0]["id_slot"] == 1 and seen[0]["cache_prompt"] is True
    assert "id_slot" not in seen[1] and "cache_prompt" not in seen[1]


def test_openai_summary_reads_health_and_models():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "tb-policy"}]})

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _openai_summary(client, "http://proxy:8300/v1", 5)

    assert asyncio.run(go()) == {"backend": "openai", "base_url": "http://proxy:8300/v1", "models": ["tb-policy"], "total_slots": None}


def _choice(content: str, tool_calls: list, finish: str) -> dict:
    return {
        "index": 0, "finish_reason": finish,
        "message": {"role": "assistant", "content": content, "tool_calls": [
            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in tool_calls
        ]},
        "logprobs": {"content": [{"token": "token_id:7", "logprob": -0.25, "bytes": [], "top_logprobs": []}]},
    }  # fmt: skip


class LogprobChat(ScriptedChat):
    last_choice: dict | None = None

    def call(self, messages, tools, max_tokens=None):  # type: ignore[no-untyped-def]
        msg, usage, finish = super().call(messages, tools, max_tokens)
        self.last_choice = _choice(msg.content, msg.tool_calls or [], finish)
        return msg, usage, finish


class LogprobChats(ChatScripts):
    def factory(self, profile, slot_ref, ledger):  # type: ignore[no-untyped-def]
        chat = super().factory(profile, slot_ref, ledger)
        chat.__class__ = LogprobChat
        return chat


def test_logprob_profiles_keep_the_raw_choice_and_the_models_argument_text(tmp_path):
    raw_args = '{"queries":["alpha beta"],"limit":3}'
    search = SimpleNamespace(id="c-raw", type="function", function=SimpleNamespace(name="search", arguments=raw_args))
    chats = LogprobChats({"root": [chat_turn(search), lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=_ids(msgs)[:1]))]})
    _, result = run_team(team_task(agents=("root",), profile="qwen4b-tb"), make_deps(tmp_path, chats=chats))
    assert result.status == "ok" and result.agents[0].result.termination_reason == "reported"
    second = chats.chats["root"].calls[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["arguments"] == raw_args
    trace = _trace(tmp_path, "root")
    assert [c["raw"]["choice"]["logprobs"]["content"][0]["token"] for c in trace["calls"]] == ["token_id:7", "token_id:7"]
    assert _checked_calls(tmp_path / "traces") == 2


def test_openai_chat_requests_logprobs_and_keeps_the_choice():
    seen: list[dict] = []
    body = {**COMPLETION, "choices": [{**COMPLETION["choices"][0], "logprobs": {"content": [{"token": "token_id:3", "logprob": -1.0, "top_logprobs": []}]}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    chat = OpenAIChat(AGENT_PROFILES["qwen4b-tb"], "http://proxy/v1", httpx.MockTransport(handler), 10)
    message, _, finish = chat.call([{"role": "user", "content": "q"}], None)
    assert seen[0]["logprobs"] is True and "top_logprobs" not in seen[0] and seen[0]["model"] == "tb-policy"
    assert finish == "tool_calls" and chat.last_choice["logprobs"]["content"][0]["token"] == "token_id:3"
    plain = OpenAIChat(AGENT_PROFILES["searchswarm-sid"], "http://proxy/v1", httpx.MockTransport(handler), 10)
    plain.call([{"role": "user", "content": "q"}], None)
    assert "logprobs" not in seen[1] and plain.last_choice is None
