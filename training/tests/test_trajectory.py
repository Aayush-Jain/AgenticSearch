"""Trace -> histories: what trains (each agent's own choices), what is context, what is skipped."""

from __future__ import annotations

from conftest import REPORT, SEARCH, agent_trace, choice

from sid_train.trajectory import (
    agent_histories,
    coordinator_histories,
    episode_histories,
    prompt_sha256,
    sft_messages,
)


def test_prompt_hash_matches_the_gateway():
    messages = [{"role": "system", "content": "sys é"}, {"role": "user", "content": "q"}]
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    # services/gateway/tests/test_trackb.py pins the same value for sid_gateway.instrumentation.prompt_sha256
    assert prompt_sha256(messages, tools) == "6b4874323f89de300d27d20be31bcdf4a1fd54444a5234105c583f0fb3324db4"


def test_calls_split_by_tool_list_and_choices_replace_assistant_turns():
    built = agent_histories("root", agent_trace(tool_messages=("r0", "r1")))
    assert built.trained_calls == 3 and built.skipped_calls == 0
    search, report = built.histories
    assert search.tools == SEARCH and report.tools == REPORT
    assert [("choice" if "choice" in i else i["role"]) for i in search.items] == ["system", "user", "choice", "tool", "choice"]
    assert search.n_trained == 2 and report.n_trained == 1
    assert [("choice" if "choice" in i else i["role"]) for i in report.items][-1] == "choice"
    assert report.items[2]["role"] == "assistant"  # earlier turns are context in the report history


def test_a_call_whose_prompt_cannot_be_rebuilt_is_context():
    built = agent_histories("root", agent_trace(tool_messages=("r0", "r1"), break_hash=True))
    assert built.trained_calls == 2 and built.skipped_calls == 1
    assert built.histories[0].items[2]["role"] == "assistant"


def test_calls_without_choice_are_skipped():
    trace = agent_trace()
    for c in trace["calls"]:
        c["raw"] = {}
    assert agent_histories("root", trace).histories == []


def test_episode_puts_the_root_first_then_agents_then_coordinator():
    traces = {"root.1": agent_trace("root.1"), "root": agent_trace("root")}
    coord = [
        {"kind": "plan", "ok": True, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "choice": choice("{}")},
        {"kind": "assess", "ok": True, "messages": [], "choice": {"message": {"content": "{}"}}},
    ]
    built = episode_histories(traces, "root", coord)
    assert [h.owner for h in built.histories] == ["root", "root", "root.1", "root.1", "coordinator:plan:1"]
    assert built.histories[-1].role == "coordinator" and built.skipped_calls == 1
    assert coordinator_histories(coord).trained_calls == 1


def test_sft_messages_turn_choices_into_assistant_messages_and_edit_the_system_prompt():
    search = agent_histories("root", agent_trace()).histories[0]
    search.items[0] = {"role": "system", "content": "SYS\n\nHINT"}
    msgs = sft_messages(search, replace_system=("\n\nHINT", ""))
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[2]["role"] == "assistant" and msgs[2]["tool_calls"][0]["function"] == {"name": "search", "arguments": '{"queries":["q0"]}'}
