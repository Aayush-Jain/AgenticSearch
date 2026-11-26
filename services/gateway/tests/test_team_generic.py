"""The generic loop (windowed document view and SearchSwarm's native protocol) and team scheduling."""

from __future__ import annotations

import gzip
import json
import re

from conftest import doc_for, turn
from team_fakes import (
    AGENT_PROFILES,
    ChatScripts,
    Scripts,
    chat_tool,
    chat_turn,
    finalize,
    make_deps,
    run_team,
    search,
    team_task,
    wait_for,
)
from test_trajectory_invariant import _checked_calls

SIX = re.compile(r'id="(\d{6})(?:#[^"]*)?"')


def _ids(messages, role: str = "tool") -> list[str]:  # type: ignore[no-untyped-def]
    found: list[str] = []
    for m in messages:
        if m["role"] == role:
            found += [i for i in SIX.findall(m["content"]) if i not in found]
    return found


def _trace(tmp_path, agent: str) -> dict:  # type: ignore[no-untyped-def]
    path = next((tmp_path / "traces").rglob(f"{agent}-a1.json.gz"))
    return json.loads(gzip.decompress(path.read_bytes()))


def _hermes(name: str, **args) -> str:  # type: ignore[no-untyped-def]
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def test_sid_peer_fork_shares_ids_masks_seen_text_and_validates_reports(tmp_path):
    task = team_task(
        agents=("root",),
        profile="searchswarm-sid",
        collab={"enabled": True, "sources": "both", "share_on": []},
        spawn={"enabled": True, "style": "peer", "context": "forked"},
    )
    fork = chat_tool("fork", agents=[{"name": "dates", "task": "check the beta dates"}])
    chats = ChatScripts(
        {
            "root": [
                chat_turn(chat_tool("search", queries=["alpha beta"], limit=3, snippet_size=20)),
                chat_turn(fork, chat_tool("list_agents")),
                lambda msgs: chat_turn(chat_tool("read", ids=[_ids(msgs)[0] + "#0:40"])),
                lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=[_ids(msgs)[1], _ids(msgs)[0]])),
            ],
            "root.1": [
                chat_turn(chat_tool("search", queries=["alpha beta"], limit=3, snippet_size=20)),
                chat_turn(chat_tool("report_helpful_ids", ids=["999999"])),
                lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=[_ids(msgs)[2], "999999"])),
            ],
        }
    )
    deps = make_deps(tmp_path, chats=chats)
    _, result = run_team(task, deps)
    assert result.status == "ok" and [a.agent_id for a in result.agents] == ["root", "root.1"]
    root = chats.chats["root"].calls
    system = root[0]["messages"][0]["content"]
    assert "{{" not in system and "at most 3 agents" in system
    assert root[0]["tools"] == ["search", "read", "fork", "message", "wait", "list_agents", "report_helpful_ids"]
    assert '\nExample arguments: {"queries": ["1998 olympic' in root[0]["tools_arg"][0]["function"]["description"]
    first = root[1]["messages"][-1]
    assert first["role"] == "tool" and len(_ids([first])) == 3 and "[39 of 40 turns left]" in first["content"]
    parallel = [m for m in root[2]["messages"] if m["role"] == "tool"][1:]
    assert "root.1 (dates) started" in parallel[0]["content"] and "root.1" in parallel[1]["content"]

    child = chats.chats["root.1"].calls
    snapshot = child[0]["messages"]
    assert snapshot[:4] == root[1]["messages"][:4]
    assert snapshot[-1] == {"role": "user", "content": "You are root.1, forked from root at this point of its work. root keeps going on its own; you now work independently on this task: check the beta dates"}
    again = child[1]["messages"][-1]["content"]
    assert "[seen:" in again and set(_ids([child[1]["messages"][-1]])) == set(_ids([first]))
    assert "Error: unknown ids 999999" in child[2]["messages"][-1]["content"]

    by_id = {a.agent_id: a for a in result.agents}
    ids = _ids(root[1]["messages"])
    to_data = {mfid: data for mfid, data in zip(ids, [doc_for("alpha beta", i) for i in range(3)], strict=True)}
    assert [r.chunk_id for r in by_id["root"].result.ranked] == [to_data[ids[1]], to_data[ids[0]]]
    assert [r.chunk_id for r in by_id["root.1"].result.ranked] == [to_data[ids[2]]]
    assert by_id["root.1"].result.termination_reason == "reported"
    assert _trace(tmp_path, "root.1")["extra"]["max_turns"] == 38  # forked: the parent's remaining budget
    read = root[3]["messages"][-1]["content"]
    assert ids[0] in read


def test_sid_last_turn_offers_only_the_report_tool_and_truncation_ends_the_agent(tmp_path):
    chats = ChatScripts({"w0": [chat_turn(chat_tool("search", queries=["alpha"])), chat_turn(content="")], "w1": [chat_turn(content="cut off", finish="length")]})
    _, result = run_team(team_task(profile="searchswarm-sid", spawn={"agent_max_turns": 2}), make_deps(tmp_path, chats=chats))
    w0 = chats.chats["w0"].calls
    assert w0[1]["tools"] == ["report_helpful_ids"] and "This is your last turn: call report_helpful_ids" in w0[1]["messages"][-1]["content"]
    by_id = {a.agent_id: a.result for a in result.agents}
    assert by_id["w0"].termination_reason == "max_turns" and by_id["w0"].ranked == []
    assert by_id["w1"].termination_reason == "truncated" and len(chats.chats["w1"].calls) == 1


def test_text_tool_calls_are_parsed_when_the_server_does_not(tmp_path):
    lenient = '<tool_call>\n{"name": "search", "arguments": {"queries": ["alpha"],}}\n</tool_call>'
    chats = ChatScripts({"w0": [chat_turn(content=lenient, finish="stop"), lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=_ids(msgs)[:1]))]})
    _, result = run_team(team_task(agents=("w0",), profile="searchswarm-sid"), make_deps(tmp_path, chats=chats))
    second = chats.chats["w0"].calls[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-2]["content"] == "" and second[-2]["tool_calls"][0]["function"]["name"] == "search"
    assert second[-1]["role"] == "tool" and "Results for 'alpha'" in second[-1]["content"]
    assert [r.chunk_id for r in result.agents[0].result.ranked] == [doc_for("alpha", 0)]


def test_searchswarm_native_tree_protocol(tmp_path):
    task = team_task(agents=("root",), profile="searchswarm-native", spawn={"enabled": True, "style": "tree", "max_depth": 1})
    hit = doc_for("alpha beta", 2)
    chats = ChatScripts(
        {
            "root": [
                chat_turn(content="<think>plan</think>\n" + _hermes("search", query=["alpha beta"]) + "\n<tool_response>hallucinated", finish="stop"),
                chat_turn(content=_hermes("call_sub_agent", prompts=[{"prompt": "Find when beta happened, with sources.", "goal": "beta dates"}]), finish="stop"),
                chat_turn(content=f"<explanation>Per {hit} and the sub-agent.</explanation>\n<answer>Gamma ({hit})</answer>", finish="stop"),
            ],
            "root.1": [
                chat_turn(content=_hermes("visit", url=[hit, "missing-doc"], goal="beta date"), finish="stop"),
                chat_turn(content="<report>Beta happened in 1999 [1].\n\nReferences\n[1] " + hit + "</report>", finish="stop"),
            ],
        }
    )
    _, result = run_team(task, make_deps(tmp_path, chats=chats))
    root = chats.chats["root"].calls
    system = root[0]["messages"][0]["content"]
    assert "\n\nCurrent date: 2025-09-01\n\n# Tools\n\nYou may call one or more functions" in system
    assert '"name": "call_sub_agent"' in system and root[0]["tools_arg"] is None
    assert root[1]["messages"][2] == {"role": "assistant", "content": "<think>plan</think>\n" + _hermes("search", query=["alpha beta"])}
    response = root[1]["messages"][3]["content"]
    assert response.startswith("<tool_response>\nA Google search for 'alpha beta' found 10 results:\n\n## Web Results\n1. [Title of ")
    assert response.endswith("\n</tool_response>")

    child = chats.chats["root.1"].calls
    assert child[0]["messages"][0]["content"].startswith("You are a deep search assistant")
    assert child[0]["messages"][1] == {"role": "user", "content": "Find when beta happened, with sources."}
    visit = child[1]["messages"][-1]["content"]
    assert f"The useful information in {hit} for user goal beta date as follows: \n\nEvidence in page: \n{hit} opening line." in visit
    assert "\n=======\nError fetching missing-doc: no such document" in visit
    report = root[2]["messages"][-1]["content"]
    assert report.startswith('<tool_response>\nA sub-agent dispatched for goal "beta dates" returned the following report:\n\nBeta happened in 1999 [1].')

    by_id = {a.agent_id: a for a in result.agents}
    ranked = [r.chunk_id for r in by_id["root"].result.ranked]
    assert ranked[0] == hit and len(ranked) == 10  # the answer's id first, then padded with seen documents
    assert by_id["root"].result.termination_reason == "answer" and by_id["root"].result.finalized
    assert by_id["root"].report.startswith("Per ") and by_id["root.1"].report.startswith("Beta happened")
    assert [r.chunk_id for r in by_id["root.1"].result.ranked][0] == hit


def test_searchswarm_forced_answer_after_the_turn_limit(tmp_path):
    chats = ChatScripts(
        {"w0": [chat_turn(content=_hermes("search", query=["alpha"]), finish="stop"), chat_turn(content="<answer>none</answer>", finish="stop")]}
    )
    _, result = run_team(team_task(agents=("w0",), profile="searchswarm-native", spawn={"agent_max_turns": 1}), make_deps(tmp_path, chats=chats))
    forced = chats.chats["w0"].calls[1]["messages"]
    assert forced[-2] == {"role": "assistant", "content": "<think>Let me provide my final answer based on all information gathered.</think>"}
    assert forced[-1]["content"].startswith("You have reached the limit for this task.")
    agent = result.agents[0].result
    assert agent.termination_reason == "max_turns+forced_answer" and agent.finalized
    assert result.agents[0].report == "none" and not result.agents[0].abstained  # padded with the seen documents
    assert [r.chunk_id for r in agent.ranked] == [doc_for("alpha", i) for i in range(10)]


def test_context_limit_cuts_the_newest_output_and_forces_a_report(tmp_path):
    base = AGENT_PROFILES["qwen4b-generic"]
    tiny = base.model_copy(update={"name": "tiny", "context_limit_tokens": 1000, "sampling": base.sampling.model_copy(update={"max_tokens": 100})})
    chats = ChatScripts(
        {
            "w0": [
                chat_turn(chat_tool("search", queries=["alpha"], limit=2)),
                lambda msgs: chat_turn(chat_tool("read", ids=_ids(msgs)[:2])),
                lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=_ids(msgs)[:1])),
            ]
        }
    )
    deps = make_deps(tmp_path, chats=chats)
    deps.agent_profiles = {**deps.agent_profiles, "tiny": tiny}
    _, result = run_team(team_task(agents=("w0",), profile="tiny"), deps)
    calls = chats.chats["w0"].calls
    assert len(calls) == 3 and calls[2]["tools"] == ["report_helpful_ids"]
    last = calls[2]["messages"][-1]["content"]
    assert "[... output cut here: your context window is full]" in last
    assert last.endswith("[Your context window is full: call report_helpful_ids now with the ids of the helpful documents.]")
    agent = result.agents[0].result
    assert agent.termination_reason == "context_limit+forced_report" and agent.finalized
    assert [r.chunk_id for r in agent.ranked] == [doc_for("alpha", 0)]
    assert calls[2]["max_tokens"] is None
    assert _checked_calls(tmp_path / "traces") == 3


def test_forced_answer_uses_what_is_left_of_the_context(tmp_path):
    hit = doc_for("alpha", 0)
    chats = ChatScripts(
        {"w0": [chat_turn(content=_hermes("search", query=["alpha"]), finish="stop"), chat_turn(content=f"<answer>{hit}</answer>", finish="stop")]},
        usage=(50_000, 9_000),
    )
    _, result = run_team(team_task(agents=("w0",), profile="searchswarm-native"), make_deps(tmp_path, chats=chats))
    forced = chats.chats["w0"].calls[1]
    assert forced["messages"][-3]["content"].endswith("[... output cut here: your context window is full]\n</tool_response>")
    assert forced["messages"][-1]["content"].startswith("You have reached the limit for this task.")
    assert 1024 <= forced["max_tokens"] < 8192  # 59k of 64k used: the forced call gets the rest
    agent = result.agents[0].result
    assert agent.termination_reason == "context_limit+forced_answer" and agent.finalized
    assert [r.chunk_id for r in agent.ranked][0] == hit


def test_text_mode_turn_without_a_call_gets_a_reminder(tmp_path):
    chats = ChatScripts({"w0": [chat_turn(content="", finish="length"), chat_turn(content="<answer>none</answer>", finish="stop")]})
    _, result = run_team(team_task(agents=("w0",), profile="searchswarm-native"), make_deps(tmp_path, chats=chats))
    second = chats.chats["w0"].calls[1]["messages"]
    assert [m["role"] for m in second[-2:]] == ["assistant", "user"]  # llama-server rejects two assistant turns in a row
    assert second[-1]["content"] == "Continue: call a tool, or give your final answer inside <answer></answer>."
    assert result.agents[0].result.termination_reason == "answer"


def test_a_child_over_its_budget_still_gets_its_forced_report(tmp_path):
    task = team_task(agents=("root",), profile="searchswarm-native", spawn={"enabled": True, "style": "tree", "max_depth": 1})
    hit = doc_for("alpha", 0)
    chats = ChatScripts(
        {
            "root": [
                chat_turn(content=_hermes("call_sub_agent", prompts=[{"prompt": "Find alpha.", "goal": "alpha"}]), finish="stop"),
                chat_turn(content=f"<answer>{hit}</answer>", finish="stop"),
            ],
            "root.1": [
                chat_turn(content=_hermes("search", query=["alpha"]), finish="stop"),
                chat_turn(content=f"<report>Alpha [1].\n\nReferences\n[1] {hit}</report>", finish="stop"),
            ],
        },
        usage=(30_000, 4_000),
    )
    _, result = run_team(task, make_deps(tmp_path, chats=chats))
    by_id = {a.agent_id: a.result for a in result.agents}
    assert by_id["root.1"].termination_reason == "context_limit+forced_answer"  # 34k of a 32k budget, in a 64k window
    assert chats.chats["root.1"].calls[1]["max_tokens"] is None
    assert by_id["root"].termination_reason == "answer"


WIDESEEK_SPAWN = {"enabled": True, "style": "tree", "max_depth": 1, "max_agents": 101, "max_children": 100, "max_live": 11, "focus_dedup": False}


def test_wideseek_native_tree_protocol(tmp_path):
    task = team_task(agents=("root",), profile="wideseek-native", spawn=WIDESEEK_SPAWN)
    hit = doc_for("alpha beta", 0)
    url, invented = f"https://corpus.local/doc/{hit}", "https://en.wikipedia.org/wiki/Beta"
    queries = [{"query": "alpha beta", "count": 2}, {"query": "gamma"}] + [{"query": f"q{i}"} for i in range(3, 7)]
    chats = ChatScripts(
        {
            "root": [
                chat_turn(content=_hermes("create_sub_agents", sub_agents=[{"prompt": "Find beta."}, {"prompt": "Find gamma."}]), finish="stop"),
                chat_turn(content=f"\\boxed{{Gamma}}\nSources: {url}, {invented}", finish="stop"),
            ],
            "root.1": [
                chat_turn(content=_hermes("search", queries=queries), finish="stop"),
                chat_turn(content=_hermes("access", urls=[{"url": url, "info_to_extract": "date"}, {"url": invented, "info_to_extract": "x"}]), finish="stop"),
                chat_turn(content=f"<think>enough</think>Beta happened in 1999 ({url}).\nSources: {url} {invented}", finish="stop"),
            ],
            "root.2": [chat_turn(content="", finish="stop")] * 4,
        }
    )
    deps = make_deps(tmp_path, chats=chats)
    _, result = run_team(task, deps)

    root = chats.chats["root"].calls
    system = root[0]["messages"][0]["content"]
    assert system.startswith("# Role\nYou are a main-agent") and system.rstrip().endswith("</tool_call>")
    assert '"name": "create_sub_agents"' in system and '"name": "search"' not in system and root[0]["tools_arg"] is None
    assert root[0]["messages"][1]["content"] == (
        f"# Task\nYour task is:\n{task.question}\n\nThis is your first turn to answer the question. You must finish your answer within 10 turns"
    )
    child = chats.chats["root.1"].calls
    assert '"name": "access"' in child[0]["messages"][0]["content"] and '"name": "create_sub_agents"' not in child[0]["messages"][0]["content"]
    assert child[0]["messages"][1]["content"] == (
        f"# Task\nThe main task is:\n{task.question}\n\nYour current subtask is:\nFind beta.\n\n"
        "This is your first turn to answer the question. You must finish your answer within 20 turns"
    )
    found = child[1]["messages"][-1]["content"]
    assert found.startswith(f"<tool_response>\n# Search query:\nalpha beta\n# Result:\n[Doc 1]({url}):\nTitle of {hit} ")
    assert "[Doc 2](" in found.split("# Search query:\ngamma")[0] and "[Doc 3](" not in found.split("# Search query:\ngamma")[0]
    assert "\n\n# Search query:\ngamma\n# Result:\n[Doc 1](" in found and "# Search query:\nq6" not in found  # five per call
    assert found.endswith("\n\nYour next answer will be on turn 2. You MUST finish the entire answer by turn 20.\n</tool_response>")
    opened = child[2]["messages"][-1]["content"]
    assert f"<tool_response>\n# Access URL:\n{url}\n# Result:\nTitle of {hit}\n{hit} opening line." in opened
    assert f"\n\n# Access URL:\n{invented}\n# Result:\nNo More Information is Found for this URL.\n\nYour next answer will be on turn 3." in opened
    report = root[1]["messages"][-1]["content"]
    assert report.startswith(f"<tool_response>\n# Subtask 1:\nFind beta.\n# Result:\nBeta happened in 1999 ({url}).\nSources: {url} {invented}\n\n# Subtask 2:\nFind gamma.\n# Result:\nThe current subagent exceeded")
    assert report.endswith("Please retry.\n\nYour next answer will be on turn 2. You MUST finish the entire answer by turn 10.\n</tool_response>")
    assert chats.chats["root.2"].calls[-1]["messages"][-1]["content"].startswith("You have reached the limit for this subtask.")

    by_id = {a.agent_id: a for a in result.agents}
    lead, kid = by_id["root"].result, by_id["root.1"].result
    assert lead.termination_reason == "answer" and by_id["root"].report.startswith("\\boxed{Gamma}")
    assert kid.cited_ids == [hit] and kid.read_ids == [hit] and by_id["root.2"].report == ""
    assert by_id["root.2"].result.cited_ids == []  # recorded even when empty, so lead-only recall scores it as 0
    assert lead.cited_ids == [hit] and lead.read_ids == []
    ranked = [r.chunk_id for r in lead.ranked]
    assert ranked[0] == hit and set(ranked) == set(kid.retrieved_docids) and len(ranked) == 14  # 2 + 4 x 3 search hits
    assert len(deps.corpus_factory("x").inner.calls) == 5


def test_live_cap_and_focus_dedup_switch(tmp_path):
    spawn = {**WIDESEEK_SPAWN, "max_live": 3}
    same = [{"prompt": "Find beta."}] * 3
    chats = ChatScripts({"root": [chat_turn(content=_hermes("create_sub_agents", sub_agents=same), finish="stop"), chat_turn(content="\\boxed{x}", finish="stop")]})
    _, result = run_team(team_task(agents=("root",), profile="wideseek-native", spawn=spawn), make_deps(tmp_path, chats=chats))
    refused = [e.data["reason"] for e in result.events if e.kind == "spawn_refused"]
    assert [a.agent_id for a in result.agents] == ["root", "root.1", "root.2"]  # duplicates allowed, three alive at most
    assert len(refused) == 1 and "at most 3 at a time" in refused[0]
    report = chats.chats["root"].calls[1]["messages"][-1]["content"]
    assert "was not started: 3 agents are already running" in report

    chats = ChatScripts({"root": [chat_turn(content=_hermes("create_sub_agents", sub_agents=same), finish="stop"), chat_turn(content="\\boxed{x}", finish="stop")]})
    _, result = run_team(team_task(agents=("root",), profile="wideseek-native", spawn={**spawn, "focus_dedup": True}), make_deps(tmp_path / "b", chats=chats))
    assert [a.agent_id for a in result.agents] == ["root", "root.1"]


def test_turn_lockstep_holds_the_agent_that_runs_ahead(tmp_path):
    task = team_task(schedule={"mode": "turn_lockstep", "max_turn_lead": 1})
    scripts = Scripts({"w0": [turn(search(f"a{i}")) for i in range(4)] + [turn(finalize(doc_for("a0", 0)))], "w1": [turn(search("b0")), turn(finalize(doc_for("b0", 0)))]})
    deps = make_deps(tmp_path, scripts)
    scripts.gates = {"w1": {0: lambda: wait_for(lambda: any(e.kind == "schedule_hold" for e in deps.store.events(task.request_id)))}}
    _, result = run_team(task, deps)
    hold = next(e for e in result.events if e.kind == "schedule_hold")
    assert hold.agent == "w0" and hold.data["turns"] == 2
    assert result.status == "ok" and all(a.result.status == "ok" for a in result.agents)


def test_sim_latency_hides_messages_until_the_recipient_clock_passes_send_time(tmp_path):
    task = team_task(
        collab={"enabled": True, "share_on": ["finalize"]},
        schedule={"mode": "sim_latency", "max_lead_s": 1000, "latency": {"prefill_tok_s": 100, "decode_tok_s": 10, "search_ms": 0}},
    )
    scripts = Scripts(
        {
            "w0": [turn(search("a1")), turn(search("a2")), turn(search("a3")), turn(finalize(doc_for("a1", 0)))],
            "w1": [turn(search("b1")), turn(search("b2")), turn(search("b3")), turn(search("b4")), turn(search("b5")), turn(finalize(doc_for("b1", 0)))],
        }
    )
    deps = make_deps(tmp_path, scripts)
    scripts.gates = {"w1": {0: lambda: wait_for(lambda: deps.store.messages(task.request_id))}}
    _, result = run_team(task, deps)
    msg = result.messages[0]
    delivery = result.deliveries[0]
    assert msg.sim_t is not None and delivery.sim_t is not None and delivery.sim_t >= msg.sim_t
    w1_calls = scripts.llm("w1").calls
    first_seen = next(i for i, c in enumerate(w1_calls) if "[team messages]\n" in str(c["messages"][-1].get("content")))
    assert first_seen >= 2  # w1's simulated clock had to catch up with w0's send time
    assert any(c.get("sim_clock") for c in _trace(tmp_path, "w1")["calls"])
