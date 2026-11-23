"""Team runtime with T-Search agents: delivery modes, team tools, spawning, relay, cancellation,
stop rules, the wait guard, and equivalence with a plain session when the team layer is off."""

from __future__ import annotations

import threading
import time

from conftest import CORPUS, FakeSearch, doc_for, tool, turn
from team_fakes import (
    QUESTION,
    RecordingLLM,
    Scripts,
    finalize,
    make_deps,
    run_team,
    search,
    team_task,
    wait_for,
)

from sid_contracts import WorkerTask
from sid_contracts.text import d_query
from sid_gateway.instrumentation import SessionControl
from sid_gateway.session import SessionRunner, doc_of
from sid_gateway.team.admission import audit

SUMMARY = "Searched five angles on alpha and found one solid supporting chunk for it."
GOAL = "Find direct evidence for the beta constraint."


def _report_from(store, team: str, sender: str):  # type: ignore[no-untyped-def]
    return lambda: any(m.sender == sender and m.kind == "report" for m in store.messages(team))


def _started(scripts: Scripts, name: str):  # type: ignore[no-untyped-def]
    return lambda: name in scripts.llms and scripts.llm(name).calls


def _ordered(scripts: Scripts, deps, task, first_turns: int = 1) -> None:  # type: ignore[no-untyped-def]
    """w0 finalizes only after w1 made its first call; w1's first turn returns only after w0's report."""
    scripts.gates = {
        "w0": {first_turns: lambda: wait_for(_started(scripts, "w1"))},
        "w1": {0: lambda: wait_for(_report_from(deps.store, task.request_id, "w0"))},
    }


def _two_agent_run(tmp_path, delivery: str):  # type: ignore[no-untyped-def]
    task = team_task(collab={"enabled": True, "delivery": delivery, "share_on": ["finalize"]})
    scripts = Scripts({"w0": [turn(search("q1")), turn(finalize(doc_for("q1", 0)))], "w1": [turn(search("q2")), turn(search("q3")), turn(finalize(doc_for("q2", 0)))]})
    deps = make_deps(tmp_path, scripts)
    _ordered(scripts, deps, task)
    rt, result = run_team(task, deps)
    return task, scripts, deps, result


def test_tool_result_delivery_appends_to_latest_tool_result(tmp_path):
    task, scripts, deps, result = _two_agent_run(tmp_path, "tool_result")
    assert result.status == "ok" and {a.agent_id: a.state for a in result.agents} == {"w0": "done", "w1": "done"}
    second = scripts.llm("w1").calls[1]["messages"]
    assert second[-1]["role"] == "tool" and "[team messages]" in second[-1]["content"]
    assert f"final ranking: {doc_for('q1', 0)}" in second[-1]["content"]
    deliveries = [d for d in result.deliveries if d.recipient == "w1"]
    assert len(deliveries) == 1 and deliveries[0].turn == 2 and deliveries[0].mode == "tool_result"
    assert [r.chunk_id for r in result.agents[0].result.ranked] == [doc_for("q1", 0)]
    w0_report = next(m for m in result.messages if m.sender == "w0")
    assert w0_report.doc_ids == [doc_of(doc_for("q1", 0), CORPUS.chunk_separator)]
    posted = next(e for e in result.events if e.kind == "message" and e.agent == "w0")
    assert posted.data["recipient_turns"] == {"w1": 0}  # w1's first call was still in flight
    done = {e.agent: e.data for e in result.events if e.kind == "agent_done"}
    assert done["w0"]["queries"] == [[1, "q1"]] and done["w1"]["queries"] == [[1, "q2"], [2, "q3"]]
    assert result.admission_violations == []
    system = scripts.llm("w1").calls[0]["messages"][0]["content"]
    assert "# Team" in system and "You are agent w1" in system


def test_next_turn_delivery_is_a_separate_user_message(tmp_path):
    _, scripts, _, result = _two_agent_run(tmp_path, "next_turn")
    second = scripts.llm("w1").calls[1]["messages"]
    assert second[-1]["role"] == "user" and second[-1]["content"].startswith("[team messages]")
    assert second[-2]["role"] == "tool" and "[team messages]" not in second[-2]["content"]
    assert result.deliveries[0].mode == "next_turn"


def test_round_start_delivery_waits_for_the_next_round(tmp_path):
    task = team_task(collab={"enabled": True, "delivery": "round_start", "share_on": ["finalize"]})
    save = tool(
        "save_and_advance",
        saved_chunks=[{"chunk_id": doc_for("q1", 0), "reason": "saved: names the alpha entity clearly"}],
        drop_from_saved=[],
        covered_concepts=["alpha"],
        unresolved_concepts=["beta"],
        round_summary=SUMMARY,
        next_round_goal=GOAL,
    )
    scripts = Scripts(
        {
            "w0": [turn(search("z1")), turn(finalize(doc_for("z1", 0)))],
            "w1": [turn(*[search(f"q{i}") for i in range(1, 6)]), turn(search("q6")), turn(save), turn(finalize(doc_for("q1", 0)))],
        }
    )
    deps = make_deps(tmp_path, scripts)
    _ordered(scripts, deps, task)
    _, result = run_team(task, deps)
    calls = scripts.llm("w1").calls
    assert all("[team messages]\n" not in str(m.get("content")) for c in calls[:3] for m in c["messages"][1:])
    round2 = calls[3]["messages"]
    assert len(round2) == 2 and "[team messages]" in round2[1]["content"]
    assert result.deliveries[0].mode == "round_start" and result.deliveries[0].turn == 4


def test_mixed_turn_is_split_and_team_only_turns_are_capped(tmp_path):
    task = team_task(collab={"enabled": True, "sources": "both", "share_on": []})
    listing = [turn(tool("list_agents")) for _ in range(7)]
    mixed = turn(search("q1"), tool("message_agents", to=["w1"], text="look at the alpha chunks"))
    scripts = Scripts({"w0": [mixed, *listing, turn(finalize(doc_for("q1", 0)))], "w1": [turn(search("q9")), turn(search("q8")), turn(finalize(doc_for("q9", 0)))]})
    deps = make_deps(tmp_path, scripts)
    scripts.gates = {
        "w0": {0: lambda: wait_for(_started(scripts, "w1"))},
        "w1": {0: lambda: wait_for(lambda: deps.store.messages(task.request_id))},
    }
    _, result = run_team(task, deps)
    w0 = scripts.llm("w0").calls
    after_split = w0[1]["messages"]
    team_turn = next(m for m in after_split if m["role"] == "assistant" and m["tool_calls"][0]["function"]["name"] == "message_agents")
    harness_turn = after_split[after_split.index(team_turn) + 2]
    assert harness_turn["role"] == "assistant" and harness_turn["content"] == ""
    assert [c["function"]["name"] for c in harness_turn["tool_calls"]] == ["search_corpus"]
    assert "list_agents" in w0[1]["tools"] and "message_agents" in w0[1]["tools"]
    assert "list_agents" in w0[6]["tools"] and "list_agents" not in w0[7]["tools"]  # cap of 6 team-only turns
    assert any(m["role"] == "tool" and "Tool 'list_agents' is not available" in m["content"] for m in w0[8]["messages"])
    w1_second = scripts.llm("w1").calls[1]["messages"][-1]["content"]
    assert "look at the alpha chunks" in w1_second
    assert result.agents[0].result.tool_calls["team_message"] == 1


def test_peer_spawn_respects_cap_and_dedup(tmp_path):
    task = team_task(
        agents=("root",),
        collab={"enabled": True, "sources": "both", "share_on": ["finalize"]},
        spawn={"enabled": True, "style": "peer", "max_agents": 3},
    )
    spawn = tool(
        "spawn_agents",
        agents=[
            {"name": "a", "focus": "find the alpha entity in older records"},
            {"name": "a2", "focus": "find the alpha entity in older records"},
            {"name": "b", "focus": "verify the beta constraint dates"},
            {"name": "c", "focus": "a third distinct angle on gamma"},
        ],
    )
    scripts = Scripts(
        {
            "root": [turn(spawn), turn(search("q1")), turn(finalize(doc_for("q1", 0)))],
            "root.1": [turn(search("qa")), turn(finalize(doc_for("qa", 0)))],
            "root.2": [turn(search("qb")), turn(finalize(doc_for("qb", 0)))],
        }
    )
    _, result = run_team(task, make_deps(tmp_path, scripts))
    ids = [a.agent_id for a in result.agents]
    assert ids == ["root", "root.1", "root.2"]
    child = result.agents[1]
    assert child.parent == "root" and child.depth == 1 and child.spawned and child.label == "a"
    assert child.query == d_query(QUESTION, "find the alpha entity in older records")
    refused = [e.data["reason"] for e in result.events if e.kind == "spawn_refused"]
    assert any("duplicates root.1" in r for r in refused) and any("team is full" in r for r in refused)
    spawn_result = next(m for m in scripts.llm("root").calls[1]["messages"] if m["role"] == "tool")
    assert "root.1 (a) started" in spawn_result["content"] and "not started" in spawn_result["content"]
    assert audit(result.agents, task.spawn) == []
    assert all(a.result.status == "ok" for a in result.agents)
    assert "spawn_agents" not in scripts.llm("root.1").calls[0]["tools"] or task.spawn.max_depth >= 2


def test_tree_spawn_blocks_returns_reports_and_yields_its_slot(tmp_path):
    task = team_task(agents=("root",), spawn={"enabled": True, "style": "tree", "max_depth": 1})
    spawn = tool("spawn_agents", agents=[{"name": "x", "focus": "find the alpha entity"}, {"name": "y", "focus": "verify beta dates"}])
    scripts = Scripts(
        {
            "root": [turn(spawn), turn(search("qx")), turn(finalize(doc_for("qx", 0)))],
            "root.1": [turn(search("qx")), turn(finalize(doc_for("qx", 0), reason="child x found the alpha fact here"))],
            "root.2": [turn(search("qy")), turn(finalize(doc_for("qy", 1), reason="child y found the beta date here"))],
        }
    )
    rt, result = run_team(task, make_deps(tmp_path, scripts, slots=2))
    root_calls = scripts.llm("root").calls
    report = next(m for m in root_calls[1]["messages"] if m["role"] == "tool")["content"]
    assert "Helpers finished" in report and doc_for("qx", 0) in report and "child y found the beta date" in report
    assert "spawn_agents" not in scripts.llm("root.1").calls[0]["tools"]  # depth limit 1
    assert any(e.kind == "slot_yield" for e in result.events)
    assert result.status == "ok" and len(result.agents) == 3


def test_relay_runs_one_agent_at_a_time_without_wait(tmp_path):
    task = team_task(collab={"enabled": True, "sources": "both", "share_on": ["finalize"]})
    scripts = Scripts({"w0": [turn(search("q1")), turn(finalize(doc_for("q1", 0)))], "w1": [turn(search("q2")), turn(finalize(doc_for("q2", 0)))]})
    _, result = run_team(task, make_deps(tmp_path, scripts, slots=1, relay=True))
    starts = [e for e in result.events if e.kind in ("agent_start", "agent_done")]
    assert [e.kind for e in starts] == ["agent_start", "agent_done", "agent_start", "agent_done"]
    first, second = starts[0].agent, starts[2].agent
    assert "wait_for_messages" not in scripts.llm(second).calls[0]["tools"]
    assert "message_agents" in scripts.llm(second).calls[0]["tools"]
    assert "[team messages]" in str(scripts.llm(second).calls[0]["messages"][-1]["content"])
    assert {d.recipient for d in result.deliveries} == {second} and first != second


def test_cancel_stops_every_agent_before_its_next_call(tmp_path):
    release = threading.Event()
    task = team_task()
    scripts = Scripts(
        {"w0": [turn(search("q1")), turn(search("q2"))], "w1": [turn(search("q3")), turn(search("q4"))]},
        gates={"w0": {0: release.wait}, "w1": {0: release.wait}},
    )
    deps = make_deps(tmp_path, scripts)
    out: dict = {}
    from team_fakes import TeamJob, TeamRuntime  # noqa: PLC0415

    now = time.time()
    rt = TeamRuntime(TeamJob(request_id=task.request_id, status="running", task=task, submitted_at=now, started_at=now), deps)
    th = threading.Thread(target=lambda: out.setdefault("r", rt.run()))
    th.start()
    wait_for(lambda: len(scripts.llms) == 2 and all(scripts.llm(n).calls for n in ("w0", "w1")))
    rt.cancel()
    release.set()
    th.join(10)
    result = out["r"]
    assert result.status == "cancelled"
    assert all(a.result.status == "cancelled" for a in result.agents)
    assert all(len(scripts.llm(n).calls) == 1 for n in ("w0", "w1"))


def test_agent_no_progress_stop_and_team_budget(tmp_path):
    task = team_task(agents=("w0",), spawn={"agent_no_progress_turns": 2})
    scripts = Scripts({"w0": [turn(search("q1")), turn(search("q1")), turn(search("q1")), turn(search("q1")), turn(search("q1"))]})
    _, result = run_team(task, make_deps(tmp_path, scripts))
    agent = result.agents[0]
    assert agent.result.status == "ok" and agent.result.termination_reason == "stopped:no_progress"
    assert len(scripts.llm("w0").calls) == 3 and agent.result.ranked  # falls back to the chunks it saw

    task = team_task(spawn={"team_max_model_calls": 3}, run_id="run-budget")
    long = [turn(search(f"q{i}")) for i in range(10)]
    scripts = Scripts({"w0": list(long), "w1": [turn(search(f"r{i}")) for i in range(10)]})
    _, result = run_team(task, make_deps(tmp_path / "b", scripts))
    assert result.stop_reason == "budget"
    assert sum(len(scripts.llm(n).calls) for n in ("w0", "w1")) <= 4
    assert {a.result.termination_reason for a in result.agents} == {"stopped:budget"}


def test_wait_returns_when_no_teammate_can_send(tmp_path):
    task = team_task(collab={"enabled": True, "sources": "model"}, spawn={"wait_timeout_s": 60})
    wait = tool("wait_for_messages", timeout_s=60)
    scripts = Scripts({"w0": [turn(wait), turn(search("q1")), turn(finalize(doc_for("q1", 0)))], "w1": [turn(wait), turn(search("q2")), turn(finalize(doc_for("q2", 0)))]})
    t0 = time.monotonic()
    _, result = run_team(task, make_deps(tmp_path, scripts))
    assert time.monotonic() - t0 < 10
    outcomes = [e.data["outcome"] for e in result.events if e.kind == "wait"]
    assert len(outcomes) == 2 and set(outcomes) <= {"alone", "messages"}
    assert "alone" in outcomes


def test_message_to_finished_agent_returns_feedback(tmp_path):
    task = team_task(collab={"enabled": True, "sources": "model"})
    scripts = Scripts(
        {
            "w0": [turn(search("q1")), turn(tool("message_agents", to=["w1", "nobody"], text="hello")), turn(finalize(doc_for("q1", 0)))],
            "w1": [turn(search("q2")), turn(finalize(doc_for("q2", 0)))],
        }
    )
    deps = make_deps(tmp_path, scripts)
    task_id = task.request_id
    scripts.gates = {"w0": {0: lambda: wait_for(lambda: any(a["state"] == "done" for a in deps.store.agents(task_id) if a["agent_id"] == "w1"))}}
    _, result = run_team(task, deps)
    feedback = next(m["content"] for m in scripts.llm("w0").calls[2]["messages"] if m["role"] == "tool" and "finished" in m["content"])
    assert "w1 has already finished" in feedback and "no teammate named 'nobody'" in feedback
    assert result.messages == []
    assert [e.data["to"] for e in result.events if e.kind == "message_undeliverable"] == [["w1"]]


def test_team_without_collab_or_spawn_matches_a_plain_session(tmp_path, settings, profiles):
    """Golden harness equivalence: with the team layer off, T-Search sees byte-identical prompts."""
    script = [turn(*[search(f"q{i}", 3) for i in range(1, 6)]), turn(search("q6", 3)), turn(finalize(doc_for("q1", 0), doc_for("q6", 1)))]
    plain = RecordingLLM(list(script))
    runner = SessionRunner(settings, profiles, {CORPUS.corpus_id: CORPUS}, llm_factory=lambda p, s, l: plain, search_factory=lambda c: FakeSearch())
    task = WorkerTask(run_id="r", task_id="w0", query=QUESTION, corpus_id=CORPUS.corpus_id)
    single = runner.run(task, 0, SessionControl(), 0.0)

    scripts = Scripts({"w0": list(script)})
    _, result = run_team(team_task(agents=("w0",)), make_deps(tmp_path, scripts))
    teamed = scripts.llm("w0")
    assert [c["messages"] for c in teamed.calls] == [c["messages"] for c in plain.calls]
    assert [c["raw_tools"] for c in teamed.calls] == [c["raw_tools"] for c in plain.calls]
    agent = result.agents[0].result
    assert [r.chunk_id for r in agent.ranked] == [r.chunk_id for r in single.ranked]
    assert agent.termination_reason == single.termination_reason == "finalized"
