"""Within a round, every model call's prompt is a prefix of the exported transcript (the token
alignment RL needs). Checked on the traces of team agents (all delivery modes, rounds, team-only
turns, sid forks) and of plain sessions, against the sha256 taken when each prompt was sent."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from conftest import CORPUS, FakeSearch, doc_for, tool, turn
from team_fakes import QUESTION, RecordingLLM, Scripts, finalize, make_deps, run_team, search, team_task
from team_scenario import chats, round_scripts, round_task, scenario_task

from sid_contracts import WorkerTask
from sid_gateway.instrumentation import SessionControl, prompt_sha256
from sid_gateway.session import SessionRunner
from sid_gateway.team import TeamStore


def _checked_calls(trace_dir: Path) -> int:
    checked = 0
    for path in sorted(trace_dir.rglob("*.json.gz")):
        trace = json.loads(gzip.decompress(path.read_bytes()))
        tool_sets = trace["ledger"]["tool_sets"]
        if trace.get("kind") == "team_agent":
            extra = trace["extra"]
            records = trace["calls"]
            rounds = extra["result"]["all_round_messages"] if extra.get("result") else [extra["messages"]]
        else:
            records, rounds = trace["ledger"]["model"], trace["result"]["all_round_messages"]
        for rec in records:
            if rec.get("raw") is None:
                continue
            prompt = rounds[rec["round"] - 1][: rec["n_messages"]]
            assert len(prompt) == rec["n_messages"], (path.name, rec["round"])
            assert prompt_sha256(prompt, tool_sets[rec["tools_sha256"]]) == rec["prompt_sha256"], (path.name, rec["round"], rec["n_messages"])
            assert rec["t"] > 0 and rec["ms"] >= 0
            checked += 1
    return checked


@pytest.mark.parametrize("delivery", ["tool_result", "next_turn"])
def test_team_prompts_are_prefixes_of_the_transcript(tmp_path, delivery):
    task = team_task(collab={"enabled": True, "delivery": delivery, "sources": "both", "share_on": ["finalize"]})
    mixed = turn(search("q1"), tool("message_agents", to=["w1"], text="look at the alpha chunks"))
    listing = [turn(tool("list_agents")) for _ in range(7)]  # team-only turns, past the cap of 6
    scripts = Scripts(
        {
            "w0": [mixed, *listing, turn(finalize(doc_for("q1", 0)))],
            "w1": [turn(search("q2")), turn(search("q3")), turn(search("q4")), turn(finalize(doc_for("q2", 0)))],
        }
    )
    _, result = run_team(task, make_deps(tmp_path, scripts))
    assert result.status == "ok"
    assert _checked_calls(tmp_path / "traces") == len(scripts.llm("w0").calls) + len(scripts.llm("w1").calls)


def test_round_start_prompts_are_prefixes_within_each_round(tmp_path):
    _, result = run_team(round_task(), make_deps(tmp_path, round_scripts()))
    assert result.status == "ok" and max(a.result.rounds_completed for a in result.agents) == 2
    assert _checked_calls(tmp_path / "traces") == 6


@pytest.mark.parametrize("context", ["fresh", "forked"])
def test_sid_team_prompts_are_prefixes_of_the_transcript(tmp_path, context):
    store = TeamStore(tmp_path / "teams.sqlite")
    task = scenario_task().model_copy(update={"spawn": scenario_task().spawn.model_copy(update={"context": context})})
    _, result = run_team(task, make_deps(tmp_path, chats=chats(store), store=store))
    assert result.status == "ok" and [a.agent_id for a in result.agents] == ["root", "root.1"]
    assert _checked_calls(tmp_path / "traces") == 7


def test_session_prompts_are_prefixes_of_each_round(tmp_path, settings, profiles):
    save = tool(
        "save_and_advance",
        saved_chunks=[{"chunk_id": doc_for("q1", 0), "reason": "saved: names the alpha entity clearly"}],
        drop_from_saved=[],
        covered_concepts=["alpha"],
        unresolved_concepts=["beta"],
        round_summary="Searched six angles on alpha and found one solid supporting chunk for it.",
        next_round_goal="Find direct evidence for the beta constraint.",
    )
    script = [turn(*[search(f"q{i}") for i in range(1, 6)]), turn(search("q6")), turn(save), turn(finalize(doc_for("q1", 0)))]
    runner = SessionRunner(settings, profiles, {CORPUS.corpus_id: CORPUS}, llm_factory=lambda p, s, l: RecordingLLM(script), search_factory=lambda c: FakeSearch())
    out = runner.run(WorkerTask(run_id="r", task_id="w0", query=QUESTION, corpus_id=CORPUS.corpus_id), 0, SessionControl(), 0.0)
    assert out.status == "ok" and out.rounds_completed == 2
    assert _checked_calls(settings.state_dir / "traces") == 4
