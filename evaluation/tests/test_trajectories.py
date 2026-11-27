"""Trajectory export: one record per agent with calls, lineage and rewards; prefix checks; BCP refused for training."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from test_scoring import DS, worker
from test_team_eval import team_behaviour

from sid_eval import runner, trajectories
from sid_eval.trajectories import export_trajectories, parsed_calls, prompt_sha256, train_allowed
from sid_orchestrator import Deps, FakeTeamRunner, FakeWorkerRunner, Orchestrator, RunConfig

TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
TOOLS_SHA = "t" * 64


def _trace(path: Path, agent: str, tamper: bool = False) -> str:
    """A team-agent trace: two calls in one round; ``tamper`` makes the second prompt disagree with the transcript."""
    transcript = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"question for {agent}"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{\"q\": \"alpha\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "results\n\n[team messages]\n[m1] from root: try beta"},
        {"role": "assistant", "content": "<tool_call>\n{\"name\": \"report\", \"arguments\": {\"ids\": [\"d1\"]}}\n</tool_call>"},
    ]  # fmt: skip
    second = transcript[:4] if not tamper else [*transcript[:3], {"role": "tool", "tool_call_id": "c1", "content": "results"}]
    raw1 = {"content": "", "reasoning": "think", "tool_calls": [{"id": "c1", "name": "search", "arguments": "{\"q\": \"alpha\"}"}]}
    raw2 = {"content": transcript[4]["content"], "reasoning": None, "tool_calls": []}
    calls = [
        {"t": 1.0, "ms": 5.0, "round": 1, "n_messages": 2, "prompt_sha256": prompt_sha256(transcript[:2], TOOLS), "tools_sha256": TOOLS_SHA,
         "raw": raw1, "prompt_tokens": 100, "completion_tokens": 10},
        {"t": 2.0, "ms": 6.0, "round": 1, "n_messages": 4, "prompt_sha256": prompt_sha256(second, TOOLS), "tools_sha256": TOOLS_SHA,
         "raw": raw2, "prompt_tokens": 140, "completion_tokens": 12},
    ]  # fmt: skip
    trace = {"kind": "team_agent", "ledger": {"tool_sets": {TOOLS_SHA: TOOLS, "unused": []}}, "calls": calls, "extra": {"messages": transcript}}
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))
    return str(path)


async def _team_row(tmp_path: Path) -> dict:  # type: ignore[type-arg]
    out = await Orchestrator(Deps(FakeWorkerRunner(worker), None, FakeTeamRunner(team_behaviour))).run(
        "e/F/q1", "question", RunConfig(variant="F", corpus_id=DS.corpus_id), query_id="q1"
    )
    row = out.model_dump(mode="json")
    assert all(a["result"] is None for a in row["team"]["agents"])  # results live in row["results"]
    for res in row["results"]:
        res["trace_ref"] = _trace(tmp_path / f"{res['task_id']}.json.gz", res["task_id"], tamper=res["task_id"] == "root.1")
    return row


@pytest.fixture
def experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    monkeypatch.setattr(trajectories, "load_dataset", lambda name: DS)
    (tmp_path / "e" / "F").mkdir(parents=True)
    (tmp_path / "e" / "experiment.json").write_text(json.dumps({"dataset": "toy", "slice": "dev"}))
    (tmp_path / "e" / "F" / "manifest.json").write_text(json.dumps({"gateway": {"served_model": {"file": "m.gguf", "sha256": "abc"}}}))
    return tmp_path


async def test_export_writes_one_record_per_agent_with_calls_lineage_and_rewards(experiment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trajectories, "train_allowed", lambda corpus: True)
    runner._append(experiment / "e" / "F" / "results.jsonl", await _team_row(experiment))
    path, stats = export_trajectories("e:F")
    assert path == experiment / "e" / "F" / "trajectories.jsonl"
    assert stats == {"rows": 1, "agents": 2, "calls": 4, "prefix_ok": 3, "prefix_checked": 4, "missing_traces": 0}
    root, child = (json.loads(line) for line in path.read_text().splitlines())
    assert root["schema"] == "sid-trajectory/1" and root["train_allowed"] is True and root["variant"] == "F"
    assert root["lineage"] == ["root"] and child["lineage"] == ["root", "root.1"] and child["agent"]["parent"] == "root"
    assert root["model"]["served_model"] == {"file": "m.gguf", "sha256": "abc"} and root["tool_sets"] == {TOOLS_SHA: TOOLS}
    assert root["prefix_ok"] and not child["prefix_ok"] and [c["prefix_ok"] for c in child["calls"]] == [True, False]
    first, second = root["calls"]
    assert first["output"]["reasoning"] == "think" and first["parsed_calls"] == [{"id": "c1", "name": "search", "arguments": {"q": "alpha"}}]
    assert second["parsed_calls"] == [{"id": None, "name": "report", "arguments": {"ids": ["d1"]}}]
    assert second["usage"] == {"prompt_tokens": 140, "completion_tokens": 12} and second["t"] == 2.0
    assert root["rounds"][0][3]["content"].endswith("try beta")  # injected messages are part of the exported prompt
    assert root["messages_received"] == [{"msg_id": "m1", "turn": 4, "mode": "tool_result"}] and child["messages_sent"] == ["m1"]
    # qrels q1: d1, d9 relevant. Fused: d2, d1, d4, d3, d77 (RRF); root ranks d1 d2 d3, root.1 ranks d2 d4 d77.
    assert root["reward"]["team"] == child["reward"]["team"] and root["reward"]["team"]["recall@10"] == 0.5
    assert root["reward"]["agent"]["recall@10"] == 0.5 and child["reward"]["agent"]["recall@10"] == 0.0
    assert (root["reward"]["unique_top10"], root["reward"]["unique_relevant_top10"]) == (2, 1)
    assert (child["reward"]["unique_top10"], child["reward"]["unique_relevant_top10"]) == (2, 0)


async def test_eval_only_datasets_are_marked_and_refused_for_training(experiment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert train_allowed("bcp-v1") is False and train_allowed("scifact-v1") is True
    runner._append(experiment / "e" / "F" / "results.jsonl", await _team_row(experiment))
    monkeypatch.setattr(trajectories, "load_dataset", lambda name: type(DS)("bcp", "bcp-v1", DS.queries, DS.qrels, {}))
    path, _ = export_trajectories("e:F")
    assert all(json.loads(line)["train_allowed"] is False for line in path.read_text().splitlines())
    with pytest.raises(SystemExit, match="eval_only"):
        export_trajectories("e:F", for_training=True)
    with pytest.raises(SystemExit, match="no agents"):
        export_trajectories("e:A")


def test_parsed_calls_reports_bad_arguments() -> None:
    raw = {"content": "", "tool_calls": [{"id": "x", "name": "search", "arguments": "{oops"}]}
    assert parsed_calls(raw) == [{"id": "x", "name": "search", "arguments": None, "error": "arguments are not valid JSON"}]
    assert parsed_calls({"content": "<tool_call>not json</tool_call>"})[0]["error"] == "tool call is not valid JSON"
    assert parsed_calls(None) == []
