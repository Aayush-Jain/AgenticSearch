"""Synthetic gateway traces in the shape team/runtime.py writes (kind team_agent), for ART-free tests."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from sid_train import settings
from sid_train.trajectory import prompt_sha256

SEARCH = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
REPORT = [{"type": "function", "function": {"name": "report_helpful_ids", "parameters": {}}}]


def choice(content: str = "", call: tuple[str, str] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if call:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": call[0], "arguments": call[1]}}]
    return {"index": 0, "finish_reason": "tool_calls", "message": message,
            "logprobs": {"content": [{"token": "token_id:1", "logprob": -0.5, "top_logprobs": []}]}}  # fmt: skip


def agent_trace(agent: str = "root", tool_messages: tuple[str, ...] = ("Results ...",), termination: str = "reported",
                break_hash: bool = False) -> dict[str, Any]:  # fmt: skip
    """system, user, then (assistant search call, tool result)* and a final report call."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"task of {agent}"}]
    calls: list[dict[str, Any]] = []
    for i, result in enumerate(tool_messages):
        c = choice(call=("search", f'{{"queries":["q{i}"]}}'))
        calls.append({"n_messages": len(messages), "prompt_sha256": prompt_sha256(messages, SEARCH), "tools_sha256": "S",
                      "raw": {"choice": c}})  # fmt: skip
        messages.append({"role": "assistant", "content": "", "tool_calls": c["message"]["tool_calls"]})
        messages.append({"role": "tool", "tool_call_id": "c1", "content": result})
    c = choice(call=("report_helpful_ids", '{"ids":["000001"]}'))
    calls.append({"n_messages": len(messages), "prompt_sha256": prompt_sha256(messages, REPORT), "tools_sha256": "R", "raw": {"choice": c}})
    messages.append({"role": "assistant", "content": "", "tool_calls": c["message"]["tool_calls"]})
    if break_hash:
        calls[0]["prompt_sha256"] = "0" * 64
    return {
        "kind": "team_agent", "agent": agent, "calls": calls,
        "ledger": {"tool_sets": {"S": SEARCH, "R": REPORT}},
        "extra": {"messages": messages},
        "result": {"termination_reason": termination},
    }  # fmt: skip


def write_trace(path: Path, trace: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))
    return str(path)


@pytest.fixture
def track_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """runs/track-b and its ART directory under tmp_path, for every module that reads them."""
    from sid_train import art_api, evaluate, prune, runtime, train

    root = tmp_path / "track-b"
    for mod in (settings, runtime, train, prune):
        monkeypatch.setattr(mod, "TRACK_B", root)
    for mod in (settings, art_api):
        monkeypatch.setattr(mod, "ART_DIR", root / "art")
    assert evaluate  # evaluate reads arm_dir() from settings
    return root
