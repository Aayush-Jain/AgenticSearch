"""Episode -> trainable histories, without importing ART (art_api.py converts them).

One team episode becomes one ART Trajectory: the root's conversation is the main history and
every other agent (and, for TB-coord, every coordinator call) is an additional history. ART
tokenises each history separately and spreads the trajectory's weight across them, so a team
counts once whatever its size.

What trains is only each agent's own sampled tokens: an item ``{"choice": <raw OpenAI choice with
logprobs>}`` marks a call the agent made; every other item (system prompt, tool results, received
messages, the forked parent's turns copied into a child) is plain context.

A call is trained only if its prompt can be rebuilt exactly from the agent's final message list
(the gateway records each call's prompt hash); a mismatch becomes context and is counted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def prompt_sha256(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    """Same as sid_gateway.instrumentation.prompt_sha256 (tests/test_trajectory.py pins the pair)."""
    raw = json.dumps({"messages": messages, "tools": tools or []}, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class History:
    owner: str  # agent id, or coordinator:<kind>:<n>
    role: str  # agent | coordinator
    items: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None

    @property
    def n_trained(self) -> int:
        return sum(1 for i in self.items if "choice" in i)


@dataclass
class Built:
    histories: list[History] = field(default_factory=list)
    trained_calls: int = 0
    skipped_calls: int = 0  # no logprobs, or the prompt could not be rebuilt

    def add(self, other: Built) -> None:
        self.histories += other.histories
        self.trained_calls += other.trained_calls
        self.skipped_calls += other.skipped_calls


def agent_histories(agent_id: str, trace: dict[str, Any]) -> Built:
    """Histories of one agent: consecutive calls with the same tool list share a history (the last,
    report-only turn gets its own, since an ART history has one tool list)."""
    messages: list[dict[str, Any]] = (trace.get("extra") or {}).get("messages") or []
    tool_sets: dict[str, list[dict[str, Any]]] = (trace.get("ledger") or {}).get("tool_sets") or {}
    out = Built()
    usable: list[dict[str, Any]] = []
    for call in trace.get("calls") or []:
        n = call.get("n_messages")
        choice = (call.get("raw") or {}).get("choice")
        tools = tool_sets.get(call.get("tools_sha256") or "")
        ok = (
            choice is not None
            and isinstance(n, int)
            and n < len(messages)
            and messages[n].get("role") == "assistant"
            and prompt_sha256(messages[:n], tools) == call.get("prompt_sha256")
        )
        if ok:
            usable.append(call)
        else:
            out.skipped_calls += 1
    groups: list[list[dict[str, Any]]] = []
    for call in usable:
        if groups and groups[-1][0].get("tools_sha256") == call.get("tools_sha256"):
            groups[-1].append(call)
        else:
            groups.append([call])
    for group in groups:
        at = {c["n_messages"]: c for c in group}
        last = max(at)
        items = [{"choice": at[i]["raw"]["choice"]} if i in at else m for i, m in enumerate(messages[: last + 1])]
        tools = tool_sets.get(group[0].get("tools_sha256") or "") or None
        out.histories.append(History(agent_id, "agent", items, tools))
        out.trained_calls += len(group)
    return out


def coordinator_histories(records: list[dict[str, Any]]) -> Built:
    """TB-coord: each coordinator call (plan, clues, read, assess) is a one-turn history."""
    out = Built()
    counts: dict[str, int] = {}
    for rec in records:
        choice = rec.get("choice") or {}
        if not (choice.get("logprobs") or {}).get("content"):
            out.skipped_calls += 1
            continue
        n = counts[rec["kind"]] = counts.get(rec["kind"], 0) + 1
        items = [*rec["messages"], {"choice": choice}]
        out.histories.append(History(f"coordinator:{rec['kind']}:{n}", "coordinator", items))
        out.trained_calls += 1
    return out


def episode_histories(
    traces: dict[str, dict[str, Any]], root: str | None, coordinator: list[dict[str, Any]] | None = None
) -> Built:
    """The root first (ART's main history), then the other agents in id order, then the coordinator."""
    out = Built()
    order = sorted(traces, key=lambda a: (a != root, a))
    for agent_id in order:
        out.add(agent_histories(agent_id, traces[agent_id]))
    if coordinator:
        out.add(coordinator_histories(coordinator))
    return out


def sft_messages(history: History, replace_system: tuple[str, str] | None = None) -> list[dict[str, Any]]:
    """A history as plain chat messages for supervised warm starts: each trained choice becomes the
    assistant message it produced. ``replace_system=(old, new)`` edits the system prompt (R1 strips
    the fork hint it sampled with)."""
    out: list[dict[str, Any]] = []
    for item in history.items:
        if "choice" in item:
            msg = dict(item["choice"].get("message") or {})
            entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                entry["tool_calls"] = [
                    {"id": tc.get("id"), "type": "function", "function": tc.get("function")} for tc in msg["tool_calls"]
                ]
            out.append(entry)
        elif replace_system and item.get("role") == "system":
            old, new = replace_system
            out.append({**item, "content": str(item.get("content") or "").replace(old, new)})
        else:
            out.append(item)
    return out
