"""Spawn admission: one atomic check-and-insert per requested child, under the bus lock.

Child ids are deterministic (``<parent>.<k>``, k counting the parent's admitted children in call
order), so a spawn re-issued by a restarted parent maps onto the child it already created instead
of creating a new one; a re-issued spawn never consumes cap.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sid_contracts import SpawnConfig, TeamAgent
from sid_contracts.text import is_duplicate

from .bus import AgentRecord, TeamBus


@dataclass
class SpawnRequest:
    label: str
    task: str


@dataclass
class Admitted:
    request: SpawnRequest
    agent: AgentRecord | None
    reason: str | None = None
    existing: bool = False


def _label(raw: str, fallback: str, taken: set[str]) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw.strip())[:32].strip("-") or fallback
    base, n = label, 2
    while label.lower() in taken:
        label, n = f"{base}-{n}", n + 1
    return label


class Admission:
    def __init__(self, bus: TeamBus, cfg: SpawnConfig) -> None:
        self.bus = bus
        self.cfg = cfg

    def _refusal(self, parent: AgentRecord, req: SpawnRequest) -> str | None:
        cfg, agents = self.cfg, self.bus.agents
        if not cfg.enabled:
            return "spawning is off for this team"
        if not req.task.strip():
            return "a task is required"
        if len(agents) >= cfg.max_agents:
            return (
                f"the team is full ({len(agents)} of {cfg.max_agents} agents, finished ones included); "
                "no more can be started in this task, so continue with your own tools"
            )
        live = sum(1 for a in agents.values() if a.state != "done")
        if cfg.max_live and live >= cfg.max_live:
            return f"{live} agents are already running (at most {cfg.max_live} at a time); start more once some finish"
        if parent.depth + 1 > cfg.max_depth:
            return f"helpers cannot be started below depth {cfg.max_depth}"
        if sum(1 for a in agents.values() if a.parent == parent.agent_id) >= cfg.max_children:
            return f"{parent.agent_id} already has {cfg.max_children} helpers"
        if parent.turns < cfg.min_turns_before_spawn:
            return f"helpers can be started after {cfg.min_turns_before_spawn} turns"
        deadline = self.bus.deadline
        if deadline is not None and deadline - time.monotonic() < cfg.min_deadline_left_s:
            return f"less than {cfg.min_deadline_left_s:.0f}s of the deadline is left"
        if not cfg.focus_dedup:
            return None
        focuses = {a.agent_id: a.focus or self.bus.task.question for a in agents.values()}
        for agent_id, focus in focuses.items():
            if is_duplicate(req.task, [focus], cfg.focus_dedup_jaccard):
                return f"the task duplicates {agent_id}'s focus"
        return None

    def admit(
        self,
        parent: AgentRecord,
        requests: list[SpawnRequest],
        start_of: Callable[[SpawnRequest, str], tuple[str, dict[str, Any]]],
    ) -> list[Admitted]:
        """``start_of(request, child_id)`` returns the child's first user input and start record."""
        out: list[Admitted] = []
        bus = self.bus
        with bus.cond:
            for req in requests:
                k = parent.spawn_counter + 1
                child_id = f"{parent.agent_id}.{k}"
                if child_id in bus.agents:
                    parent.spawn_counter = k
                    out.append(Admitted(req, bus.agents[child_id], existing=True))
                    bus.event("spawn_reissued", parent.agent_id, child=child_id)
                    continue
                reason = self._refusal(parent, req)
                if reason is not None:
                    out.append(Admitted(req, None, reason))
                    bus.event("spawn_refused", parent.agent_id, label=req.label, task=req.task[:200], reason=reason)
                    continue
                parent.spawn_counter = k
                taken = {a.label.lower() for a in bus.agents.values() if a.label}
                query, start = start_of(req, child_id)
                rec = AgentRecord(
                    agent_id=child_id,
                    ordinal=bus.next_ordinal(),
                    query=query,
                    label=_label(req.label, child_id, taken),
                    parent=parent.agent_id,
                    depth=parent.depth + 1,
                    focus=req.task,
                    spawned=True,
                    start=start,
                )
                bus.add_agent(rec)
                bus.event(
                    "spawn",
                    parent.agent_id,
                    child=child_id,
                    label=rec.label,
                    task=req.task[:500],
                    context=start.get("context"),
                )
                out.append(Admitted(req, rec))
        return out


def audit(agents: list[TeamAgent], cfg: SpawnConfig) -> list[str]:
    """Cap, depth and per-parent limits that a finished team violated (should always be empty)."""
    problems: list[str] = []
    if len(agents) > cfg.max_agents:
        problems.append(f"{len(agents)} agents > max_agents {cfg.max_agents}")
    for a in agents:
        if a.spawned and a.depth > cfg.max_depth:
            problems.append(f"{a.agent_id} at depth {a.depth} > max_depth {cfg.max_depth}")
    kids: dict[str, int] = {}
    for a in agents:
        if a.spawned and a.parent:
            kids[a.parent] = kids.get(a.parent, 0) + 1
    problems += [f"{p} has {n} children > max_children {cfg.max_children}" for p, n in kids.items() if n > cfg.max_children]
    return problems
