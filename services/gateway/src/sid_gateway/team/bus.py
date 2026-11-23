"""The team bus: agent records, the mailbox, events and team-wide counters for one team.

All mutable team state lives here behind one re-entrant lock with a condition variable; every
change that another agent could be waiting for notifies it. Each change is committed to the
``TeamStore`` before the lock is released, so the in-memory view never runs ahead of disk.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from sid_contracts import TeamAgent, TeamDelivery, TeamEvent, TeamMessage, TeamTask, WorkerResult

from ..instrumentation import SessionControl
from .store import TeamStore

# Stop reasons that end an agent as cancelled/deadline; every other reason is a rule-based stop
# (status ok, termination "stopped:<reason>").
CANCEL_STATUS = {
    "cancelled": "cancelled",
    "parent_done": "cancelled",
    "shutdown": "cancelled",
    "deadline_exceeded": "deadline_exceeded",
}


@dataclass
class AgentControl(SessionControl):
    """Per-agent stop switch: own cancel, team cancel/deadline/halt, and rule-based halts."""

    bus: TeamBus | None = None
    halt: str | None = None

    def check(self) -> str | None:
        if self.cancel_event.is_set():
            return self.halt if self.halt in CANCEL_STATUS else "cancelled"
        if self.bus is not None:
            reason = self.bus.team_check()
            if reason is not None:
                return reason
        if self.halt is not None:
            return self.halt
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "deadline_exceeded"
        return None


@dataclass
class AgentRecord:
    agent_id: str
    ordinal: int
    query: str
    label: str = ""
    parent: str | None = None
    depth: int = 0
    focus: str | None = None
    spawned: bool = False
    attempt: int = 1
    state: str = "pending"
    start: dict[str, Any] = field(default_factory=dict)
    result: WorkerResult | None = None
    stop_reason: str | None = None
    abstained: bool = False
    turns: int = 0
    docs_found: int = 0
    report: str = ""
    calls_total: int = 0  # across attempts, so team budgets survive a restart
    tokens_total: int = 0
    # in memory only
    control: AgentControl = field(default_factory=AgentControl)
    spawn_counter: int = 0
    new_docs_since_turn: int = 0
    no_progress: int = 0
    clock: float = 0.0
    thread: threading.Thread | None = None

    def row(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "ordinal": self.ordinal,
            "query": self.query,
            "label": self.label,
            "parent": self.parent,
            "depth": self.depth,
            "focus": self.focus,
            "spawned": self.spawned,
            "attempt": self.attempt,
            "state": self.state,
            "start": self.start,
            "result": self.result.model_dump(mode="json") if self.result is not None else None,
            "stop_reason": self.stop_reason,
            "abstained": self.abstained,
            "turns": self.turns,
            "docs_found": self.docs_found,
            "report": self.report,
            "calls_total": self.calls_total,
            "tokens_total": self.tokens_total,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> AgentRecord:
        data = dict(row)
        result = data.pop("result", None)
        rec = cls(**data)
        rec.result = WorkerResult.model_validate(result) if result else None
        return rec

    def view(self, with_result: bool = True) -> TeamAgent:
        return TeamAgent(
            agent_id=self.agent_id,
            label=self.label,
            parent=self.parent,
            depth=self.depth,
            attempt=self.attempt,
            query=self.query,
            focus=self.focus,
            spawned=self.spawned,
            state=self.state,  # type: ignore[arg-type]
            abstained=self.abstained,
            stop_reason=self.stop_reason,
            turns=self.turns,
            report=self.report,
            result=self.result if with_result else None,
        )


def message_id(team: str, sender: str, attempt: int, sender_seq: int) -> str:
    return hashlib.sha256(f"{team}|{sender}|{attempt}|{sender_seq}".encode()).hexdigest()[:16]


class TeamBus:
    def __init__(self, task: TeamTask, store: TeamStore, deadline: float | None = None) -> None:
        self.task = task
        self.team = task.request_id
        self.store = store
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.agents: dict[str, AgentRecord] = {}
        self.messages: list[TeamMessage] = []
        self.delivered: set[tuple[str, str, int]] = set()
        self._msg_seq = 0
        self._ev_seq = 0
        self._sender_seq: dict[tuple[str, int], int] = {}
        self.cancel_event = threading.Event()
        self.shutdown = threading.Event()
        self.deadline = deadline
        self.halt: str | None = None
        self.team_docs: set[str] = set()
        self.model_calls = 0
        self.tokens = 0
        self.team_no_progress = 0

    # -- recovery

    def load(self) -> None:
        with self.lock:
            for row in self.store.agents(self.team):
                rec = AgentRecord.from_row(row)
                rec.control.bus = self
                self.agents[rec.agent_id] = rec
                self.model_calls += rec.calls_total
                self.tokens += rec.tokens_total
            self.messages = self.store.messages(self.team)
            self._msg_seq = max((m.seq for m in self.messages), default=-1) + 1
            for m in self.messages:
                key = (m.sender, m.sender_attempt)
                self._sender_seq[key] = self._sender_seq.get(key, 0) + 1
            for d in self.store.deliveries(self.team):
                self.delivered.add((d.msg_id, d.recipient, d.recipient_attempt))
            events = self.store.events(self.team)
            self._ev_seq = max((e.seq for e in events), default=-1) + 1

    # -- team-level control

    def team_check(self) -> str | None:
        if self.shutdown.is_set():
            return "shutdown"
        if self.cancel_event.is_set():
            return "cancelled"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "deadline_exceeded"
        return self.halt

    def halt_team(self, reason: str) -> None:
        with self.cond:
            if self.halt is None:
                self.halt = reason
                self.event("team_halt", None, reason=reason)
            self.cond.notify_all()

    def notify(self) -> None:
        with self.cond:
            self.cond.notify_all()

    def wait_until(
        self, predicate: Callable[[], Any], timeout: float | None, stop: Callable[[], Any] = lambda: None
    ) -> Any:
        """Blocks under the bus lock until ``predicate()`` is truthy (returned), ``stop()`` is truthy
        or the timeout passes (None)."""
        end = None if timeout is None else time.monotonic() + timeout
        with self.cond:
            while True:
                value = predicate()
                if value:
                    return value
                if stop():
                    return None
                remaining = 0.25 if end is None else end - time.monotonic()
                if remaining <= 0:
                    return None
                self.cond.wait(min(remaining, 0.25))

    # -- events

    def event(self, kind: str, agent: str | None = None, **data: Any) -> TeamEvent:
        with self.cond:
            ev = TeamEvent(seq=self._ev_seq, t=time.time(), kind=kind, agent=agent, data=data)
            self._ev_seq += 1
            self.store.add_event(self.team, ev)
            self.cond.notify_all()
            return ev

    # -- agents

    def add_agent(self, rec: AgentRecord) -> AgentRecord:
        with self.cond:
            rec.control.bus = self
            self.store.put_agent(self.team, rec.row())
            self.agents[rec.agent_id] = rec
            self.cond.notify_all()
            return rec

    def save_agent(self, rec: AgentRecord) -> None:
        with self.cond:
            self.store.put_agent(self.team, rec.row())
            self.cond.notify_all()

    def set_state(self, rec: AgentRecord, state: str) -> None:
        with self.cond:
            if rec.state != state:
                rec.state = state
                self.store.put_agent(self.team, rec.row())
                self.cond.notify_all()

    def next_ordinal(self) -> int:
        with self.lock:
            return max((a.ordinal for a in self.agents.values()), default=-1) + 1

    def children(self, agent_id: str) -> list[AgentRecord]:
        with self.lock:
            return [a for a in self.agents.values() if a.parent == agent_id]

    def descendants(self, agent_id: str) -> list[AgentRecord]:
        with self.lock:
            out: list[AgentRecord] = []
            frontier = [agent_id]
            while frontier:
                kids = [a for a in self.agents.values() if a.parent in frontier]
                out += kids
                frontier = [k.agent_id for k in kids]
            return out

    def others_active(self, agent_id: str) -> bool:
        """Another agent is running or about to run (so a message could still arrive)."""
        with self.lock:
            return any(a.state in ("pending", "running") for a in self.agents.values() if a.agent_id != agent_id)

    def all_done(self) -> bool:
        with self.lock:
            return all(a.state == "done" for a in self.agents.values())

    def resolve(self, names: Iterable[str], sender: str) -> tuple[list[str], list[str], list[str]]:
        """Recipient names (ids or labels, or "all") -> (live recipients, finished, unknown)."""
        with self.lock:
            live, finished, unknown = [], [], []
            for raw in names:
                name = str(raw).strip()
                if name.lower() in ("all", "*", "everyone"):
                    live += [a.agent_id for a in self.agents.values() if a.agent_id != sender and a.state != "done"]
                    continue
                match = self.agents.get(name) or next(
                    (a for a in self.agents.values() if a.label and a.label.lower() == name.lower()), None
                )
                if match is None:
                    unknown.append(name)
                elif match.agent_id == sender:
                    continue
                elif match.state == "done":
                    finished.append(match.agent_id)
                else:
                    live.append(match.agent_id)
            dedup = list(dict.fromkeys(live))
            return dedup, list(dict.fromkeys(finished)), unknown

    # -- progress and budgets

    def observe_docs(self, rec: AgentRecord, doc_ids: Iterable[str]) -> int:
        with self.cond:
            new = [d for d in dict.fromkeys(doc_ids) if d and d not in self.team_docs]
            if new:
                self.team_docs.update(new)
                rec.docs_found += len(new)
                rec.new_docs_since_turn += len(new)
                self.team_no_progress = 0
            return len(new)

    def begin_turn(self, rec: AgentRecord) -> str | None:
        """Called once before each model call of ``rec``; returns a rule-based stop reason."""
        cfg = self.task.spawn
        with self.cond:
            if rec.turns > 0 and rec.new_docs_since_turn == 0:
                rec.no_progress += 1
                self.team_no_progress += 1
            elif rec.new_docs_since_turn:
                rec.no_progress = 0
            rec.new_docs_since_turn = 0
            if cfg.team_max_model_calls and self.model_calls >= cfg.team_max_model_calls:
                self.halt_team("budget")
            if cfg.team_max_tokens and self.tokens >= cfg.team_max_tokens:
                self.halt_team("budget")
            if cfg.team_no_progress_turns and self.team_no_progress >= cfg.team_no_progress_turns:
                self.halt_team("team_no_progress")
            if self.halt is not None:
                return self.halt
            if cfg.agent_no_progress_turns and rec.no_progress >= cfg.agent_no_progress_turns:
                return "no_progress"
            if cfg.agent_max_turns and rec.turns >= cfg.agent_max_turns:
                return "max_turns"
            return None

    def end_turn(self, rec: AgentRecord, prompt_tokens: int, completion_tokens: int) -> None:
        with self.cond:
            rec.turns += 1
            rec.calls_total += 1
            rec.tokens_total += prompt_tokens + completion_tokens
            self.model_calls += 1
            self.tokens += prompt_tokens + completion_tokens
            self.store.put_agent(self.team, rec.row())
            self.cond.notify_all()

    # -- mailbox

    def post(
        self,
        sender: AgentRecord,
        kind: str,
        body: str,
        recipients: list[str],
        sim_t: float | None = None,
        doc_ids: list[str] | None = None,
    ) -> TeamMessage | None:
        if not recipients:
            return None
        with self.cond:
            key = (sender.agent_id, sender.attempt)
            sender_seq = self._sender_seq.get(key, 0)
            self._sender_seq[key] = sender_seq + 1
            msg = TeamMessage(
                msg_id=message_id(self.team, sender.agent_id, sender.attempt, sender_seq),
                seq=self._msg_seq,
                sender=sender.agent_id,
                sender_attempt=sender.attempt,
                sender_turn=sender.turns,
                recipients=recipients,
                kind=kind,  # type: ignore[arg-type]
                body=body,
                doc_ids=list(doc_ids or []),
                created_at=time.time(),
                sim_t=sim_t,
            )
            if self.store.add_message(self.team, msg):
                self._msg_seq += 1
                self.messages.append(msg)
                turns = {r: self.agents[r].turns for r in recipients if r in self.agents}
                self.event("message", sender.agent_id, msg_id=msg.msg_id, msg_kind=kind, recipients=recipients, recipient_turns=turns)
            self.cond.notify_all()
            return msg

    def pending(self, rec: AgentRecord, clock: float | None = None) -> list[TeamMessage]:
        with self.lock:
            return [
                m
                for m in self.messages
                if rec.agent_id in m.recipients
                and (m.msg_id, rec.agent_id, rec.attempt) not in self.delivered
                and (clock is None or m.sim_t is None or m.sim_t <= clock)
            ]

    def deliver(self, rec: AgentRecord, msgs: list[TeamMessage], turn: int, mode: str, sim_t: float | None) -> None:
        if not msgs:
            return
        with self.cond:
            now = time.time()
            rows = [
                TeamDelivery(
                    msg_id=m.msg_id,
                    recipient=rec.agent_id,
                    recipient_attempt=rec.attempt,
                    turn=turn,
                    mode=mode,
                    delivered_at=now,
                    sim_t=sim_t,
                )
                for m in msgs
            ]
            self.store.add_deliveries(self.team, rows)
            self.delivered.update((m.msg_id, rec.agent_id, rec.attempt) for m in msgs)
            self.cond.notify_all()
