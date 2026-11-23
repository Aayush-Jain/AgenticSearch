"""Per-agent plumbing shared by both loops: slot lease, turn accounting, mailbox and team tools."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from sid_contracts import TeamMessage

from ..instrumentation import CallLedger
from ..session import doc_of
from .admission import SpawnRequest
from .bus import AgentControl, AgentRecord
from .profiles import TEAM_ROLES, render

if TYPE_CHECKING:
    from .runtime import TeamRuntime

DEFAULT_INBOX = "[team messages]\n{{messages}}"
_TOKEN = re.compile(r"\w[\w.:/#-]*")
StartOf = Callable[[SpawnRequest, str], tuple[str, dict[str, Any]]]
TreeFormatter = Callable[[list[AgentRecord]], str]


def team_roles(rt: TeamRuntime) -> list[str]:
    """Team tools offered to agents of this team, in the profile's role order."""
    task = rt.task
    talk = task.collab.enabled and task.collab.sources in ("model", "both")
    roles = []
    if task.spawn.enabled:
        roles.append("spawn")
    if talk:
        roles.append("message")
        if not rt.relay:
            roles.append("wait")
    if task.spawn.enabled or talk:
        roles.append("list")
    return [r for r in TEAM_ROLES if r in roles and r in rt.profile.tools]


class AgentContext:
    def __init__(self, rt: TeamRuntime, rec: AgentRecord) -> None:
        self.rt = rt
        self.rec = rec
        self.bus = rt.bus
        self.task = rt.task
        self.profile = rt.profile
        self.ledger = CallLedger(
            tags={
                "source": "team",
                "owner": f"{rt.bus.team}/{rec.agent_id}",
                "run_id": rt.task.run_id,
                "team": rt.bus.team,
                "agent": rec.agent_id,
                "attempt": rec.attempt,
                "depth": rec.depth,
                "profile": rt.profile.name,
                "loop": rt.profile.loop,
            }
        )
        self.slot: int | None = None
        self.calls: list[dict[str, Any]] = []
        self._prev_prompt_tokens = 0
        self._searches_accounted = 0
        self.t0 = time.perf_counter()
        self.slot_history: list[int] = []

    @property
    def control(self) -> AgentControl:
        return self.rec.control

    @property
    def owner(self) -> str:
        return f"{self.bus.team}/{self.rec.agent_id}"

    def stopped(self) -> str | None:
        return self.control.check()

    # -- slot lease

    def acquire(self) -> bool:
        self.slot = self.rt.pool.acquire(self.owner, should_stop=self.stopped)
        if self.slot is not None:
            self.slot_history.append(self.slot)
        return self.slot is not None

    def release(self) -> None:
        if self.slot is not None:
            self.rt.pool.release(self.slot)
            self.slot = None

    def wait_blocked(self, predicate: Callable[[], Any], timeout: float | None) -> Any:
        """Waits (state ``waiting``) until ``predicate()``; gives the slot back while blocked whenever
        another agent is queued for one, and leases one again before returning."""
        self.bus.set_state(self.rec, "waiting")

        def ready() -> Any:
            value = predicate()
            if value:
                return value
            if self.slot is not None and self.rt.pool.has_waiters():
                self.bus.event("slot_yield", self.rec.agent_id, slot=self.slot)
                self.release()
            return None

        try:
            return self.bus.wait_until(ready, timeout, stop=self.stopped)
        finally:
            if self.slot is None:
                self.acquire()
            self.bus.set_state(self.rec, "running")

    # -- turns

    def before_call(self) -> str | None:
        reason = self.stopped()
        if reason is None:
            reason = self.bus.begin_turn(self.rec)
        if reason is None:
            reason = self.rt.scheduler.gate(self.rec)
        if reason is not None and self.control.halt is None and self.bus.team_check() is None:
            self.control.halt = reason
        return reason

    def after_call(self, prompt_tokens: int, completion_tokens: int, record: dict[str, Any]) -> None:
        fresh = self.ledger.search_calls[self._searches_accounted :]
        for entry in fresh:
            entry.setdefault("turn", self.rec.turns)  # the call whose tool calls ran these searches
        self.bus.end_turn(self.rec, prompt_tokens, completion_tokens)
        searches = len(fresh)
        self._searches_accounted = len(self.ledger.search_calls)
        new_prompt = max(prompt_tokens - self._prev_prompt_tokens, 0) if self._prev_prompt_tokens else prompt_tokens
        self.rt.scheduler.advance(self.rec, new_prompt, completion_tokens, searches)
        self._prev_prompt_tokens = prompt_tokens
        record.setdefault("turn", self.rec.turns)
        record.setdefault("slot_id", self.slot)
        record.setdefault("sim_clock", round(self.rec.clock, 4) if self.rt.scheduler.simulated else None)
        self.calls.append(record)

    def observe(self, doc_ids: list[str]) -> int:
        return self.bus.observe_docs(self.rec, doc_ids)

    def queries(self) -> list[list[Any]]:
        """``[turn, query]`` for every search this agent ran (turn = the model call that asked for it)."""
        return [[e.get("turn", self.rec.turns), e.get("query")] for e in self.ledger.search_calls]

    def mentioned(self, text: str) -> list[str]:
        """Team-seen corpus documents named in ``text`` (chunk or document ids); loops with their own
        id space (sid) replace this."""
        sep = self.rt.corpus_info.chunk_separator
        with self.bus.lock:
            known = self.bus.team_docs
            docs = [doc_of(t.rstrip(".,;:)"), sep) for t in _TOKEN.findall(text)]
            return [d for d in dict.fromkeys(docs) if d in known]

    # -- mailbox

    def _line(self, m: TeamMessage) -> str:
        sender = self.bus.agents.get(m.sender)
        who = m.sender + (f" ({sender.label})" if sender and sender.label and sender.label != m.sender else "")
        return f"- from {who}: {m.body}"

    def inbox(self) -> tuple[str | None, list[TeamMessage]]:
        if not self.task.collab.enabled:
            return None, []
        msgs = self.bus.pending(self.rec, self.rt.scheduler.clock(self.rec))[: self.task.collab.max_batch]
        if not msgs:
            return None, []
        template = self.profile.text("inbox", DEFAULT_INBOX)
        return render(template, messages="\n".join(self._line(m) for m in msgs)), msgs

    def delivered(self, msgs: list[TeamMessage], mode: str) -> None:
        self.bus.deliver(self.rec, msgs, self.rec.turns + 1, mode, self.rt.scheduler.clock(self.rec))

    def share(self, kind: str, body: str, doc_ids: list[str] | None = None) -> None:
        collab = self.task.collab
        if not collab.enabled or collab.sources == "model":
            return
        with self.bus.lock:
            recipients = [a.agent_id for a in self.bus.agents.values() if a.agent_id != self.rec.agent_id and a.state != "done"]
        body = body[: collab.max_message_chars]
        docs = self.mentioned(body) if doc_ids is None else doc_ids
        self.bus.post(self.rec, kind, body, recipients, self.rt.scheduler.clock(self.rec), docs)

    # -- team tools

    def tool_message(self, to: Any, text: Any) -> str:
        names = [to] if isinstance(to, str) else list(to or [])
        live, finished, unknown = self.bus.resolve(names, self.rec.agent_id)
        body = " ".join(str(text or "").split())
        if not body:
            return "error: the message is empty"
        cap = self.task.collab.max_message_chars
        note = f" (cut to {cap} characters)" if len(body) > cap else ""
        if live:
            self.bus.post(self.rec, "model", body[:cap], live, self.rt.scheduler.clock(self.rec), self.mentioned(body[:cap]))
        if finished:
            self.bus.event("message_undeliverable", self.rec.agent_id, to=finished)
        parts = []
        if live:
            parts.append(f"sent to {', '.join(live)}; it arrives with their next tool result{note}")
        parts += [f"{f} has already finished, so it was not delivered" for f in finished]
        parts += [f"no teammate named {u!r}" for u in unknown]
        return "; ".join(parts) if parts else "no recipients (you cannot message yourself)"

    def tool_wait(self, timeout: Any) -> str:
        if self.rt.relay:
            return "wait is unavailable: in relay mode agents run one at a time, so no message can arrive while you wait."
        cap = self.task.spawn.wait_timeout_s
        try:
            limit = min(float(timeout), cap) if timeout is not None else cap
        except (TypeError, ValueError):
            limit = cap
        limit = max(limit, 0.0)
        sched = self.rt.scheduler

        def ready() -> str | None:
            if self.bus.pending(self.rec, sched.clock(self.rec)):
                return "messages"
            if sched.simulated:
                hidden = self.bus.pending(self.rec, None)
                if hidden:
                    self.rec.clock = max(self.rec.clock, min(m.sim_t or 0.0 for m in hidden))
                    return "messages"
            if not self.bus.others_active(self.rec.agent_id):
                return "alone"
            return None

        t0 = time.monotonic()
        outcome = self.wait_blocked(ready, limit)
        waited = time.monotonic() - t0
        self.bus.event("wait", self.rec.agent_id, outcome=outcome or "timeout", waited_s=round(waited, 2))
        if outcome == "messages":
            n = len(self.bus.pending(self.rec, sched.clock(self.rec)))
            return f"{n} new message(s) arrived."
        if outcome == "alone":
            return "No teammate is running, so no message can arrive; continue on your own."
        if self.stopped():
            return "Stopped."
        return f"No message arrived within {limit:.0f}s."

    def tool_list(self) -> str:
        lines = ["id | label | parent | state | turns | new docs | task"]
        with self.bus.lock:
            for a in self.bus.agents.values():
                task = " ".join((a.focus or "the full query").split())[:160]
                me = " (you)" if a.agent_id == self.rec.agent_id else ""
                lines.append(
                    f"{a.agent_id}{me} | {a.label or '-'} | {a.parent or '-'} | {a.state} | {a.turns} | {a.docs_found} | {task}"
                )
        return "\n".join(lines)

    def tool_spawn(self, requests: list[SpawnRequest], start_of: StartOf, tree_format: TreeFormatter) -> str:
        if not requests:
            return "error: no helpers requested"
        admitted = self.rt.admission.admit(self.rec, requests, start_of)
        for a in admitted:
            if a.agent is not None and not a.existing:
                self.rt.start_agent(a.agent)
        kids = [a.agent for a in admitted if a.agent is not None]
        refused = [f"{a.request.label or 'helper'} was not started: {a.reason}" for a in admitted if a.reason]
        if self.task.spawn.style == "tree":
            if kids:
                self.wait_blocked(lambda: all(k.state == "done" for k in kids), None)
                if self.stopped():
                    self.rt.cancel_subtree(self.rec, "parent_done")
                    self.bus.wait_until(lambda: all(k.state == "done" for k in kids), 30.0)
            body = tree_format([k for k in kids if k.state == "done"]) if kids else ""
            return "\n\n".join(p for p in [body, "\n".join(refused)] if p) or "No helper was started."
        lines = []
        for a in admitted:
            if a.agent is None:
                continue
            state = "started" if not a.existing else f"already exists ({a.agent.state})"
            lines.append(f"{a.agent.agent_id} ({a.agent.label}) {state}: {a.request.task}")
        return "\n".join(lines + refused)
