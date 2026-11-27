"""Runs one team: one thread per agent, each holding a llama-server slot lease while it runs.

A team starts with its initial agents; agents may spawn more (admission under the bus lock). The
team ends when every agent is done. A gateway restart resumes the team from the store: finished
agents keep their results, every other agent restarts as a new attempt from its start record and
receives the messages addressed to it (once per attempt).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sid_contracts import CorpusInfo, TeamJob, TeamResult, Usage, WorkerResult, WorkerTask

from ..profiles import Profile
from ..session import _safe, emit_agent_end, write_trace
from ..slots import SlotPool
from .admission import Admission, audit
from .bus import CANCEL_STATUS, AgentRecord, TeamBus
from .context import AgentContext
from .corpus import CorpusClient
from .docview import TeamDocs
from .profiles import AgentProfile
from .schedule import Scheduler
from .store import TeamStore

log = logging.getLogger(__name__)


@dataclass
class TeamDeps:
    store: TeamStore
    pool: SlotPool
    agent_profiles: dict[str, AgentProfile]
    harness_profiles: dict[str, Profile]
    corpora: dict[str, CorpusInfo]
    corpus_factory: Callable[[str], CorpusClient]
    llm_factory: Callable[..., Any]
    chat_factory: Callable[..., Any]
    trace_dir: Path
    relay: bool = False


class TeamRuntime:
    def __init__(self, job: TeamJob, deps: TeamDeps) -> None:
        task = job.task
        self.job = job
        self.task = task
        self.deps = deps
        self.profile = deps.agent_profiles[task.agent_profile]
        self.harness_profile = deps.harness_profiles[self.profile.harness_profile] if self.profile.loop == "tsearch" else None
        self.corpus_info = deps.corpora[task.corpus_id]
        self.corpus = deps.corpus_factory(task.corpus_id)
        deadline = None
        if task.deadline_s:
            started = job.started_at or time.time()
            deadline = time.monotonic() + (started + task.deadline_s - time.time())
        self.bus = TeamBus(task, deps.store, deadline)
        self.bus.load()
        self.pool = deps.pool
        self.relay = deps.relay
        self.admission = Admission(self.bus, task.spawn)
        self.scheduler = Scheduler(task.schedule, self.bus)
        self.team_docs = TeamDocs(task.request_id, deps.store, self.corpus)
        self._contexts: dict[str, AgentContext] = {}
        self._threads: list[threading.Thread] = []

    # -- helpers used by loops

    def worker_task(self, rec: AgentRecord) -> WorkerTask:
        return WorkerTask(
            run_id=self.task.run_id,
            task_id=rec.agent_id,
            attempt=rec.attempt,
            query=rec.query,
            focus=rec.focus,
            corpus_id=self.task.corpus_id,
            profile=self.profile.name,
        )

    @staticmethod
    def queue_ms(ctx: AgentContext) -> float:
        started = getattr(ctx, "started_at", None)
        return (started - ctx.queued_at) * 1000 if started else 0.0

    # -- control

    def cancel(self) -> None:
        self.bus.cancel_event.set()
        self.bus.event("team_cancel")
        self.bus.notify()

    def shutdown(self) -> None:
        self.bus.shutdown.set()
        self.bus.notify()

    def cancel_subtree(self, rec: AgentRecord, reason: str) -> None:
        for d in self.bus.descendants(rec.agent_id):
            if d.state != "done" and not d.control.cancel_event.is_set():
                d.control.halt = reason
                d.control.cancel_event.set()
                self.bus.event("agent_cancel", d.agent_id, reason=reason, by=rec.agent_id)
        self.bus.notify()

    # -- lifecycle

    def run(self) -> TeamResult | None:
        try:
            return self._run()
        finally:
            close = getattr(self.corpus, "close", None)
            if close is not None:
                close()

    def _run(self) -> TeamResult | None:
        t0 = time.perf_counter()
        bus = self.bus
        if not bus.agents:
            for i, spec in enumerate(self.task.agents):
                bus.add_agent(
                    AgentRecord(
                        agent_id=spec.name,
                        ordinal=i,
                        query=spec.query,
                        label=spec.name,
                        focus=spec.focus,
                        start={"context": "initial"},
                    )
                )
            bus.event(
                "team_start",
                None,
                agents=[a.name for a in self.task.agents],
                profile=self.profile.name,
                profile_hash=self.profile.hash,
                relay=self.relay,
            )
        else:
            bus.event("team_resumed", None, restarts=self.job.restarts)
            for rec in bus.agents.values():
                if rec.state != "done":
                    rec.attempt += 1
                    rec.state = "pending"
                    rec.turns = 0
                    bus.save_agent(rec)
        for rec in sorted(bus.agents.values(), key=lambda a: a.ordinal):
            if rec.state != "done":
                self.start_agent(rec)
        bus.wait_until(bus.all_done, None, stop=lambda: bus.shutdown.is_set() and not self._alive())
        for t in list(self._threads):
            t.join(timeout=5.0)
        if bus.shutdown.is_set():
            return None
        return self._result((time.perf_counter() - t0) * 1000)

    def _alive(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start_agent(self, rec: AgentRecord) -> None:
        t = threading.Thread(target=self._agent_main, args=(rec,), name=f"agent-{rec.agent_id}", daemon=True)
        rec.thread = t
        self._threads.append(t)
        t.start()

    def _agent_main(self, rec: AgentRecord) -> None:
        ctx = AgentContext(self, rec)
        ctx.queued_at = time.time()  # type: ignore[attr-defined]
        self._contexts[rec.agent_id] = ctx
        result: WorkerResult | None = None
        extra: dict[str, Any] = {}
        try:
            if not ctx.acquire():
                reason = ctx.stopped() or "cancelled"
                result = self._empty_result(rec, CANCEL_STATUS.get(reason, "cancelled"), f"{reason}_before_start")
            else:
                ctx.started_at = time.time()  # type: ignore[attr-defined]
                self.bus.set_state(rec, "running")
                self.bus.event("agent_start", rec.agent_id, attempt=rec.attempt, slot=ctx.slot)
                if self.profile.loop == "tsearch":
                    from .loops import tsearch as loop
                else:
                    from .loops import generic as loop  # type: ignore[no-redef]
                result, extra = loop.run(ctx)
        except Exception as exc:  # noqa: BLE001 - one agent's crash never takes the team down
            log.exception("agent %s/%s crashed", self.task.request_id, rec.agent_id)
            result = self._empty_result(rec, "error", repr(exc))
        try:
            self._finish(rec, ctx, result, extra)
        finally:
            ctx.release()

    def _empty_result(self, rec: AgentRecord, status: str, error: str) -> WorkerResult:
        return WorkerResult(
            run_id=self.task.run_id,
            task_id=rec.agent_id,
            attempt=rec.attempt,
            corpus_id=self.task.corpus_id,
            corpus_version=self.corpus_info.version,
            profile=self.profile.name,
            profile_hash=self.profile.hash,
            status=status,  # type: ignore[arg-type]
            error=error,
        )

    def _finish(self, rec: AgentRecord, ctx: AgentContext, result: WorkerResult | None, extra: dict[str, Any]) -> None:
        if self.bus.shutdown.is_set():
            return
        if result is None:
            result = self._empty_result(rec, "error", "no_result")
        try:
            result.trace_ref, result.trace_sha256 = self._write_trace(rec, ctx, result, extra)
        except Exception:  # noqa: BLE001 - a trace write failure must not lose the result
            log.exception("trace write failed for %s", rec.agent_id)
        bus = self.bus
        with bus.cond:
            rec.result = result
            rec.stop_reason = ctx.control.stop_reason
            if self.profile.loop == "tsearch":
                rec.abstained = result.status == "ok" and not result.ranked
            rec.state = "done"
            bus.save_agent(rec)
            bus.event(
                "agent_done",
                rec.agent_id,
                attempt=rec.attempt,
                status=result.status,
                termination=result.termination_reason,
                ranked=len(result.ranked),
                turns=rec.turns,
                new_docs=rec.docs_found,
                abstained=rec.abstained,
                queries=ctx.queries(),
            )
        emit_agent_end(ctx.ledger, result, slots=ctx.slot_history, turns=rec.turns)
        if self.task.spawn.style == "tree":
            self.cancel_subtree(rec, "parent_done")
        bus.notify()

    def _write_trace(
        self, rec: AgentRecord, ctx: AgentContext, result: WorkerResult, extra: dict[str, Any]
    ) -> tuple[str, str]:
        trace = {
            "kind": "team_agent",
            "team": self.task.model_dump(),
            "agent": {k: v for k, v in rec.row().items() if k != "result"},
            "profile": self.profile.describe(),
            "stop_reason": ctx.control.stop_reason,
            "slot_history": ctx.slot_history,
            "ledger": {
                "model": ctx.ledger.model_calls,
                "http": ctx.ledger.http_calls,
                "search": ctx.ledger.search_calls,
                "tool_sets": ctx.ledger.tool_sets,
            },
            "calls": ctx.calls,
            "extra": extra,
            "result": result.model_dump(mode="json", exclude={"trace_ref", "trace_sha256"}),
        }
        team_dir = f"{_safe(self.task.team_id)}-a{self.task.attempt}"
        path = self.deps.trace_dir / _safe(self.task.run_id) / team_dir / f"{_safe(rec.agent_id)}-a{rec.attempt}.json.gz"
        return write_trace(path, trace)

    def _result(self, elapsed_ms: float) -> TeamResult:
        bus = self.bus
        with bus.lock:
            agents = [a.view() for a in sorted(bus.agents.values(), key=lambda a: a.ordinal)]
        results = [a.result for a in agents if a.result is not None]
        if bus.cancel_event.is_set():
            status, stop = "cancelled", "cancelled"
        elif bus.deadline is not None and time.monotonic() >= bus.deadline:
            status, stop = "deadline_exceeded", "deadline_exceeded"
        elif results and all(r.status == "error" for r in results):
            status, stop = "error", bus.halt or "all_failed"
        else:
            status, stop = "ok", bus.halt or "all_done"
        bus.event("team_done", None, status=status, stop_reason=stop, agents=len(agents))
        return TeamResult(
            run_id=self.task.run_id,
            team_id=self.task.team_id,
            attempt=self.task.attempt,
            status=status,  # type: ignore[arg-type]
            stop_reason=stop,
            agent_profile=self.profile.name,
            agent_profile_hash=self.profile.hash,
            agents=agents,
            messages=self.deps.store.messages(bus.team),
            deliveries=self.deps.store.deliveries(bus.team),
            events=self.deps.store.events(bus.team),
            usage=Usage.total(r.usage for r in results),
            restarts=self.job.restarts,
            elapsed_ms=elapsed_ms,
            admission_violations=audit(agents, self.task.spawn),
        )
