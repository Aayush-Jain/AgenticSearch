"""Team jobs: idempotent submit, long-poll, cancel, event log, and resume after a gateway restart.

Each team runs in its own thread (its agents in further threads); its agents queue for slots in
the shared ``SlotPool`` together with single-session jobs. On start, teams the previous gateway
process left unfinished are resumed from the store.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from sid_contracts import TeamEvent, TeamJob, TeamResult, TeamTask

from ..jobs import IdempotencyConflict, QueueFull
from .runtime import TeamDeps, TeamRuntime

log = logging.getLogger(__name__)


@dataclass
class _TeamEntry:
    job: TeamJob
    done: asyncio.Event = field(default_factory=asyncio.Event)
    runtime: TeamRuntime | None = None
    cancel_requested: bool = False


class TeamManager:
    def __init__(self, deps: TeamDeps, max_teams: int) -> None:
        self.deps = deps
        self.store = deps.store
        self.max_teams = max_teams
        self._entries: dict[str, _TeamEntry] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_teams, thread_name_prefix="team")
        self._loop: asyncio.AbstractEventLoop | None = None
        self.deferred: dict[str, str] = {}

    async def start(self, defer: Callable[[TeamJob], str | None] = lambda job: None) -> list[str]:
        """Resumes unfinished teams. A team ``defer`` gives a reason for stays in the store, untouched."""
        self._loop = asyncio.get_running_loop()
        resumed = []
        for job in self.store.unfinished_jobs():
            reason = defer(job)
            if reason:
                self.deferred[job.request_id] = reason
                continue
            job.restarts += 1
            self.store.put_job(job)
            self._launch(job)
            resumed.append(job.request_id)
        if resumed:
            log.warning("resuming %d team(s) left unfinished by a previous gateway process", len(resumed))
        if self.deferred:
            log.warning("not resuming %d team(s): %s", len(self.deferred), "; ".join(sorted(set(self.deferred.values()))))
        return resumed

    def counts(self) -> dict[str, int]:
        return {"teams_in_flight": len(self._entries), "teams_deferred": len(self.deferred)}

    async def stop(self) -> None:
        for entry in list(self._entries.values()):
            if entry.runtime is not None:
                entry.runtime.shutdown()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # -- API

    def submit(self, task: TeamTask) -> TeamJob:
        rid = task.request_id
        entry = self._entries.get(rid)
        existing = entry.job if entry is not None else self.store.get_job(rid)
        if existing is not None:
            if existing.task != task:
                raise IdempotencyConflict(rid)
            return existing.model_copy()
        if len(self._entries) >= self.max_teams:
            raise QueueFull(rid)
        job = TeamJob(request_id=rid, status="queued", task=task, submitted_at=time.time())
        self.store.put_job(job)
        self._launch(job)
        return job.model_copy()

    async def get(self, rid: str, wait_s: float = 0.0) -> TeamJob | None:
        entry = self._entries.get(rid)
        if entry is None:
            return self.store.get_job(rid)
        if wait_s > 0 and entry.job.status != "done":
            try:
                await asyncio.wait_for(entry.done.wait(), wait_s)
            except TimeoutError:
                pass
        return entry.job.model_copy()

    def cancel(self, rid: str) -> TeamJob | None:
        entry = self._entries.get(rid)
        if entry is None:
            return self.store.get_job(rid)
        entry.cancel_requested = True
        if entry.runtime is not None:
            entry.runtime.cancel()
        return entry.job.model_copy()

    def log(self, rid: str, after: int = -1, limit: int = 1000) -> list[TeamEvent]:
        return self.store.events(rid, after, limit)

    def active(self) -> list[str]:
        return list(self._entries)

    # -- internals

    def _launch(self, job: TeamJob) -> None:
        assert self._loop is not None, "TeamManager.start() not awaited"
        entry = _TeamEntry(job)
        self._entries[job.request_id] = entry
        fut: Future[TeamResult | None] = self._executor.submit(self._run, entry)
        fut.add_done_callback(lambda f: self._schedule_done(entry, f))

    def _schedule_done(self, entry: _TeamEntry, fut: Future[TeamResult | None]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():  # gateway gone: the store keeps the team for resumption
            return
        try:
            loop.call_soon_threadsafe(self._done, entry, fut)
        except RuntimeError:
            pass

    def _run(self, entry: _TeamEntry) -> TeamResult | None:
        job = entry.job
        job.status = "running"
        job.started_at = job.started_at or time.time()
        self.store.put_job(job)
        runtime = TeamRuntime(job, self.deps)
        entry.runtime = runtime
        if entry.cancel_requested:
            runtime.cancel()
        log.info("team %s start (restarts=%d)", job.request_id, job.restarts)
        return runtime.run()

    def _done(self, entry: _TeamEntry, fut: Future[TeamResult | None]) -> None:
        job = entry.job
        try:
            result = fut.result()
        except Exception as exc:  # noqa: BLE001
            log.exception("team %s crashed", job.request_id)
            task = job.task
            result = TeamResult(
                run_id=task.run_id,
                team_id=task.team_id,
                attempt=task.attempt,
                status="error",
                agent_profile=task.agent_profile,
                restarts=job.restarts,
                error=repr(exc),
            )
        if result is None:  # gateway shutting down: the store keeps the team for resumption
            return
        job.result = result
        job.status = "done"
        job.finished_at = time.time()
        self.store.put_job(job)
        entry.done.set()
        self._entries.pop(job.request_id, None)
        log.info("team %s done status=%s stop=%s", job.request_id, result.status, result.stop_reason)
