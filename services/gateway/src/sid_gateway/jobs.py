"""Slot-leased job execution.

A dispatcher drains a FIFO queue and leases a llama-server slot from the shared ``SlotPool`` for
each session, so a slot runs exactly one T-Search session (or one team agent) at a time, for that
session's whole lifetime. Sessions beyond the slot count wait; they are never pushed into a busy slot.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from sid_contracts import RetrievalJob, WorkerResult, WorkerTask

from .instrumentation import SessionControl
from .slots import SlotPool
from .store import JobStore

log = logging.getLogger(__name__)


class QueueFull(Exception):
    pass


class IdempotencyConflict(Exception):
    """A request_id was reused with a different task payload."""


class SessionRunnerProtocol(Protocol):
    def run(self, task: WorkerTask, slot_id: int | None, control: SessionControl, queue_ms: float) -> WorkerResult: ...


@dataclass
class _Entry:
    job: RetrievalJob
    control: SessionControl = field(default_factory=SessionControl)
    done: asyncio.Event = field(default_factory=asyncio.Event)


class JobManager:
    def __init__(
        self,
        runner: SessionRunnerProtocol,
        store: JobStore,
        slots: int | SlotPool,
        max_queue: int,
    ) -> None:
        self._runner = runner
        self._store = store
        self.pool = slots if isinstance(slots, SlotPool) else SlotPool(slots)
        self._max_queue = max_queue
        self._entries: dict[str, _Entry] = {}
        self._queued: OrderedDict[str, None] = OrderedDict()
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=self.pool.size, thread_name_prefix="tsearch-slot")
        self._dispatcher: asyncio.Task[None] | None = None
        self._running: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        self._dispatcher = asyncio.create_task(self._dispatch(), name="job-dispatcher")

    async def stop(self) -> None:
        for entry in self._entries.values():
            entry.control.cancel_event.set()
        if self._dispatcher is not None:
            self._dispatcher.cancel()
        for t in list(self._running):
            t.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def counts(self) -> dict[str, int]:
        return {"jobs_queued": len(self._queued), "jobs_running": len(self._running)}

    # -- API

    def submit(self, task: WorkerTask) -> RetrievalJob:
        rid = task.request_id
        existing = self._entries[rid].job if rid in self._entries else self._store.get(rid)
        if existing is not None:
            if existing.task != task:
                raise IdempotencyConflict(rid)
            return self._view(self._entries[rid]) if rid in self._entries else existing
        if len(self._queued) >= self._max_queue:
            raise QueueFull(rid)
        entry = _Entry(RetrievalJob(request_id=rid, status="queued", task=task, submitted_at=time.time()))
        self._entries[rid] = entry
        self._queued[rid] = None
        self._store.put(entry.job)
        self._queue.put_nowait(rid)
        log.info("queued %s (queue=%d)", rid, len(self._queued))
        return self._view(entry)

    async def get(self, rid: str, wait_s: float = 0.0) -> RetrievalJob | None:
        entry = self._entries.get(rid)
        if entry is None:
            return self._store.get(rid)
        if wait_s > 0 and entry.job.status != "done":
            try:
                await asyncio.wait_for(entry.done.wait(), wait_s)
            except TimeoutError:
                pass
        return self._view(entry)

    def cancel(self, rid: str) -> RetrievalJob | None:
        entry = self._entries.get(rid)
        if entry is None:
            return self._store.get(rid)
        if entry.job.status == "queued":
            self._queued.pop(rid, None)
            task = entry.job.task
            self._finish(
                entry,
                WorkerResult(
                    run_id=task.run_id,
                    task_id=task.task_id,
                    attempt=task.attempt,
                    corpus_id=task.corpus_id,
                    profile=task.profile,
                    status="cancelled",
                    error="cancelled_before_start",
                ),
            )
        elif entry.job.status == "running":
            entry.control.cancel_event.set()  # honoured before the next model call, never mid-generation
        return self._view(entry)

    def slots(self) -> dict[str, object]:
        snap = self.pool.snapshot()
        return {"slots": snap["slots"], "queued": list(self._queued), "waiting_for_slot": snap["waiting"]}

    # -- internals

    def _view(self, entry: _Entry) -> RetrievalJob:
        job = entry.job.model_copy()
        if job.status == "queued":
            job.queue_position = list(self._queued).index(job.request_id) if job.request_id in self._queued else None
        return job

    def _finish(self, entry: _Entry, result: WorkerResult) -> None:
        entry.job.result = result
        entry.job.status = "done"
        entry.job.finished_at = time.time()
        self._store.put(entry.job)
        entry.done.set()
        self._entries.pop(entry.job.request_id, None)

    async def _dispatch(self) -> None:
        while True:
            rid = await self._queue.get()
            entry = self._entries.get(rid)
            if entry is None or entry.job.status != "queued":
                continue
            slot_id = await self.pool.acquire_async(rid, should_stop=lambda e=entry: e.job.status != "queued")
            if slot_id is None:
                continue
            task = asyncio.create_task(self._run(entry, slot_id), name=f"job-{rid}")
            self._running.add(task)
            task.add_done_callback(self._running.discard)

    async def _run(self, entry: _Entry, slot_id: int) -> None:
        loop = asyncio.get_running_loop()
        rid = entry.job.request_id
        self._queued.pop(rid, None)
        job = entry.job
        job.status, job.slot_id, job.started_at = "running", slot_id, time.time()
        self._store.put(job)
        if job.task.deadline_s:
            entry.control.deadline = time.monotonic() + job.task.deadline_s
        queue_ms = (job.started_at - job.submitted_at) * 1000
        log.info("slot %d start %s (waited %.0f ms)", slot_id, rid, queue_ms)
        try:
            result = await loop.run_in_executor(
                self._executor, self._runner.run, job.task, slot_id, entry.control, queue_ms
            )
        except Exception as exc:
            log.exception("session %s crashed", rid)
            t = job.task
            result = WorkerResult(
                run_id=t.run_id,
                task_id=t.task_id,
                attempt=t.attempt,
                corpus_id=t.corpus_id,
                profile=t.profile,
                status="error",
                error=repr(exc),
                slot_id=slot_id,
                queue_ms=queue_ms,
            )
        finally:
            self.pool.release(slot_id)
        log.info("slot %d done %s status=%s term=%s", slot_id, rid, result.status, result.termination_reason)
        self._finish(entry, result)
