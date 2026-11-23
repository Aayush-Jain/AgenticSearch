"""Slot leasing, FIFO admission, idempotency and cancellation."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from conftest import CORPUS
from fastapi.testclient import TestClient

from sid_contracts import WorkerResult, WorkerTask
from sid_gateway.app import create_app
from sid_gateway.jobs import IdempotencyConflict, JobManager, QueueFull
from sid_gateway.store import JobStore


class BlockingRunner:
    """Holds each session until released; records slot occupancy."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.active: dict[int, str] = {}
        self.max_active = 0
        self.slot_conflicts = 0
        self.started: list[str] = []

    def run(self, task, slot_id, control, queue_ms):  # type: ignore[no-untyped-def]
        with self.lock:
            if slot_id in self.active:
                self.slot_conflicts += 1
            self.active[slot_id] = task.task_id
            self.started.append(task.task_id)
            self.max_active = max(self.max_active, len(self.active))
        self.release.wait(10)
        with self.lock:
            del self.active[slot_id]
        return WorkerResult(
            run_id=task.run_id,
            task_id=task.task_id,
            attempt=task.attempt,
            corpus_id=task.corpus_id,
            profile=task.profile,
            status="ok",
            slot_id=slot_id,
            queue_ms=queue_ms,
        )


def _task(i: int, attempt: int = 1) -> WorkerTask:
    return WorkerTask(run_id="r", task_id=f"t{i}", attempt=attempt, query="q", corpus_id="toy-v1")


async def _until(pred, timeout: float = 5.0) -> None:  # type: ignore[no-untyped-def]
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < timeout
        await asyncio.sleep(0.01)


async def test_sessions_never_share_a_slot_and_queue_is_fifo(tmp_path):
    runner = BlockingRunner()
    mgr = JobManager(runner, JobStore(tmp_path / "jobs.sqlite"), slots=2, max_queue=8)
    await mgr.start()
    jobs = [mgr.submit(_task(i)) for i in range(5)]
    await _until(lambda: len(runner.active) == 2)
    assert runner.started == ["t0", "t1"]
    third = await mgr.get(jobs[2].request_id)
    assert third.status == "queued" and third.queue_position == 0
    runner.release.set()
    for job in jobs:
        done = await mgr.get(job.request_id, wait_s=5)
        assert done.status == "done" and done.result.status == "ok"
    assert runner.max_active == 2 and runner.slot_conflicts == 0
    assert runner.started == ["t0", "t1", "t2", "t3", "t4"]
    await mgr.stop()


async def test_idempotent_submit_cancel_and_queue_limit(tmp_path):
    runner = BlockingRunner()
    mgr = JobManager(runner, JobStore(tmp_path / "jobs.sqlite"), slots=1, max_queue=2)
    await mgr.start()
    first = mgr.submit(_task(0))
    await _until(lambda: len(runner.active) == 1)
    queued = mgr.submit(_task(1))
    assert mgr.submit(_task(1)).request_id == queued.request_id  # same request id, same job
    mgr.submit(_task(2))
    with pytest.raises(QueueFull):
        mgr.submit(_task(3))
    cancelled = mgr.cancel(queued.request_id)
    assert cancelled.status == "done" and cancelled.result.status == "cancelled"
    runner.release.set()
    assert (await mgr.get(first.request_id, wait_s=5)).result.status == "ok"
    assert "t1" not in runner.started
    resubmitted = mgr.submit(_task(0))
    assert resubmitted.status == "done"  # served from the durable store, no second session
    with pytest.raises(IdempotencyConflict):
        mgr.submit(_task(0).model_copy(update={"query": "a different question"}))
    await mgr.stop()
    reopened = JobManager(runner, JobStore(tmp_path / "jobs.sqlite"), slots=1, max_queue=2)
    with pytest.raises(IdempotencyConflict):
        reopened.submit(_task(0).model_copy(update={"focus": "another focus"}))


async def test_restart_closes_interrupted_jobs(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite")
    runner = BlockingRunner()
    mgr = JobManager(runner, store, slots=1, max_queue=2)
    await mgr.start()
    job = mgr.submit(_task(0))
    await _until(lambda: len(runner.active) == 1)
    await mgr.stop()
    runner.release.set()
    reopened = JobStore(tmp_path / "jobs.sqlite")
    assert reopened.fail_interrupted() == 1
    closed = reopened.get(job.request_id)
    assert closed.status == "done" and closed.result.error == "gateway_restart"


def test_http_api_contract(settings):
    runner = BlockingRunner()
    runner.release.set()
    app = create_app(settings, runner=runner, corpora={CORPUS.corpus_id: CORPUS})
    with TestClient(app) as client:
        body = _task(0).model_dump()
        r = client.post("/v1/retrievals", json=body)
        assert r.status_code == 202
        rid = r.json()["request_id"]
        done = client.get(f"/v1/retrievals/{rid}", params={"wait_s": 5}).json()
        assert done["status"] == "done" and done["result"]["status"] == "ok"
        assert client.post("/v1/retrievals", json=body).status_code == 200
        assert client.post("/v1/retrievals", json={**body, "query": "other"}).status_code == 409
        bad = client.post("/v1/retrievals", json={**body, "task_id": "x", "profile": "nope"})
        assert bad.status_code == 422
        unknown = client.post("/v1/retrievals", json={**body, "task_id": "y", "corpus_id": "missing"})
        assert unknown.status_code == 503  # settings point search-svc at a closed port
        info = client.get("/v1/info").json()
        assert info["harness"]["commit"] == "997a0ba1685d24ad840e3e2542b59952ff3fb362"
        assert set(info["profiles"]) >= {"reference", "recall20"}
