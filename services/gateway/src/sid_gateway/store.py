"""Durable job records for idempotency. Only accessed from the event-loop thread."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from sid_contracts import RetrievalJob, WorkerResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    request_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    job_json TEXT NOT NULL,
    updated_at REAL NOT NULL
)
"""


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(_SCHEMA)

    def get(self, request_id: str) -> RetrievalJob | None:
        row = self._db.execute("SELECT job_json FROM jobs WHERE request_id = ?", (request_id,)).fetchone()
        return RetrievalJob.model_validate_json(row[0]) if row else None

    def put(self, job: RetrievalJob) -> None:
        self._db.execute(
            "INSERT INTO jobs(request_id, status, job_json, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(request_id) DO UPDATE SET status=excluded.status, job_json=excluded.job_json, "
            "updated_at=excluded.updated_at",
            (job.request_id, job.status, job.model_dump_json(), time.time()),
        )

    def fail_interrupted(self) -> int:
        """Jobs left queued or running by a previous gateway process cannot resume; close them."""
        rows = self._db.execute("SELECT job_json FROM jobs WHERE status != 'done'").fetchall()
        now = time.time()
        for (raw,) in rows:
            job = RetrievalJob.model_validate_json(raw)
            job.status = "done"
            job.finished_at = now
            job.result = WorkerResult(
                run_id=job.task.run_id,
                task_id=job.task.task_id,
                attempt=job.task.attempt,
                corpus_id=job.task.corpus_id,
                profile=job.task.profile,
                status="error",
                error="gateway_restart",
            )
            self.put(job)
        return len(rows)
