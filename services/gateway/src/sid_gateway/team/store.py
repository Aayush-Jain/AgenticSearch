"""Durable team state: jobs, agents, messages, deliveries, events and the sid document-id order.

Every write commits before the in-memory state it mirrors is used, so a gateway restart resumes a
team from exactly what was committed. Rows are keyed by the team request id. Inserts of messages,
deliveries and events are idempotent (``INSERT OR IGNORE`` on deterministic keys).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from sid_contracts import TeamDelivery, TeamEvent, TeamJob, TeamMessage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS team_jobs (
    request_id TEXT PRIMARY KEY, status TEXT NOT NULL, job_json TEXT NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agents (
    team TEXT NOT NULL, agent_id TEXT NOT NULL, ordinal INTEGER NOT NULL, row_json TEXT NOT NULL,
    PRIMARY KEY (team, agent_id)
);
CREATE TABLE IF NOT EXISTS messages (
    team TEXT NOT NULL, msg_id TEXT NOT NULL, seq INTEGER NOT NULL, row_json TEXT NOT NULL,
    PRIMARY KEY (team, msg_id), UNIQUE (team, seq)
);
CREATE TABLE IF NOT EXISTS deliveries (
    team TEXT NOT NULL, msg_id TEXT NOT NULL, recipient TEXT NOT NULL, recipient_attempt INTEGER NOT NULL,
    row_json TEXT NOT NULL, PRIMARY KEY (team, msg_id, recipient, recipient_attempt)
);
CREATE TABLE IF NOT EXISTS events (
    team TEXT NOT NULL, seq INTEGER NOT NULL, row_json TEXT NOT NULL, PRIMARY KEY (team, seq)
);
CREATE TABLE IF NOT EXISTS docmap (
    team TEXT NOT NULL, ordinal INTEGER NOT NULL, data_id TEXT NOT NULL,
    PRIMARY KEY (team, ordinal), UNIQUE (team, data_id)
);
"""


class TeamStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _exec(self, sql: str, args: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, args)

    def _rows(self, sql: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # -- jobs

    def put_job(self, job: TeamJob) -> None:
        self._exec(
            "INSERT INTO team_jobs(request_id, status, job_json, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(request_id) DO UPDATE SET status=excluded.status, job_json=excluded.job_json, "
            "updated_at=excluded.updated_at",
            (job.request_id, job.status, job.model_dump_json(), time.time()),
        )

    def get_job(self, request_id: str) -> TeamJob | None:
        rows = self._rows("SELECT job_json FROM team_jobs WHERE request_id = ?", (request_id,))
        return TeamJob.model_validate_json(rows[0][0]) if rows else None

    def unfinished_jobs(self) -> list[TeamJob]:
        rows = self._rows("SELECT job_json FROM team_jobs WHERE status != 'done' ORDER BY updated_at")
        return [TeamJob.model_validate_json(r[0]) for r in rows]

    # -- agents

    def put_agent(self, team: str, row: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO agents(team, agent_id, ordinal, row_json) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(team, agent_id) DO UPDATE SET row_json=excluded.row_json",
            (team, row["agent_id"], row["ordinal"], json.dumps(row, ensure_ascii=False, default=str)),
        )

    def agents(self, team: str) -> list[dict[str, Any]]:
        rows = self._rows("SELECT row_json FROM agents WHERE team = ? ORDER BY ordinal", (team,))
        return [json.loads(r[0]) for r in rows]

    # -- messages and deliveries

    def add_message(self, team: str, msg: TeamMessage) -> bool:
        cur = self._exec(
            "INSERT OR IGNORE INTO messages(team, msg_id, seq, row_json) VALUES (?, ?, ?, ?)",
            (team, msg.msg_id, msg.seq, msg.model_dump_json()),
        )
        return cur.rowcount == 1

    def messages(self, team: str) -> list[TeamMessage]:
        rows = self._rows("SELECT row_json FROM messages WHERE team = ? ORDER BY seq", (team,))
        return [TeamMessage.model_validate_json(r[0]) for r in rows]

    def add_deliveries(self, team: str, deliveries: list[TeamDelivery]) -> int:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                n = 0
                for d in deliveries:
                    cur = self._db.execute(
                        "INSERT OR IGNORE INTO deliveries(team, msg_id, recipient, recipient_attempt, row_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (team, d.msg_id, d.recipient, d.recipient_attempt, d.model_dump_json()),
                    )
                    n += cur.rowcount
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return n

    def deliveries(self, team: str) -> list[TeamDelivery]:
        rows = self._rows("SELECT row_json FROM deliveries WHERE team = ? ORDER BY rowid", (team,))
        return [TeamDelivery.model_validate_json(r[0]) for r in rows]

    # -- events

    def add_event(self, team: str, event: TeamEvent) -> None:
        self._exec(
            "INSERT OR IGNORE INTO events(team, seq, row_json) VALUES (?, ?, ?)",
            (team, event.seq, event.model_dump_json()),
        )

    def events(self, team: str, after: int = -1, limit: int | None = None) -> list[TeamEvent]:
        sql = "SELECT row_json FROM events WHERE team = ? AND seq > ? ORDER BY seq"
        args: tuple[Any, ...] = (team, after)
        if limit is not None:
            sql += " LIMIT ?"
            args += (limit,)
        return [TeamEvent.model_validate_json(r[0]) for r in self._rows(sql, args)]

    # -- sid document ids

    def docmap_add(self, team: str, ordinal: int, data_id: str) -> None:
        self._exec("INSERT OR IGNORE INTO docmap(team, ordinal, data_id) VALUES (?, ?, ?)", (team, ordinal, data_id))

    def docmap(self, team: str) -> list[str]:
        return [r[0] for r in self._rows("SELECT data_id FROM docmap WHERE team = ? ORDER BY ordinal", (team,))]
