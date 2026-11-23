from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from conftest import CORPUS, result_for

from sid_orchestrator import Deps, FakeWorkerRunner, Orchestrator, RunConfig, sqlite_checkpointer

Q = "kill and resume question"
HERE = Path(__file__).parent


def _checkpointed_results(db: Path) -> int:
    if not db.exists():
        return 0
    try:
        with sqlite3.connect(db) as conn:
            return conn.execute("select count(*) from writes where channel = 'results'").fetchone()[0]
    except sqlite3.OperationalError:
        return 0


async def test_kill_and_resume_keeps_completed_workers(tmp_path: Path) -> None:
    db = tmp_path / "ckpt.sqlite"
    env = os.environ | {"PYTHONPATH": str(HERE)}
    child = subprocess.Popen([sys.executable, str(HERE / "resume_child.py"), str(db), Q], env=env)
    try:
        deadline = time.monotonic() + 60
        while _checkpointed_results(db) < 2:
            assert child.poll() is None, "child exited early"
            assert time.monotonic() < deadline, "workers never checkpointed"
            await asyncio.sleep(0.1)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()

    async with sqlite_checkpointer(db) as saver:
        runner = FakeWorkerRunner(result_for)
        out = await Orchestrator(Deps(runner), saver).run("run-resume", Q, RunConfig(variant="C", corpus_id=CORPUS))
    assert [t.task_id for t in runner.calls] == ["w2"]
    assert {r.task_id for r in out.results} == {"w0", "w1", "w2"} and out.status == "ok"
