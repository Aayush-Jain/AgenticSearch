"""Child process for the kill-and-resume test: w0 and w1 finish, w2 hangs until SIGKILL."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from conftest import CORPUS, result_for

from sid_contracts import WorkerTask
from sid_orchestrator import Deps, FakeWorkerRunner, Orchestrator, RunConfig, sqlite_checkpointer


async def behaviour(task: WorkerTask):
    if task.task_id == "w2":
        await asyncio.sleep(3600)
    return result_for(task)


async def main(db: Path, question: str) -> None:
    async with sqlite_checkpointer(db) as saver:
        await Orchestrator(Deps(FakeWorkerRunner(behaviour)), saver).run(
            "run-resume", question, RunConfig(variant="C", corpus_id=CORPUS)
        )


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
