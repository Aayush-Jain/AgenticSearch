"""Runs one team and SIGKILLs itself right after a chosen store write commits.

Usage: python team_crash_child.py <dir> <boundary>. The boundary names the write after which the
process dies: spawn (child row inserted), model_response (root.1's first model call recorded),
docmap (first sid id minted), message (first message), delivery (first delivery), agent_done
(first agent finished), round (a T-Search agent's save auto-shared at its round transition). The
test then resumes the team from the same store in another process.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

from team_scenario import scenario

from sid_gateway.team import TeamManager, TeamStore
from team_fakes import make_deps


def _die_after(store: TeamStore, boundary: str) -> None:
    def wrap(name: str, when) -> None:  # type: ignore[no-untyped-def]
        original = getattr(store, name)

        def patched(*args, **kwargs):  # type: ignore[no-untyped-def]
            out = original(*args, **kwargs)
            if when(*args, out=out):
                os.kill(os.getpid(), signal.SIGKILL)
            return out

        setattr(store, name, patched)

    if boundary == "spawn":
        wrap("put_agent", lambda team, row, out: row["agent_id"] == "root.1")
    elif boundary == "model_response":
        wrap("put_agent", lambda team, row, out: row["agent_id"] == "root.1" and row["turns"] == 1)
    elif boundary == "docmap":
        wrap("docmap_add", lambda team, ordinal, data_id, out: True)
    elif boundary == "message":
        wrap("add_message", lambda team, msg, out: out)
    elif boundary == "delivery":
        wrap("add_deliveries", lambda team, rows, out: bool(rows))
    elif boundary == "agent_done":
        wrap("put_agent", lambda team, row, out: row["state"] == "done")
    elif boundary == "round":
        wrap("add_message", lambda team, msg, out: out and msg.body.startswith("saved after round"))
    else:
        raise SystemExit(f"unknown boundary {boundary}")


async def main(base: Path, boundary: str) -> None:
    store = TeamStore(base / "teams.sqlite")
    _die_after(store, boundary)
    task, models = scenario(boundary, store)
    deps = make_deps(base, store=store, **models)
    manager = TeamManager(deps, max_teams=2)
    await manager.start()
    manager.submit(task)
    job = await manager.get(task.request_id, wait_s=30)
    print("finished without crashing:", job.status if job else None, flush=True)
    sys.exit(3)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
