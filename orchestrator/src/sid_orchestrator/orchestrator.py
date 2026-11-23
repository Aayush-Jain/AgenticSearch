from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from sid_contracts import RunOutput, WorkerResult

from .config import RunConfig
from .graph import Deps, build_graph


@asynccontextmanager
async def sqlite_checkpointer(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


class Orchestrator:
    """Runs one question through the graph. With a checkpointer, ``thread_id = run_id``: rerunning a
    finished run returns its stored output, and an interrupted run resumes, re-running only the
    workers whose results were not yet checkpointed."""

    def __init__(self, deps: Deps, checkpointer: Any = None) -> None:
        self.deps = deps
        self.graph = build_graph(checkpointer)
        self._checkpointed = checkpointer is not None

    async def finished_output(self, run_id: str) -> RunOutput | None:
        """The stored output of a run that already finished, if any."""
        if not self._checkpointed:
            return None
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": run_id}})
        if "output" in snapshot.values and not snapshot.next:
            return RunOutput.model_validate(snapshot.values["output"])
        return None

    async def run(
        self,
        run_id: str,
        question: str,
        config: RunConfig,
        query_id: str | None = None,
        seed_results: list[WorkerResult] | None = None,
        seed_plan: dict[str, Any] | None = None,
    ) -> RunOutput:
        """``seed_results`` are finished workers reused for planned tasks with the same task_id
        (e.g. C reusing B's rollout as w0); only the remaining tasks are dispatched. ``seed_plan``
        (``plan``, ``plan_source``, ``tasks``, ``from``) replaces the planner call, so a follow-up
        variant can start from another variant's finished first wave."""
        thread = {"configurable": {"thread_id": run_id}}
        inputs: dict[str, Any] | None = {
            "run_id": run_id,
            "query_id": query_id,
            "question": question,
            "config": config.model_dump(mode="json"),
        }
        if seed_results:
            inputs["results"] = {r.task_id: r.model_dump(mode="json") for r in seed_results}
        if seed_plan:
            inputs["plan_seed"] = seed_plan
        if self._checkpointed:
            snapshot = await self.graph.aget_state(thread)
            if snapshot.values:
                stored = snapshot.values
                if stored.get("config") != inputs["config"] or stored.get("question") != question:
                    raise ValueError(f"run {run_id!r} already exists with a different question or config")
                if "output" in stored and not snapshot.next:
                    return RunOutput.model_validate(stored["output"])
                inputs = None
        durability = "sync" if self._checkpointed else None
        final = await self.graph.ainvoke(inputs, thread, context=self.deps, durability=durability)
        return RunOutput.model_validate(final["output"])
