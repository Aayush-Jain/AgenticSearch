from __future__ import annotations

import zlib
from typing import Any

from sid_contracts import AssessDecision, Assignment, Plan, RankedChunk, WorkerResult, WorkerTask, canonical_id
from sid_orchestrator.coordinator import CoordinatorCall

CORPUS = "toy-v1"


def chunk(doc: str, rank: int) -> RankedChunk:
    return RankedChunk(
        rank=rank,
        chunk_id=doc,
        canonical_id=canonical_id(CORPUS, doc),
        doc_id=doc,
        retrieval_query=f"query for {doc}",
        reason=f"reason for {doc}",
        text=f"text {doc}",
    )


def docs_for(task: WorkerTask, n: int = 5) -> list[str]:
    seed = zlib.crc32(f"{task.query}|{task.task_id}".encode())
    return [f"d{(seed + 7 * i) % 50}" for i in range(n)]


def result_for(task: WorkerTask, docs: list[str] | None = None, **kw: Any) -> WorkerResult:
    docs = docs if docs is not None else docs_for(task)
    base: dict[str, Any] = dict(
        run_id=task.run_id,
        task_id=task.task_id,
        attempt=task.attempt,
        corpus_id=task.corpus_id,
        profile=task.profile,
        status="ok",
        finalized=True,
        termination_reason="finalized",
        ranked=[chunk(d, i) for i, d in enumerate(docs, 1)],
        unresolved_concepts=["missing clue"],
    )
    return WorkerResult(**(base | kw))


class FakeCoordinator:
    identity = {"model": "fake"}

    def __init__(self, plan: Plan | None = None, decision: AssessDecision | None = None) -> None:
        self._plan = plan
        self._decision = decision
        self.plan_caps: list[int] = []
        self.assess_inputs: list[dict[str, Any]] = []

    async def plan(self, question: str, cap: int) -> tuple[Plan | None, CoordinatorCall]:
        self.plan_caps.append(cap)
        ok = self._plan is not None
        return self._plan, CoordinatorCall("plan", ok, error=None if ok else "schema: invalid")

    async def assess(
        self, question: str, foci: list[str], unresolved: list[str], evidence: list[tuple[str, str]], remaining: int
    ) -> tuple[AssessDecision | None, CoordinatorCall]:
        self.assess_inputs.append({"foci": foci, "unresolved": unresolved, "evidence": evidence, "remaining": remaining})
        return self._decision, CoordinatorCall("assess", self._decision is not None)


def make_plan(*foci: str) -> Plan:
    return Plan(num_agents=len(foci), rationale="r", assignments=[Assignment(focus=f, rationale="") for f in foci])
