"""The orchestrator's only view of the agents: ``WorkerRunner.run(task) -> WorkerResult`` for single
T-Search sessions and ``TeamRunner.run(task) -> TeamResult`` for gateway-hosted teams."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel

from sid_contracts import RetrievalJob, TeamJob, TeamResult, TeamTask, WorkerResult, WorkerTask

log = logging.getLogger("sid_orchestrator.runner")

# Errors the gateway reports for infrastructure failures, not model behaviour. A task that
# ends with one of these is retried as a new attempt.
RETRYABLE_ERRORS = frozenset({"gateway_restart"})

JobT = TypeVar("JobT", bound=BaseModel)


class GatewayUnavailable(RuntimeError):
    pass


class WorkerRunner(Protocol):
    async def run(self, task: WorkerTask) -> WorkerResult: ...


class TeamRunner(Protocol):
    async def run(self, task: TeamTask) -> TeamResult: ...


class _GatewayClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8200",
        poll_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
        max_unavailable_s: float = 120.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._poll_s = poll_s
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(poll_s + 30.0, connect=10.0))
        self._max_unavailable_s = max_unavailable_s

    async def aclose(self) -> None:
        await self._client.aclose()

    async def info(self) -> dict[str, Any]:
        r = await self._client.get(f"{self._base}/v1/info")
        r.raise_for_status()
        return r.json()

    async def _with_backoff(self, call: Callable[[], Awaitable[httpx.Response]], model: type[JobT]) -> JobT:
        """429 waits (the queue is full, not broken); 503 and connection errors are bounded."""
        unavailable_s = 0.0
        while True:
            try:
                r = await call()
            except httpx.TransportError as exc:
                r, err = None, repr(exc)
            if r is not None and r.status_code in (200, 202):
                return model.model_validate(r.json())
            if r is not None and r.status_code == 429:
                await asyncio.sleep(float(r.headers.get("Retry-After", "10")))
                continue
            if r is not None and r.status_code not in (502, 503, 504):
                raise RuntimeError(f"gateway {r.status_code}: {r.text[:500]}")
            if r is not None:
                err = f"{r.status_code}: {r.text[:200]}"
            delay = float(r.headers.get("Retry-After", "5")) if r is not None else 5.0
            unavailable_s += delay
            if unavailable_s > self._max_unavailable_s:
                raise GatewayUnavailable(err)
            log.warning("gateway unavailable (%s); retrying in %.0fs", err, delay)
            await asyncio.sleep(delay)


class GatewayWorkerRunner(_GatewayClient):
    """Submits a job to the tsearch-gateway and long-polls it to completion.

    Submission is idempotent on ``task.request_id``: after an orchestrator restart the same
    request re-attaches to the job that is already queued, running or done.
    """

    async def run(self, task: WorkerTask) -> WorkerResult:
        job = await self._submit(task)
        while job.status != "done":
            job = await self._poll(task.request_id)
        assert job.result is not None
        if job.result.error in RETRYABLE_ERRORS:
            raise GatewayUnavailable(job.result.error)
        return job.result

    async def _submit(self, task: WorkerTask) -> RetrievalJob:
        body = task.model_dump(mode="json")
        return await self._with_backoff(lambda: self._client.post(f"{self._base}/v1/retrievals", json=body), RetrievalJob)

    async def _poll(self, request_id: str) -> RetrievalJob:
        url = f"{self._base}/v1/retrievals/{request_id}"
        return await self._with_backoff(lambda: self._client.get(url, params={"wait_s": self._poll_s}), RetrievalJob)


class GatewayTeamRunner(_GatewayClient):
    """Submits a team job (``POST /v1/teams``) and long-polls it to completion.

    The request id is a function of the checkpointed run state (run id, team id, attempt), so a
    restarted orchestrator re-attaches to the team that is already running; a restarted gateway
    resumes the team from its log.
    """

    async def run(self, task: TeamTask) -> TeamResult:
        body = task.model_dump(mode="json")
        job = await self._with_backoff(lambda: self._client.post(f"{self._base}/v1/teams", json=body), TeamJob)
        url = f"{self._base}/v1/teams/{task.request_id}"
        while job.status != "done":
            job = await self._with_backoff(lambda: self._client.get(url, params={"wait_s": self._poll_s}), TeamJob)
        assert job.result is not None
        if job.result.error in RETRYABLE_ERRORS:
            raise GatewayUnavailable(job.result.error)
        return job.result

    async def cancel(self, task: TeamTask) -> TeamJob:
        url = f"{self._base}/v1/teams/{task.request_id}"
        return await self._with_backoff(lambda: self._client.delete(url), TeamJob)


class FakeWorkerRunner:
    """Deterministic in-process runner for graph tests: ``behaviour(task) -> WorkerResult``."""

    def __init__(self, behaviour: Callable[[WorkerTask], Awaitable[WorkerResult] | WorkerResult]) -> None:
        self._behaviour = behaviour
        self.calls: list[WorkerTask] = []

    async def run(self, task: WorkerTask) -> WorkerResult:
        self.calls.append(task)
        out = self._behaviour(task)
        if asyncio.iscoroutine(out):
            out = await out
        assert isinstance(out, WorkerResult)
        return out


class FakeTeamRunner:
    """Deterministic in-process team runner for graph tests: ``behaviour(task) -> TeamResult``."""

    def __init__(self, behaviour: Callable[[TeamTask], Awaitable[TeamResult] | TeamResult]) -> None:
        self._behaviour = behaviour
        self.calls: list[TeamTask] = []

    async def run(self, task: TeamTask) -> TeamResult:
        self.calls.append(task)
        out = self._behaviour(task)
        if asyncio.iscoroutine(out):
            out = await out
        assert isinstance(out, TeamResult)
        return out
