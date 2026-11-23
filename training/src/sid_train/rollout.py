"""Team episodes: the evaluation graph itself (sid_orchestrator), run in-process without checkpoints.

A training rollout and an evaluation row of the same variant are the same code path: the
orchestrator plans (TB-coord) or submits one gateway team job (TB-swarm, TB-nomsg, TB-width),
fuses every non-empty report with RRF, and returns a RunOutput. sid-train then reads each agent's
gateway trace (same machine) for the exact messages and sampled tokens.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from sid_orchestrator import (
    Deps,
    GatewayTeamRunner,
    GatewayWorkerRunner,
    Orchestrator,
    QwenCoordinator,
    RunConfig,
)
from sid_orchestrator.reading import SearchDocs
from sid_orchestrator.variants import resolve

from .reward import Reward, team_reward

log = logging.getLogger("sid_train.rollout")

INFRA_ERRORS = ("gateway_unavailable", "gateway_restart", "llm_error")


@dataclass
class Episode:
    qid: str
    attempt: int
    run_id: str
    variant: str
    output: dict[str, Any]
    traces: dict[str, dict[str, Any]] = field(default_factory=dict)
    coordinator: list[dict[str, Any]] = field(default_factory=list)
    reward: Reward | None = None
    infra_error: str | None = None
    elapsed_s: float = 0.0

    @property
    def root(self) -> str | None:
        tasks = self.output.get("tasks") or []
        return tasks[0]["task_id"] if tasks else None

    def stats(self) -> dict[str, Any]:
        team = self.output.get("team") or {}
        agents = len(self.output.get("results") or [])
        messages = [m for m in team.get("messages") or [] if m.get("kind") == "model"]
        spawned = sum(1 for a in team.get("agents") or [] if a.get("spawned"))
        usage = self.output.get("usage") or {}
        return {
            "agents": agents,
            "forks": spawned,
            "messages": len(messages),
            "followup": any(e.get("kind") == "followup_admitted" for e in self.output.get("events") or []),
            "tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
            "turn_cap_hits": sum(
                1 for t in self.traces.values() if ((t.get("result") or {}).get("termination_reason") or "").startswith("max_turns")
            ),
            "elapsed_s": round(self.elapsed_s, 1),
        }


def read_trace(path: str | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def infra_failure(output: dict[str, Any]) -> str | None:
    if output.get("status") == "failed" and not output.get("results"):
        return "no_results"
    for r in output.get("results") or []:
        if r.get("error") in INFRA_ERRORS or r.get("termination_reason") == "llm_error":
            return r.get("error") or "llm_error"
    team = output.get("team") or {}
    if team.get("error") in INFRA_ERRORS:
        return team["error"]
    return None


class Rollouts:
    """Episodes against the gateway on this machine. One coordinator per episode records its calls
    (TB-coord); the gateway records the agents'."""

    def __init__(
        self,
        gateway: str,
        search: str,
        policy_url: str,
        policy_model: str,
        corpus_id: str,
        coordinator_temperature: float = 1.0,
        coordinator_max_tokens: int = 1024,
        concurrency: int = 32,
    ) -> None:
        self.corpus_id = corpus_id
        self.policy_url = policy_url
        self.policy_model = policy_model
        self.coordinator_temperature = coordinator_temperature
        self.coordinator_max_tokens = coordinator_max_tokens
        self.sem = asyncio.Semaphore(concurrency)
        self.worker_runner = GatewayWorkerRunner(gateway, poll_s=10.0)
        self.team_runner = GatewayTeamRunner(gateway, poll_s=10.0)
        self.docs = SearchDocs(search)
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))

    async def aclose(self) -> None:
        for c in (self.worker_runner, self.team_runner, self.docs):
            await c.aclose()
        await self.http.aclose()

    def config(self, variant: str, max_agents: int) -> RunConfig:
        return RunConfig(variant=variant, corpus_id=self.corpus_id, max_agents=max_agents)

    async def episode(
        self, run_id: str, qid: str, question: str, attempt: int, variant: str, max_agents: int, record: bool = True
    ) -> Episode:
        vdef = resolve(variant)
        coordinator = None
        if vdef.kind == "planned":
            coordinator = QwenCoordinator(
                self.policy_url,
                self.policy_model,
                temperature=self.coordinator_temperature,
                seed=None,
                max_tokens=self.coordinator_max_tokens,
                client=self.http,
                record=record,
                llamacpp_hints=False,
            )
        orch = Orchestrator(Deps(self.worker_runner, coordinator, self.team_runner, self.docs))
        t0 = time.perf_counter()
        async with self.sem:
            try:
                out = await orch.run(run_id, question, self.config(variant, max_agents), query_id=qid)
                output = out.model_dump(mode="json")
            except Exception as exc:  # noqa: BLE001 - an episode lost to infrastructure is dropped, not scored
                log.exception("episode %s failed", run_id)
                return Episode(qid, attempt, run_id, variant, {}, infra_error=repr(exc), elapsed_s=time.perf_counter() - t0)
        ep = Episode(qid, attempt, run_id, variant, output, elapsed_s=time.perf_counter() - t0)
        ep.infra_error = infra_failure(output)
        ep.traces = {r["task_id"]: read_trace(r.get("trace_ref")) for r in output.get("results") or []}
        if coordinator is not None:
            ep.coordinator = coordinator.records
        return ep

    async def group(
        self,
        prefix: str,
        qid: str,
        question: str,
        qrels: dict[str, int],
        attempts: int,
        variant: str,
        max_agents: int,
        k: int,
        malformed_weight: float,
        record: bool = True,
    ) -> list[Episode]:
        """``attempts`` independent team episodes at one question (a GRPO group), scored."""
        eps = await asyncio.gather(
            *(self.episode(f"{prefix}/{qid}/a{a}", qid, question, a, variant, max_agents, record) for a in range(attempts))
        )
        for ep in eps:
            if ep.infra_error is None:
                ep.reward = team_reward(ep.output, ep.traces, qrels, k, malformed_weight)
        return list(eps)


def episode_row(ep: Episode) -> dict[str, Any]:
    """What the run logs keep per episode: ids and numbers only (no question, document or model text)."""
    row: dict[str, Any] = {"qid": ep.qid, "attempt": ep.attempt, "run_id": ep.run_id, "variant": ep.variant}
    if ep.infra_error:
        return row | {"infra_error": ep.infra_error[:300]}
    assert ep.reward is not None
    return row | {"reward": round(ep.reward.reward, 6), **ep.reward.metrics(), **ep.stats()}
