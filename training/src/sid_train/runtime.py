"""What every GPU stage needs: ART's policy (vLLM + trainer), the policy proxy in front of it, the
gateway and search-svc readiness, the questions, and a wall clock that survives restarts."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from sid_eval.datasets import load_dataset, open_meta
from sid_eval.slices import load_slice

from .art_api import Policy, open_policy
from .proxy import PolicyProxy, serve
from .rollout import Rollouts
from .settings import TRACK_B, TrackB, arm_dir

SEED = 20261123


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    qrels: dict[str, int]


def questions(dataset: str, slice_name: str) -> list[Question]:
    ds = load_dataset(dataset)
    ids, _ = load_slice(dataset, slice_name)
    return [Question(q, ds.queries[q], ds.qrels[q]) for q in ids]


def training_pool(cfg: TrackB) -> list[Question]:
    """R0's filtered pool when it exists (runs/track-b/r0/filtered_pool.json), else the whole slice."""
    pool = questions(cfg["train_dataset"], cfg["train_slice"])
    path = TRACK_B / "r0" / "filtered_pool.json"
    if path.exists():
        keep = set(json.loads(path.read_text())["qids"])
        pool = [q for q in pool if q.qid in keep]
    return pool


def step_questions(pool: list[Question], step: int, per_step: int) -> list[Question]:
    """Questions of training step ``step`` (1-based): a fixed seeded order, cycled, so a resumed run
    trains on exactly the questions it would have without the restart."""
    order = random.Random(SEED).sample(pool, len(pool))
    start = ((step - 1) * per_step) % len(order)
    return [order[(start + i) % len(order)] for i in range(per_step)]


def eval_temperature(cfg: TrackB) -> float:
    path = TRACK_B / "r0" / "eval_temperature.json"
    if path.exists():
        return float(json.loads(path.read_text())["temperature"])
    return float(cfg["rollout"]["eval_temperature"])


def source_of(dataset: str) -> dict[str, str]:
    return {q: m["source"] for q, m in open_meta(dataset).items()}


class Clock:
    """GPU wall-clock hours of an arm, accumulated across process restarts (runs/track-b/<arm>/clock.json)."""

    def __init__(self, arm: str) -> None:
        self.path = arm_dir(arm) / "clock.json"
        self.before = json.loads(self.path.read_text())["seconds"] if self.path.exists() else 0.0
        self.t0 = time.time()

    @property
    def seconds(self) -> float:
        return self.before + time.time() - self.t0

    @property
    def hours(self) -> float:
        return round(self.seconds / 3600, 4)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"seconds": round(self.seconds, 1), "updated": time.time()}) + "\n")


async def wait_http(url: str, what: str, timeout_s: float = 1800.0) -> None:
    deadline = time.time() + timeout_s
    async with httpx.AsyncClient(timeout=10.0) as client:
        while True:
            try:
                if (await client.get(url)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if time.time() > deadline:
                raise SystemExit(f"{what} at {url} not ready after {timeout_s:.0f}s (ops/trackb/gpu/run.sh starts it)")
            await asyncio.sleep(5)


@dataclass
class Live:
    policy: Policy
    proxy: PolicyProxy
    rollouts: Rollouts


@asynccontextmanager
async def live_policy(
    cfg: TrackB, arm: str, model: str, fork_from: tuple[str, int] | None = None
) -> AsyncIterator[Live]:
    serving = cfg["serving"]
    policy = await open_policy(cfg, model, run_name=arm, fork_from=fork_from)
    proxy = PolicyProxy(policy.base_url, serving["alias"], policy.api_key)
    proxy.point(policy.served_name())
    task = await serve(proxy, int(serving["proxy_port"]))
    rollouts = Rollouts(
        serving["gateway"],
        serving["search"],
        cfg.proxy_url,
        serving["alias"],
        cfg["corpus_id"],
        coordinator_temperature=float(cfg["rollout"]["train_temperature"]),
        coordinator_max_tokens=int(cfg["rollout"]["coordinator_max_tokens"]),
        concurrency=int(cfg["rollout"]["concurrency"]),
    )
    try:
        await wait_http(f"{serving['search']}/healthz", "search-svc")
        await wait_http(f"{serving['gateway']}/readyz", "gateway")
        yield Live(policy, proxy, rollouts)
    finally:
        await rollouts.aclose()
        task.cancel()
        await proxy.aclose()
        await policy.close()


def write_json(path: Path, body: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=2) + "\n")
    tmp.replace(path)
