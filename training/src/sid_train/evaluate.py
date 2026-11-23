"""Checkpoint evaluation (in the RL loop, every ckpt_eval_every steps) and R0, the untrained baseline.

Checkpoint evaluation: the current adapter on the 100 fixed ckpt100 questions (opendev), 1 sample
at the evaluation temperature. These questions are never trained on. One summary row per step goes
to runs/track-b/<arm>/evals.jsonl, the per-question rows to evals/step<N>.jsonl.

R0 (base model, no training): the training-pool filter (keep questions with 10-90% base team
success), the checks the plan asks for (turn-cap share, malformed calls, gold coverage), the
temperature sweep on ckpt100, then the other untrained reference rows (all-4B D2-deep, width
control, single agent) on ckpt100 at the chosen temperature. Outputs under runs/track-b/r0/.
"""

from __future__ import annotations

import asyncio
import logging
from statistics import mean
from typing import Any

from sid_eval.datasets import load_dataset

from .rollout import Episode, episode_row
from .runtime import Clock, Live, Question, eval_temperature, live_policy, questions, source_of, write_json
from .settings import Arm, TrackB, append_jsonl, arm_dir, freeze_config, read_jsonl

log = logging.getLogger("sid_train.evaluate")


def summarize(episodes: list[Episode], sources: dict[str, str]) -> dict[str, Any]:
    ok = [e for e in episodes if e.reward is not None]
    out: dict[str, Any] = {"n": len(episodes), "infra_failed": len(episodes) - len(ok)}
    if not ok:
        return out
    stats = [e.stats() for e in ok]
    out |= {
        "recall": round(mean(e.reward.recall for e in ok), 4),  # type: ignore[union-attr]
        "ndcg": round(mean(e.reward.ndcg for e in ok), 4),  # type: ignore[union-attr]
        "reward": round(mean(e.reward.reward for e in ok), 4),  # type: ignore[union-attr]
        "agents_mean": round(mean(s["agents"] for s in stats), 3),
        "forks_mean": round(mean(s["forks"] for s in stats), 3),
        "messages_mean": round(mean(s["messages"] for s in stats), 3),
        "tokens_mean": round(mean(s["tokens"] for s in stats)),
        "malformed_rate": round(sum(e.reward.malformed for e in ok) / max(1, sum(e.reward.calls for e in ok)), 4),  # type: ignore[union-attr]
    }
    by_source: dict[str, list[float]] = {}
    for e in ok:
        by_source.setdefault(sources.get(e.qid, "?"), []).append(e.reward.recall)  # type: ignore[union-attr]
    out["recall_by_source"] = {s: round(mean(v), 4) for s, v in sorted(by_source.items())}
    return out


async def run_eval(
    live: Live,
    cfg: TrackB,
    arm: str,
    variant: str,
    max_agents: int,
    qs: list[Question],
    temperature: float,
    step: int,
    tag: str,
    sources: dict[str, str],
) -> dict[str, Any]:
    async with live.policy.at_step(step) as target:
        live.proxy.point(target, temperature=temperature)
        try:
            groups = await asyncio.gather(
                *(
                    live.rollouts.group(
                        f"track-b/{arm}/{tag}", q.qid, q.text, q.qrels, 1, variant, max_agents,
                        int(cfg["reward"]["k"]), float(cfg["reward"]["malformed_weight"]), record=False,
                    )  # fmt: skip
                    for q in qs
                )
            )
        finally:
            live.proxy.point(live.policy.served_name(), temperature=None)
    episodes = [e for g in groups for e in g]
    for e in episodes:
        append_jsonl(arm_dir(arm) / "evals" / f"{tag}.jsonl", episode_row(e))
    return {"tag": tag, "step": step, "policy": target, "variant": variant, "temperature": temperature, **summarize(episodes, sources)}


async def checkpoint_eval(live: Live, cfg: TrackB, arm: Arm, step: int, clock: Clock) -> dict[str, Any]:
    qs = questions(cfg["dev_dataset"], cfg["rl"]["ckpt_eval_slice"])
    row = await run_eval(
        live, cfg, arm.name, arm.variant, arm.max_agents, qs, eval_temperature(cfg), step, f"step{step:04d}",
        source_of(cfg["dev_dataset"]),
    )  # fmt: skip
    row |= {"slice": cfg["rl"]["ckpt_eval_slice"], "gpu_hours": clock.hours}
    prior = [r for r in read_jsonl(arm_dir(arm.name) / "evals.jsonl") if "recall" in r and r.get("tag", "").startswith("step")]
    curve = [(r["step"], r["recall"]) for r in prior] + ([(step, row["recall"])] if "recall" in row else [])
    row["slope_per_20"] = slope_per_20(curve[-4:])
    row["stop_suggested"] = row["slope_per_20"] is not None and row["slope_per_20"] < float(cfg["rl"]["stop_slope"])
    append_jsonl(arm_dir(arm.name) / "evals.jsonl", row)
    log.info("%s step %d: ckpt100 Recall@10 %s (slope %s)", arm.name, step, row.get("recall"), row["slope_per_20"])
    return row


def slope_per_20(points: list[tuple[int, float]]) -> float | None:
    """Least-squares slope of Recall@10 against steps, per 20 steps (needs 4 checkpoint evaluations)."""
    if len(points) < 4:
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    mx, my = mean(xs), mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return round(20 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, 5) if den else None


# --------------------------------------------------------------------------- R0


async def run_r0(cfg: TrackB, arm_name: str = "r0") -> None:
    arm = cfg.arm(arm_name)
    freeze_config(cfg, arm_name)
    d = arm_dir(arm_name)
    k, mw = int(cfg["reward"]["k"]), float(cfg["reward"]["malformed_weight"])
    pool = questions(cfg["train_dataset"], cfg["train_slice"])[: int(arm.get("questions", 5000))]
    done = {r["qid"] for r in read_jsonl(d / "pool.jsonl")}
    todo = [q for q in pool if q.qid not in done]
    clock = Clock(arm_name)
    async with live_policy(cfg, arm_name, "tb-base") as live:
        log.info("r0: pool filter on %d questions (%d done)", len(todo), len(done))
        for i in range(0, len(todo), 64):
            chunk = todo[i : i + 64]
            groups = await asyncio.gather(
                *(
                    live.rollouts.group(
                        "track-b/r0/pool", q.qid, q.text, q.qrels, int(arm.get("attempts", 4)), arm.variant, arm.max_agents, k, mw,
                        record=False,
                    )  # fmt: skip
                    for q in chunk
                )
            )
            for q, eps in zip(chunk, groups):
                for e in eps:
                    append_jsonl(d / "episodes.jsonl", episode_row(e))
                scored = [e for e in eps if e.reward is not None]
                recalls = [e.reward.recall for e in scored]  # type: ignore[union-attr]
                append_jsonl(d / "pool.jsonl", {"qid": q.qid, "recalls": recalls, "infra_failed": len(eps) - len(scored)})
            clock.save()
        write_filtered_pool(cfg, arm_name)
        write_checks(cfg, arm_name)
        sweep = [float(t) for t in arm.get("sweep") or []]
        dev = questions(cfg["dev_dataset"], cfg["rl"]["ckpt_eval_slice"])
        sources = source_of(cfg["dev_dataset"])
        tagged = {r.get("tag") for r in read_jsonl(d / "evals.jsonl")}
        for t in sweep:
            tag = f"sweep-t{t:g}"
            if tag in tagged:
                continue
            row = await run_eval(live, cfg, arm_name, arm.variant, arm.max_agents, dev, t, 0, tag, sources)
            append_jsonl(d / "evals.jsonl", row | {"slice": cfg["rl"]["ckpt_eval_slice"], "gpu_hours": clock.hours})
            clock.save()
        temperature = choose_temperature(arm_name) or float(cfg["rollout"]["eval_temperature"])
        for variant, max_agents in (arm.get("references") or {}).items():
            tag = f"ref-{variant}"
            if tag in tagged:
                continue
            row = await run_eval(live, cfg, arm_name, variant, int(max_agents), dev, temperature, 0, tag, sources)
            append_jsonl(d / "evals.jsonl", row | {"slice": cfg["rl"]["ckpt_eval_slice"], "gpu_hours": clock.hours})
            clock.save()
    clock.save()


def write_filtered_pool(cfg: TrackB, arm_name: str) -> dict[str, Any]:
    f = cfg["filter"]
    rows = read_jsonl(arm_dir(arm_name) / "pool.jsonl")
    keep = []
    for r in rows:
        if not r["recalls"]:
            continue
        rate = sum(x >= float(f["success_recall"]) for x in r["recalls"]) / len(r["recalls"])
        if float(f["min_rate"]) <= rate <= float(f["max_rate"]):
            keep.append(r["qid"])
    body = {"qids": keep, "examined": len(rows), "kept": len(keep), "rule": f}
    write_json(arm_dir(arm_name) / "filtered_pool.json", body)
    return body


def write_checks(cfg: TrackB, arm_name: str) -> dict[str, Any]:
    rows = [r for r in read_jsonl(arm_dir(arm_name) / "episodes.jsonl") if "reward" in r]
    agents = sum(r["agents"] for r in rows)
    calls = sum(r["calls"] for r in rows)
    turn_cap = sum(r["turn_cap_hits"] for r in rows) / agents if agents else None
    ds = load_dataset(cfg["train_dataset"])
    body = {
        "episodes": len(rows),
        "infra_failed": sum(1 for r in read_jsonl(arm_dir(arm_name) / "episodes.jsonl") if "infra_error" in r),
        "turn_cap_share": round(turn_cap, 4) if turn_cap is not None else None,
        "raise_turn_cap": bool(turn_cap is not None and turn_cap > 0.3),
        "malformed_rate": round(sum(r["malformed"] for r in rows) / calls, 4) if calls else None,
        "forks_mean": round(mean(r["forks"] for r in rows), 3) if rows else None,
        "messages_mean": round(mean(r["messages"] for r in rows), 3) if rows else None,
        "recall_mean": round(mean(r["recall"] for r in rows), 4) if rows else None,
        "gold_coverage": {s: {k: v for k, v in st.items() if k in ("candidates", "kept", "examined", "dropped")}
                          for s, st in (ds.provenance.get("sources") or {}).items()},  # fmt: skip
    }
    write_json(arm_dir(arm_name) / "checks.json", body)
    return body


def choose_temperature(arm_name: str) -> float | None:
    sweep = [r for r in read_jsonl(arm_dir(arm_name) / "evals.jsonl") if str(r.get("tag", "")).startswith("sweep") and "recall" in r]
    if not sweep:
        return None
    best = max(sweep, key=lambda r: (r["recall"], -abs(r["temperature"] - 0.7)))
    write_json(arm_dir(arm_name) / "eval_temperature.json", {"temperature": best["temperature"], "from": [
        {"temperature": r["temperature"], "recall": r["recall"], "forks_mean": r.get("forks_mean"), "messages_mean": r.get("messages_mean")}
        for r in sweep
    ]})  # fmt: skip
    return float(best["temperature"])
