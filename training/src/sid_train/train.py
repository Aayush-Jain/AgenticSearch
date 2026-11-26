"""The RL loop of one arm (R2a, R2b, R2c): GRPO on team reward with ART, checkpoint evaluation every
``ckpt_eval_every`` steps.

Each step: 8 questions from the filtered pool x 4 team attempts at the training temperature
through the policy proxy -> team reward per episode -> one ART Trajectory per episode (every
agent's own sampled tokens) -> ``backend.train`` -> ART saves and serves the new LoRA, the proxy
moves to it. Resumable: ART restarts at its newest checkpoint and the question order is fixed.

Files under runs/track-b/<arm>/ (ids and numbers only):
- steps.jsonl: one row per step (reward, recall, forks, messages, trained calls, ART metrics, GPU hours)
- episodes.jsonl: one row per episode; evals.jsonl + evals/step<N>.jsonl: checkpoint evaluations
- status.json: the newest step, evaluation and GPU hours (the Air's `trackb.sh status` prints it)
- STOP: created by `trackb.sh stop`; the loop finishes the current step, deletes it and exits
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from statistics import mean
from typing import Any

from .art_api import checkpoint_steps, to_trajectory, train_rl
from .evaluate import checkpoint_eval
from .rollout import Episode, episode_row
from .runtime import Clock, Live, live_policy, step_questions, training_pool, write_json
from .settings import TRACK_B, Arm, TrackB, append_jsonl, arm_dir, freeze_config, read_jsonl
from .trajectory import episode_histories

log = logging.getLogger("sid_train.train")


def warm_start_of(cfg: TrackB, model: str) -> dict[str, Any] | None:
    """The warm-start record (runs/track-b/<warm arm>/warmstart.json) that trained ``model``, if any."""
    for name, body in cfg["arms"].items():
        path = arm_dir(name) / "warmstart.json"
        if body["kind"] == "warmstart" and body.get("model") == model and path.exists():
            return json.loads(path.read_text())
    return None


def fork_source(cfg: TrackB, arm: Arm) -> tuple[str, int] | None:
    spec = arm.get("fork_from")
    if not spec:
        return None
    path = arm_dir(spec["arm"]) / "warmstart.json"
    if not path.exists():
        raise SystemExit(f"{arm.name} forks from {spec['arm']}'s warm start, which has not run ({path} missing)")
    return spec["model"], int(json.loads(path.read_text())["step"])


def group_trajectories(episodes: list[Episode], counts: dict[str, int]) -> list[Any]:
    """ART trajectories of one question's group. Episodes lost to infrastructure are dropped; a group
    with fewer than 2 scored episodes or identical rewards carries no GRPO signal and is skipped."""
    scored = [e for e in episodes if e.reward is not None]
    counts["infra_dropped"] += len(episodes) - len(scored)
    if len(scored) < 2 or len({round(e.reward.reward, 9) for e in scored}) == 1:  # type: ignore[union-attr]
        counts["flat_groups"] += 1
        return []
    out = []
    for e in scored:
        built = episode_histories(e.traces, e.root, e.coordinator)
        counts["trained_calls"] += built.trained_calls
        counts["skipped_calls"] += built.skipped_calls
        if not built.histories:
            counts["untrainable_episodes"] += 1
            continue
        metrics = {k: float(v) for k, v in e.reward.metrics().items()} | {  # type: ignore[union-attr]
            k: float(v) for k, v in e.stats().items() if isinstance(v, (int, float, bool))
        }
        out.append(to_trajectory(built, e.reward.reward, metrics, {"qid": e.qid, "attempt": e.attempt}))  # type: ignore[union-attr]
    return out if len(out) >= 2 else []


def step_row(step: int, episodes: list[Episode], counts: dict[str, int], art_metrics: dict[str, float], clock: Clock,
             elapsed: float) -> dict[str, Any]:  # fmt: skip
    ok = [e for e in episodes if e.reward is not None]
    stats = [e.stats() for e in ok]

    def avg(xs: list[float]) -> float | None:
        return round(mean(xs), 4) if xs else None

    return {
        "step": step,
        "qids": sorted({e.qid for e in episodes}),
        "episodes": len(episodes),
        "reward": avg([e.reward.reward for e in ok]),  # type: ignore[union-attr]
        "recall": avg([e.reward.recall for e in ok]),  # type: ignore[union-attr]
        "ndcg": avg([e.reward.ndcg for e in ok]),  # type: ignore[union-attr]
        "malformed_rate": round(sum(e.reward.malformed for e in ok) / max(1, sum(e.reward.calls for e in ok)), 4),  # type: ignore[union-attr]
        "agents_mean": avg([s["agents"] for s in stats]),
        "forks_mean": avg([s["forks"] for s in stats]),
        "messages_mean": avg([s["messages"] for s in stats]),
        "tokens_mean": avg([s["tokens"] for s in stats]),
        "turn_cap_hits": sum(s["turn_cap_hits"] for s in stats),
        **counts,
        "art": art_metrics,
        "step_s": round(elapsed, 1),
        "gpu_hours": clock.hours,
    }


async def run_rl(cfg: TrackB, arm_name: str, auto_stop: bool = False, max_steps: int | None = None,
                 require_warm_start: bool = True) -> None:  # fmt: skip
    arm = cfg.arm(arm_name)
    if arm.kind != "rl":
        raise SystemExit(f"{arm_name} is a {arm.kind} arm, not rl")
    assert arm.model
    freeze_config(cfg, arm_name)
    d = arm_dir(arm_name)
    fork = fork_source(cfg, arm)
    if require_warm_start and fork is None and warm_start_of(cfg, arm.model) is None:
        raise SystemExit(f"{arm.model} has no warm start yet (sid-train warmstart --arm ...); --no-warm-start to skip")
    if not (TRACK_B / "r0" / "filtered_pool.json").exists():
        log.warning("no R0 filtered pool: training on the whole %s/%s slice", cfg["train_dataset"], cfg["train_slice"])
    rl = cfg["rl"]
    limit = max_steps or int(rl["max_steps"])
    pool = training_pool(cfg)
    k, mw = int(cfg["reward"]["k"]), float(cfg["reward"]["malformed_weight"])
    clock = Clock(arm_name)
    async with live_policy(cfg, arm_name, arm.model, fork_from=fork) as live:
        step = await live.policy.step()
        log.info("%s: %s at step %d, %d training questions", arm_name, arm.model, step, len(pool))
        evaluated = {r["step"] for r in read_jsonl(d / "evals.jsonl") if str(r.get("tag", "")).startswith("step")}
        if step not in evaluated:
            await checkpoint_eval(live, cfg, arm, step, clock)
        while step < limit:
            if (d / "STOP").exists():
                (d / "STOP").unlink()
                log.info("%s: STOP file found, exiting at step %d", arm_name, step)
                break
            step = await one_step(live, cfg, arm, step, pool, k, mw, clock)
            if step % int(rl["ckpt_eval_every"]) == 0 and step not in evaluated:
                row = await checkpoint_eval(live, cfg, arm, step, clock)
                evaluated.add(step)
                if auto_stop and row.get("stop_suggested"):
                    log.info("%s: checkpoint-evaluation slope %s under %s, stopping", arm_name, row["slope_per_20"], rl["stop_slope"])
                    break
            write_status(cfg, arm, step, clock)
        write_status(cfg, arm, step, clock, finished=True)


async def one_step(live: Live, cfg: TrackB, arm: Arm, step: int, pool: list[Any], k: int, mw: float, clock: Clock) -> int:
    rl = cfg["rl"]
    t0 = time.time()
    live.proxy.point(live.policy.served_name(), temperature=None)
    n_skip = len(read_jsonl(arm_dir(arm.name) / "skipped_steps.jsonl"))
    qs = step_questions(pool, step + 1 + n_skip, int(rl["questions_per_step"]))
    prefix = f"track-b/{arm.name}/s{step + 1:04d}" + (f"-r{n_skip}" if n_skip else "")
    groups = await asyncio.gather(
        *(
            live.rollouts.group(
                prefix, q.qid, q.text, q.qrels, int(rl["attempts"]), arm.variant, arm.max_agents, k, mw
            )  # fmt: skip
            for q in qs
        )
    )
    episodes = [e for g in groups for e in g]
    for e in episodes:
        append_jsonl(arm_dir(arm.name) / "episodes.jsonl", episode_row(e) | {"step": step + 1})
    counts = dict.fromkeys(("infra_dropped", "flat_groups", "untrainable_episodes", "trained_calls", "skipped_calls"), 0)
    trajectory_groups = [t for g in groups if (t := group_trajectories(g, counts))]
    art_metrics: dict[str, float] = {}
    if trajectory_groups:
        new_step, art_metrics = await train_rl(live.policy, trajectory_groups, float(rl["learning_rate"]))
    else:
        log.warning("%s: no trainable group at step %d; resampling the next questions", arm.name, step + 1)
        new_step = step
    clock.save()
    append_jsonl(arm_dir(arm.name) / "steps.jsonl", step_row(new_step, episodes, counts | {"groups": len(trajectory_groups)},
                                                             art_metrics, clock, time.time() - t0))  # fmt: skip
    if new_step == step:
        append_jsonl(arm_dir(arm.name) / "skipped_steps.jsonl", {"after_step": step, "qids": [q.qid for q in qs]})
    return new_step


def write_status(cfg: TrackB, arm: Arm, step: int, clock: Clock, finished: bool = False) -> None:
    evals = [r for r in read_jsonl(arm_dir(arm.name) / "evals.jsonl") if "recall" in r]
    last = read_jsonl(arm_dir(arm.name) / "steps.jsonl")[-1:] or [{}]
    write_json(arm_dir(arm.name) / "status.json", {
        "arm": arm.name, "model": arm.model, "step": step, "finished": finished, "gpu_hours": clock.hours,
        "last_step": {k: last[0].get(k) for k in ("reward", "recall", "forks_mean", "messages_mean", "step_s")},
        "last_eval": {k: evals[-1].get(k) for k in ("step", "recall", "ndcg", "slope_per_20", "stop_suggested")} if evals else None,
        "checkpoints": checkpoint_steps(cfg, arm.model or ""),
        "updated": time.time(),
    })  # fmt: skip
