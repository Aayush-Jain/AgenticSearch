"""Warm starts (R1 for R2a/R2b, r2c-warm for R2c): sample team episodes with the base model, keep
the best, fine-tune on them, record the checkpoint step.

R1 samples TB-swarm-warm (tb_system.md plus the fork hint) so the base model forks at all, then
strips the hint from every system prompt before fine-tuning: the warm-started policy forks
without being told to, and RL starts from the TB-swarm prompt it trains under.

Files under runs/track-b/<arm>/:
- episodes.jsonl: every sampled episode (ids and numbers)
- candidates.jsonl: the conversations of scored candidate episodes. Contains open-dataset question
  and passage text: it stays on the GPU box (export_results.sh never copies it).
- warmstart.json: {model, step, ...}; R2a/R2c continue from it, R2b forks it. Never deleted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from statistics import mean
from typing import Any

from .art_api import train_sft
from .rollout import Episode, episode_row
from .runtime import Clock, live_policy, training_pool, write_json
from .settings import REPO_ROOT, TrackB, append_jsonl, arm_dir, freeze_config, read_jsonl
from .trajectory import episode_histories, sft_messages

log = logging.getLogger("sid_train.warmstart")

FORK_HINT = REPO_ROOT / "configs" / "prompts" / "trackb" / "tb_fork_hint.md"


def fork_hint() -> str:
    """The hint as it appears in the rendered system prompt (comment lines dropped)."""
    lines = [ln for ln in FORK_HINT.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("<!--")]
    return "\n".join(lines).strip()


def candidate(ep: Episode, strip: str | None) -> dict[str, Any]:
    built = episode_histories(ep.traces, ep.root, ep.coordinator)
    replace = ("\n\n" + strip, "") if strip else None
    conversations = [{"messages": sft_messages(h, replace), "tools": h.tools} for h in built.histories if h.n_trained]
    assert ep.reward is not None
    return {
        "qid": ep.qid, "attempt": ep.attempt, "reward": ep.reward.reward, "recall": ep.reward.recall,
        "malformed": ep.reward.malformed, "forks": ep.stats()["forks"], "conversations": conversations,
    }  # fmt: skip


def select(rows: list[dict[str, Any]], keep: int, require_fork: bool, per_question: int) -> list[dict[str, Any]]:
    """Best episodes first (team reward, then fewer malformed calls), reward above 0, at most
    ``per_question`` per question, at least one fork if ``require_fork``."""
    pool = [r for r in rows if r["reward"] > 0 and r["conversations"] and (r["forks"] > 0 or not require_fork)]
    pool.sort(key=lambda r: (-r["reward"], r["malformed"], r["qid"], r["attempt"]))
    taken: dict[str, int] = {}
    out = []
    for r in pool:
        if taken.get(r["qid"], 0) >= per_question:
            continue
        taken[r["qid"]] = taken.get(r["qid"], 0) + 1
        out.append(r)
        if len(out) >= keep:
            break
    return out


async def run_warmstart(cfg: TrackB, arm_name: str) -> dict[str, Any]:
    arm = cfg.arm(arm_name)
    if arm.kind != "warmstart":
        raise SystemExit(f"{arm_name} is a {arm.kind} arm, not warmstart")
    assert arm.model
    d = arm_dir(arm_name)
    if (d / "warmstart.json").exists():
        raise SystemExit(f"{d / 'warmstart.json'} exists: {arm_name} already ran (warm starts are never redone)")
    freeze_config(cfg, arm_name)
    variant = arm.get("sample_variant") or arm.variant
    strip = fork_hint() if variant != arm.get("train_variant", variant) else None
    k, mw = int(cfg["reward"]["k"]), float(cfg["reward"]["malformed_weight"])
    qs = training_pool(cfg)[: int(arm.get("questions", 500))]
    done = {r["qid"] for r in read_jsonl(d / "episodes.jsonl")}
    todo = [q for q in qs if q.qid not in done]
    clock = Clock(arm_name)
    async with live_policy(cfg, arm_name, arm.model) as live:
        start_step = await live.policy.step()
        log.info("%s: sampling %s on %d questions (%d done)", arm_name, variant, len(todo), len(done))
        for i in range(0, len(todo), 64):
            chunk = todo[i : i + 64]
            groups = await asyncio.gather(
                *(live.rollouts.group(f"track-b/{arm_name}/sample", q.qid, q.text, q.qrels, int(arm.get("attempts", 4)),
                                      variant, arm.max_agents, k, mw) for q in chunk)  # fmt: skip
            )
            for eps in groups:
                for e in eps:
                    if e.reward is not None:
                        append_jsonl(d / "candidates.jsonl", candidate(e, strip))
                    append_jsonl(d / "episodes.jsonl", episode_row(e))
            clock.save()
        rows = read_jsonl(d / "candidates.jsonl")
        kept = select(rows, int(arm.get("keep", 600)), bool(arm.get("require_fork", False)), int(arm.get("per_question", 2)))
        if not kept:
            raise SystemExit(f"{arm_name}: no episode qualifies for the warm start ({len(rows)} candidates)")
        if strip and any(strip in str(m.get("content")) for r in kept for c in r["conversations"] for m in c["messages"]):
            raise SystemExit(f"{arm_name}: the fork hint survived stripping; check {FORK_HINT}")
        conversations = [(c["messages"], c["tools"]) for r in kept for c in r["conversations"]] * int(cfg["sft"]["epochs"])
        t0 = time.time()
        step = await train_sft(live.policy, conversations, float(cfg["sft"]["learning_rate"]))
        clock.save()
        body = {
            "arm": arm_name, "model": arm.model, "step": step, "start_step": start_step, "sample_variant": variant,
            "hint_stripped": bool(strip), "candidates": len(rows), "kept": len(kept),
            "kept_questions": len({r["qid"] for r in kept}), "conversations": len(conversations),
            "reward_all": round(mean(r["reward"] for r in rows), 4) if rows else None,
            "reward_kept": round(mean(r["reward"] for r in kept), 4),
            "forks_kept": round(mean(r["forks"] for r in kept), 3),
            "kept_ids": [[r["qid"], r["attempt"]] for r in kept],
            "sft_s": round(time.time() - t0, 1), "gpu_hours": clock.hours, "finished": time.time(),
        }  # fmt: skip
        write_json(d / "warmstart.json", body)
        log.info("%s: %s fine-tuned on %d episodes -> step %d", arm_name, arm.model, len(kept), step)
        return body


def warm_summary(arm_name: str) -> dict[str, Any] | None:
    path = arm_dir(arm_name) / "warmstart.json"
    return json.loads(path.read_text()) if path.exists() else None
