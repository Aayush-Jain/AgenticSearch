"""`sid-train smoke`: the first thing to run on a new GPU box, before any arm (about 15 minutes).

Checks the whole chain with a throwaway model (tb-smoke): ART starts vLLM; the proxy answers;
a tool call parses and carries logprobs; one TB-swarm group and one TB-coord episode run through
the gateway on open training questions; their trajectories build with no prompt mismatches; one RL
step and one SFT step save checkpoints, and the proxy serves the new step. Writes
runs/track-b/smoke/smoke.json; `--clean` then deletes tb-smoke's ART directory.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from typing import Any

from .art_api import checkpoint_dir, to_trajectory, train_rl, train_sft
from .evaluate import run_eval
from .runtime import Live, eval_temperature, live_policy, questions, source_of, training_pool, write_json
from .settings import ART_DIR, TrackB, arm_dir
from .trajectory import episode_histories, sft_messages

log = logging.getLogger("sid_train.smoke")

MODEL = "tb-smoke"
TOOL = {"type": "function", "function": {"name": "search", "description": "Search the corpus.",
        "parameters": {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                       "required": ["queries"]}}}  # fmt: skip


async def chat_check(live: Live) -> dict[str, Any]:
    body = {
        "model": "tb-policy", "temperature": 0.0, "max_tokens": 64, "logprobs": True, "tools": [TOOL],
        "messages": [{"role": "system", "content": "Use the search tool."},
                     {"role": "user", "content": "Find the birthplace of Ada Lovelace."}],
    }  # fmt: skip
    r = await live.rollouts.http.post(f"{live.rollouts.policy_url}/chat/completions", json=body)
    choice = (r.json().get("choices") or [{}])[0]
    calls = (choice.get("message") or {}).get("tool_calls") or []
    return {
        "status": r.status_code,
        "tool_call_parsed": bool(calls) and calls[0]["function"]["name"] == "search",
        "logprobs": bool((choice.get("logprobs") or {}).get("content")),
    }


async def run_smoke(cfg: TrackB, clean: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"started": time.time()}
    k, mw = int(cfg["reward"]["k"]), float(cfg["reward"]["malformed_weight"])
    pool = training_pool(cfg)
    async with live_policy(cfg, "smoke", MODEL) as live:
        out["policy"] = {"base_url": live.policy.base_url, "served": live.policy.served_name(), "step": await live.policy.step()}
        out["chat"] = await chat_check(live)

        q = pool[0]
        swarm = await live.rollouts.group("track-b/smoke/swarm", q.qid, q.text, q.qrels, 2, "TB-swarm", 4, k, mw)
        coord = await live.rollouts.group("track-b/smoke/coord", pool[1].qid, pool[1].text, pool[1].qrels, 1, "TB-coord", 3, k, mw)
        out["episodes"] = []
        trajectories = []
        conversations = []
        for e in swarm + coord:
            built = episode_histories(e.traces, e.root, e.coordinator)
            out["episodes"].append({
                "variant": e.variant, "infra_error": e.infra_error, "reward": e.reward.reward if e.reward else None,
                **(e.stats() if e.reward else {}), "histories": len(built.histories),
                "trained_calls": built.trained_calls, "skipped_calls": built.skipped_calls,
                "coordinator_calls": len(e.coordinator),
            })  # fmt: skip
            if e.variant == "TB-swarm" and e.reward is not None and built.histories:
                trajectories.append(to_trajectory(built, e.reward.reward, {}, {"qid": e.qid}))
                conversations += [(sft_messages(h), h.tools) for h in built.histories if h.n_trained]

        if len(trajectories) == 2:
            if trajectories[0].reward == trajectories[1].reward:
                trajectories[1].reward += 0.1  # smoke only: GRPO needs a reward difference to take a step
            before = await live.policy.step()
            step, metrics = await train_rl(live.policy, [trajectories], 1e-6)
            live.proxy.point(live.policy.served_name())
            out["rl"] = {"before": before, "after": step, "metrics": metrics,
                         "checkpoint": checkpoint_dir(cfg, MODEL, step).exists(), "serves_new_step": (await chat_check(live))["status"] == 200}  # fmt: skip
        if "rl" in out:
            dev = questions(cfg["dev_dataset"], cfg["rl"]["ckpt_eval_slice"])[:2]
            row = await run_eval(live, cfg, "smoke", "TB-swarm", 4, dev, eval_temperature(cfg), out["rl"]["before"], "old-step",
                                 source_of(cfg["dev_dataset"]))  # fmt: skip
            out["old_step_eval"] = {k: row.get(k) for k in ("policy", "n", "infra_failed", "recall")}
        if conversations:
            step = await train_sft(live.policy, conversations[:2], 1e-6)
            out["sft"] = {"after": step, "checkpoint": checkpoint_dir(cfg, MODEL, step).exists()}

    eps = out["episodes"]
    out["checks"] = {
        "tool_call_parsed": out["chat"]["tool_call_parsed"],
        "logprobs": out["chat"]["logprobs"],
        "episodes_scored": all(e["infra_error"] is None for e in eps),
        "no_prompt_mismatch": all(e["skipped_calls"] == 0 for e in eps),
        "coordinator_recorded": any(e["variant"] == "TB-coord" and e["coordinator_calls"] > 0 for e in eps),
        "rl_step": bool(out.get("rl", {}).get("checkpoint")) and out["rl"]["after"] > out["rl"]["before"],
        "old_step_served": out.get("old_step_eval", {}).get("n") == 2 and out["old_step_eval"].get("infra_failed") == 0,
        "sft_step": bool(out.get("sft", {}).get("checkpoint")),
    }
    out["ok"] = all(out["checks"].values())
    out["finished"] = time.time()
    write_json(arm_dir("smoke") / "smoke.json", out)
    log.info("smoke: %s", json.dumps(out["checks"]))
    if clean:
        shutil.rmtree(ART_DIR / cfg["project"] / "models" / MODEL, ignore_errors=True)
    return out
