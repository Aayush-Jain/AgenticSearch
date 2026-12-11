"""End-to-end resumable Looped Qwen3 MuSiQue experiment pipeline (Phases 1 -> 4).

Stages (all idempotent and step-safe resumable from disk + Google Drive):
  1. ``filter-rl`` : Score 2,400 MuSiQue train candidates with 0060 (4 attempts) -> pick 1,200 high-signal RL Qs
  2. ``gen-sft``   : Generate & verify 500-600 hop-balanced SFT search demonstrations from 600 disjoint train Qs
  3. ``sft``       : 1-epoch SFT warm-up for Arm 2 (non-looped) and Arm 3 (looped + hybrid gate) + dev sanity check
  4. ``rl``        : 100 GRPO RL steps for Arm 2, then 100 GRPO RL steps for Arm 3 (saving every 10 steps + latest
                     checkpoint & exact question cursor every step; dev checks every 20 steps)
  5. ``eval``      : Reserved evaluation on all 2,061 unused MuSiQue dev Qs (musique-v1) + 123 unused 2Wiki Qs
                     (wiki18-v1) across Arm 1 (0060), Arm 2 (best dev step), and Arm 3 (best dev step at passes 1/2/3),
                     including a fixed reader pass over top-10 retrieved docs for answer EM/F1.
  6. ``all``       : Run stages 1 -> 5 sequentially with Google Drive sync after every step/stage.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import httpx

from ..reward import team_reward
from ..rollout import Episode, Rollouts
from ..trajectory import episode_histories, sft_messages
from .config import LoopConfig
from .metrics import exact_match, paired_bootstrap_diff, retrieval_metrics, summarize_eval_rows, token_f1
from .trainer import GRPOEpisodeInput, LoopedPyTorchTrainer, TokenizedHistory, tokenize_history, tokenize_sft_conversation
from .vllm_client import ManagedLoopedVLLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sid_train.looped.pipeline")

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = REPO_ROOT / "data" / "eval" / "musique-loop"
EXP_ROOT = REPO_ROOT / "runs" / "track-b" / "loop-exp"
SEED = 20261201

VARIANT = "TB-nomsg"
MAX_AGENTS = 4
TRAIN_TEMP = 1.0
EVAL_TEMP = 0.7
DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Unique per-process tag so gateway SQLite never replays cached failed teams from a prior crashed session
# while pipeline.py's own JSONL/cursor files still handle exact resume.
SESSION_TAG = f"s{int(time.time()) % 1000000:06d}"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, body: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(json.loads(ln))
    return out


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _dir_digests(d: Path) -> dict[str, str]:
    if not d.is_dir():
        return {}
    return {
        p.name: _sha256_file(p)
        for p in sorted(d.iterdir())
        if p.is_file() and p.name != "optimizer.pt"
    }


def _fused_doc_ids(output: dict[str, Any]) -> list[str]:
    return [f["doc_id"] for f in (output.get("fused") or []) if isinstance(f, dict) and f.get("doc_id")]


def _count_search_calls(ep: Episode) -> int:
    total = 0
    for trace in ep.traces.values():
        for call in trace.get("calls") or []:
            msg = ((call.get("raw") or {}).get("choice") or {}).get("message") or {}
            for tc in msg.get("tool_calls") or []:
                fn = (tc.get("function") or {}).get("name") or ""
                if fn == "search":
                    total += 1
    return total


def _update_global_status(phase: str, detail: dict[str, Any]) -> None:
    _write_json(
        EXP_ROOT / "pipeline_status.json",
        {
            "phase": phase,
            "updated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "updated_ts": time.time(),
            **detail,
        },
    )


def _sync_drive(sync_cmd: str | None) -> None:
    if not sync_cmd:
        return
    try:
        subprocess.run(sync_cmd, shell=True, check=False, timeout=300)
    except Exception as exc:
        log.warning("drive sync warning: %r", exc)


async def _wait_http(url: str, name: str, timeout_s: float = 240.0) -> None:
    async with httpx.AsyncClient(timeout=10.0) as client:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                if (await client.get(url)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2.0)
        raise RuntimeError(f"{name} at {url} not ready after {timeout_s:.0f}s")


async def _score_episodes_for_question(
    rollouts: Rollouts,
    prefix: str,
    q: dict[str, Any],
    attempts: int,
) -> list[Episode]:
    eps = await rollouts.group(
        prefix,
        q["qid"],
        q["question"],
        q["qrels"],
        attempts,
        VARIANT,
        MAX_AGENTS,
        10,
        0.1,
    )
    return eps


async def _answer_with_reader(
    http: httpx.AsyncClient,
    search_url: str,
    proxy_url: str,
    corpus_id: str,
    question: str,
    ranked_ids: list[str],
) -> str:
    """Fixed deterministic (T=0.0) reader over top-10 retrieved passages for EM/F1."""
    top10 = list(dict.fromkeys(ranked_ids))[:10]
    passages_txt: list[str] = []
    if top10:
        try:
            r = await http.post(f"{search_url}/corpora/{corpus_id}/docs", json={"ids": top10, "max_tokens": 300})
            if r.status_code == 200:
                for i, d in enumerate(r.json().get("docs") or [], start=1):
                    if d.get("found") and d.get("text"):
                        passages_txt.append(f"[{i}] {d['text'][:1200]}")
        except httpx.HTTPError:
            pass
    context = "\n\n".join(passages_txt) if passages_txt else "(no passages retrieved)"
    prompt = (
        "Answer the question concisely using ONLY the passages below. "
        "Output just the short answer phrase (no explanation).\n\n"
        f"Passages:\n{context}\n\nQuestion: {question}\nShort answer:"
    )
    try:
        resp = await http.post(
            f"{proxy_url}/chat/completions",
            json={
                "model": "tb-policy",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 64,
            },
        )
        if resp.status_code == 200:
            content = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return content.strip().splitlines()[0].strip() if content.strip() else ""
    except httpx.HTTPError:
        pass
    return ""


# =============================================================================
# Stage 1: Filter RL Candidate Pool (2,400 -> 1,200 high-signal Qs tilted 3/4-hop)
# =============================================================================


async def run_filter_rl(
    *,
    vllm: ManagedLoopedVLLM,
    rollouts: Rollouts,
    base_ckpt: Path,
    target_size: int = 1200,
    attempts: int = 4,
    batch_size: int = 16,
    concurrency: int = 16,
    sync_cmd: str | None = None,
) -> Path:
    out_dir = EXP_ROOT / "filter"
    pool_out = out_dir / "rl_pool.json"
    if pool_out.exists():
        log.info("Stage 1 (filter-rl) already complete: %s", pool_out)
        return pool_out

    cands = _read_jsonl(DATA_DIR / "train_rl_cand.jsonl")
    log_path = out_dir / "pool.jsonl"
    done_rows = [r for r in _read_jsonl(log_path) if r.get("recalls")]
    done_by_qid = {r["qid"]: r for r in done_rows}
    todo = [q for q in cands if q["qid"] not in done_by_qid]

    await vllm.wake_up()
    await vllm.set_passes(1)
    await vllm.load_checkpoint(base_ckpt, lora_name="base0060", temperature=TRAIN_TEMP)

    log.info("Stage 1 (filter-rl): %d done, %d remaining out of %d", len(done_by_qid), len(todo), len(cands))
    _update_global_status("filter-rl", {"done": len(done_by_qid), "total": len(cands)})

    # Rolling per-question worker pool so fast questions never wait on slow stragglers
    # and every finished question is flushed immediately to pool.jsonl.
    max_in_flight_qs = max(4, min(batch_size, max(4, concurrency // max(1, attempts) + 2)))
    q_sem = asyncio.Semaphore(max_in_flight_qs)
    completed_since_sync = 0
    consecutive_infra_fails = 0

    async def _run_one(q: dict[str, Any]) -> tuple[dict[str, Any], list[Episode]]:
        async with q_sem:
            eps = await _score_episodes_for_question(rollouts, f"loop-filter-{SESSION_TAG}/{q['qid']}", q, attempts)
            return q, eps

    tasks = [asyncio.create_task(_run_one(q)) for q in todo]
    for fut in asyncio.as_completed(tasks):
        q, eps = await fut
        scored = [e for e in eps if e.reward is not None]
        if not scored:
            consecutive_infra_fails += 1
            log.warning("filter-rl: %s had 0/%d scored episodes (infra failure); skipping write", q["qid"], len(eps))
            if consecutive_infra_fails >= 8:
                for t in tasks:
                    t.cancel()
                raise RuntimeError("filter-rl: 8 consecutive questions had 0 scored episodes (vLLM/gateway unhealthy)")
            continue
        consecutive_infra_fails = 0
        recalls = [round(e.reward.recall, 4) for e in scored]  # type: ignore[union-attr]
        full_covs = [
            retrieval_metrics(_fused_doc_ids(e.output), q["qrels"])["full_coverage"] for e in scored
        ]
        row = {
            "qid": q["qid"],
            "hop": q["hop"],
            "n_supporting": q["n_supporting"],
            "recalls": recalls,
            "full_covs": full_covs,
            "mean_recall": round(mean(recalls), 4),
            "spread": round(max(recalls) - min(recalls), 4) if len(recalls) >= 2 else 0.0,
            "infra_failed": len(eps) - len(scored),
        }
        _append_jsonl(log_path, row)
        done_by_qid[q["qid"]] = row
        completed_since_sync += 1
        _update_global_status("filter-rl", {"done": len(done_by_qid), "total": len(cands)})
        if completed_since_sync >= 40:
            completed_since_sync = 0
            log.info("filter-rl progress: %d/%d", len(done_by_qid), len(cands))
            _sync_drive(sync_cmd)

    # Select 1,200 high-signal RL questions tilted toward 3-hop & 4-hop (~20% hard 2-hop, ~40% 3-hop, ~40% 4-hop)
    quotas = {"2hop": int(target_size * 0.20), "3hop": int(target_size * 0.40), "4hop": target_size - int(target_size * 0.60)}
    by_qid_cand = {q["qid"]: q for q in cands}
    selected_qids: list[str] = []
    selection_stats: dict[str, Any] = {}
    rng = random.Random(SEED)

    for hop, quota in quotas.items():
        bucket = [r for r in done_by_qid.values() if r["hop"] == hop and r["recalls"]]
        # Tier 1: non-zero spread AND partial recall (0.1 <= mean_recall <= 0.9) — richest GRPO gradient!
        tier1 = [r for r in bucket if r["spread"] > 0.0 and 0.1 <= r["mean_recall"] <= 0.9]
        # Tier 2: any non-zero spread (even if mean < 0.1 or > 0.9)
        tier2 = [r for r in bucket if r["spread"] > 0.0 and r not in tier1]
        # Tier 3: hard partially/unsolved questions (mean_recall < 0.9) as fallback
        tier3 = [r for r in bucket if r["spread"] == 0.0 and r["mean_recall"] < 0.9]
        for t in (tier1, tier2, tier3):
            rng.shuffle(t)
        ranked = tier1 + tier2 + tier3
        chosen = ranked[:quota]
        selected_qids.extend(r["qid"] for r in chosen)
        selection_stats[hop] = {
            "available": len(bucket),
            "tier1_partial_with_spread": len(tier1),
            "tier2_other_spread": len(tier2),
            "selected": len(chosen),
            "selected_mean_recall": round(mean(r["mean_recall"] for r in chosen), 4) if chosen else 0.0,
        }

    rng.shuffle(selected_qids)
    # Write ordered RL pool JSONL + manifest with sha256
    rl_jsonl = out_dir / "rl_pool.jsonl"
    tmp = rl_jsonl.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for qid in selected_qids:
            f.write(json.dumps(by_qid_cand[qid], ensure_ascii=False) + "\n")
    tmp.replace(rl_jsonl)

    meta = {
        "total_examined": len(done_by_qid),
        "selected_count": len(selected_qids),
        "quotas": quotas,
        "by_hop": selection_stats,
        "pool_sha256": _sha256_file(rl_jsonl),
        "qids": selected_qids,
    }
    _write_json(pool_out, meta)
    _sync_drive(sync_cmd)
    log.info("Stage 1 complete: selected %d RL questions (%s)", len(selected_qids), selection_stats)
    return pool_out


# =============================================================================
# Stage 2: Generate & Strictly Verify SFT Demonstrations (~500-600 trajectories)
# =============================================================================


async def run_gen_sft(
    *,
    vllm: ManagedLoopedVLLM,
    rollouts: Rollouts,
    base_ckpt: Path,
    attempts: int = 6,
    target_per_hop: int = 200,
    batch_size: int = 12,
    concurrency: int = 16,
    sync_cmd: str | None = None,
) -> Path:
    out_dir = EXP_ROOT / "sft_data"
    verified_path = out_dir / "verified_sft.jsonl"
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and verified_path.exists():
        log.info("Stage 2 (gen-sft) already complete: %s", verified_path)
        return verified_path

    sft_qs = _read_jsonl(DATA_DIR / "train_sft.jsonl")
    raw_path = out_dir / "raw_candidates.jsonl"
    done_raw = _read_jsonl(raw_path)
    done_qids = {r["qid"] for r in done_raw}
    todo = [q for q in sft_qs if q["qid"] not in done_qids]

    await vllm.wake_up()
    await vllm.set_passes(1)
    await vllm.load_checkpoint(base_ckpt, lora_name="base0060", temperature=TRAIN_TEMP)

    log.info("Stage 2 (gen-sft): %d Qs done, %d remaining", len(done_qids), len(todo))
    _update_global_status("gen-sft", {"done_qs": len(done_qids), "total_qs": len(sft_qs)})

    max_in_flight_qs = max(4, min(batch_size, max(4, concurrency // max(1, attempts) + 2)))
    q_sem = asyncio.Semaphore(max_in_flight_qs)
    completed_since_sync = 0
    consecutive_infra_fails = 0

    async def _run_one_sft(q: dict[str, Any]) -> tuple[dict[str, Any], list[Episode]]:
        async with q_sem:
            eps = await _score_episodes_for_question(rollouts, f"loop-sft-{SESSION_TAG}/{q['qid']}", q, attempts)
            return q, eps

    tasks = [asyncio.create_task(_run_one_sft(q)) for q in todo]
    for fut in asyncio.as_completed(tasks):
        q, eps = await fut
        if not any(e.reward is not None for e in eps):
            consecutive_infra_fails += 1
            log.warning("gen-sft: %s had 0/%d scored episodes (infra failure); skipping write", q["qid"], len(eps))
            if consecutive_infra_fails >= 8:
                for t in tasks:
                    t.cancel()
                raise RuntimeError("gen-sft: 8 consecutive questions had 0 scored episodes (vLLM/gateway unhealthy)")
            continue
        consecutive_infra_fails = 0
        # Rank episodes by (0 malformed, full_coverage, recall, search_calls > 0)
        good_eps: list[dict[str, Any]] = []
        for e in eps:
            if e.reward is None:
                continue
            if e.reward.malformed > 0:
                continue
            sc = _count_search_calls(e)
            if sc == 0:
                continue
            rm = retrieval_metrics(_fused_doc_ids(e.output), q["qrels"])
            if rm["recall"] < 0.75:
                continue
            built = episode_histories(e.traces, e.root, e.coordinator)
            if not built.histories or built.skipped_calls > 0:
                continue
            convs = [{"messages": sft_messages(h), "tools": h.tools} for h in built.histories if h.n_trained > 0]
            if not convs:
                continue
            good_eps.append(
                {
                    "qid": q["qid"],
                    "hop": q["hop"],
                    "attempt": e.attempt,
                    "recall": round(rm["recall"], 4),
                    "full_coverage": rm["full_coverage"],
                    "search_calls": sc,
                    "conversations": convs,
                }
            )
        good_eps.sort(key=lambda x: (x["full_coverage"], x["recall"], -len(x["conversations"])), reverse=True)
        _append_jsonl(raw_path, {"qid": q["qid"], "hop": q["hop"], "kept": good_eps[:2]})
        done_qids.add(q["qid"])
        completed_since_sync += 1
        _update_global_status("gen-sft", {"done_qs": len(done_qids), "total_qs": len(sft_qs)})
        if completed_since_sync >= 25:
            completed_since_sync = 0
            log.info("gen-sft progress: %d/%d Qs", len(done_qids), len(sft_qs))
            _sync_drive(sync_cmd)

    # Assemble hop-balanced verified conversations (~500-600 trajectories)
    all_raw = _read_jsonl(raw_path)
    rng = random.Random(SEED)
    by_hop: dict[str, list[dict[str, Any]]] = {"2hop": [], "3hop": [], "4hop": []}
    for row in all_raw:
        hop = row["hop"]
        for ep in row.get("kept") or []:
            by_hop.setdefault(hop, []).append(ep)

    selected_eps: list[dict[str, Any]] = []
    hop_counts: dict[str, int] = {}
    for hop in ("2hop", "3hop", "4hop"):
        bucket = by_hop.get(hop, [])
        bucket.sort(key=lambda x: (x["full_coverage"], x["recall"]), reverse=True)
        take = bucket[:target_per_hop]
        selected_eps.extend(take)
        hop_counts[hop] = len(take)

    # Flatten to individual verified agent conversations and shuffle deterministically
    convs_out: list[dict[str, Any]] = []
    for ep in selected_eps:
        for conv in ep["conversations"]:
            convs_out.append(
                {
                    "qid": ep["qid"],
                    "hop": ep["hop"],
                    "recall": ep["recall"],
                    "full_coverage": ep["full_coverage"],
                    "messages": conv["messages"],
                    "tools": conv["tools"],
                }
            )
    rng.shuffle(convs_out)

    tmp = verified_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for c in convs_out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    tmp.replace(verified_path)

    summary = {
        "questions_sampled": len(all_raw),
        "verified_episodes": len(selected_eps),
        "verified_episodes_by_hop": hop_counts,
        "verified_conversations": len(convs_out),
        "sha256": _sha256_file(verified_path),
    }
    _write_json(summary_path, summary)
    _sync_drive(sync_cmd)
    log.info("Stage 2 complete: %s", summary)
    return verified_path


# =============================================================================
# Helper: Evaluate a checkpoint on dev_select or eval_reserved / 2wiki_eval
# =============================================================================


async def eval_checkpoint_slice(
    *,
    vllm: ManagedLoopedVLLM,
    rollouts: Rollouts,
    http: httpx.AsyncClient,
    search_url: str,
    proxy_url: str,
    ckpt_dir: Path,
    lora_name: str,
    questions: list[dict[str, Any]],
    corpus_id: str,
    num_passes: int,
    out_jsonl: Path,
    tag: str,
    with_reader: bool = False,
    batch_size: int = 24,
    sync_cmd: str | None = None,
) -> dict[str, Any]:
    done_rows = [r for r in _read_jsonl(out_jsonl) if r.get("infra_error") is None]
    done_qids = {r["qid"] for r in done_rows}
    todo = [q for q in questions if q["qid"] not in done_qids]

    if todo:
        await vllm.wake_up()
        await vllm.set_passes(num_passes)
        await vllm.load_checkpoint(ckpt_dir, lora_name=lora_name, temperature=EVAL_TEMP)
        prev_corpus = rollouts.corpus_id
        rollouts.corpus_id = corpus_id
        try:
            for i in range(0, len(todo), batch_size):
                batch = todo[i : i + batch_size]
                eps = await asyncio.gather(
                    *(
                        rollouts.episode(
                            f"eval-{SESSION_TAG}/{tag}/{q['qid']}", q["qid"], q["question"], 0, VARIANT, MAX_AGENTS, record=False
                        )
                        for q in batch
                    )
                )
                # Optional reader pass (T=0.0) for answer EM/F1
                preds: list[str] = [""] * len(batch)
                if with_reader:
                    vllm.proxy.point(lora_name, temperature=0.0)
                    preds = list(
                        await asyncio.gather(
                            *(
                                _answer_with_reader(
                                    http,
                                    search_url,
                                    proxy_url,
                                    corpus_id,
                                    q["question"],
                                    _fused_doc_ids(e.output),
                                )
                                for q, e in zip(batch, eps)
                            )
                        )
                    )
                    vllm.proxy.point(lora_name, temperature=EVAL_TEMP)

                for q, ep, pred in zip(batch, eps, preds):
                    if ep.infra_error is not None:
                        log.warning("eval %s: %s had infra_error=%s; skipping write", tag, q["qid"], ep.infra_error)
                        continue
                    rew = team_reward(ep.output, ep.traces, q["qrels"], k=10, malformed_weight=0.1)
                    rm = retrieval_metrics(_fused_doc_ids(ep.output), q["qrels"], k=10)
                    st = ep.stats()
                    row = {
                        "qid": q["qid"],
                        "hop": q["hop"],
                        "source": q["source"],
                        "num_passes": num_passes,
                        "recall": round(rm["recall"], 4),
                        "full_coverage": rm["full_coverage"],
                        "ndcg": round(rm["ndcg"], 4),
                        "em": exact_match(pred, q.get("answers") or []) if with_reader else 0.0,
                        "f1": round(token_f1(pred, q.get("answers") or []), 4) if with_reader else 0.0,
                        "search_calls": _count_search_calls(ep),
                        "agents": st["agents"],
                        "forks": st["forks"],
                        "tokens": st["tokens"],
                        "malformed": rew.malformed if rew else 0,
                        "calls": rew.calls if rew else 0,
                        "elapsed_s": st["elapsed_s"],
                        "infra_error": ep.infra_error,
                    }
                    _append_jsonl(out_jsonl, row)
                    done_rows.append(row)
                _update_global_status(
                    f"eval:{tag}",
                    {"done": len(done_rows), "total": len(questions), "num_passes": num_passes},
                )
                if with_reader and (i // batch_size) % 10 == 9:
                    log.info("eval %s progress: %d/%d", tag, len(done_rows), len(questions))
                    _sync_drive(sync_cmd)
        finally:
            rollouts.corpus_id = prev_corpus

    valid = [r for r in done_rows if r.get("infra_error") is None]
    summary = summarize_eval_rows(valid, resamples=2000 if not with_reader else 10000)
    summary["tag"] = tag
    summary["num_passes"] = num_passes
    summary["infra_failed"] = len(done_rows) - len(valid)
    summary["total_rows"] = len(done_rows)
    return summary


# =============================================================================
# Stage 3 & Stage 4: SFT Warm-Up + 100-Step GRPO RL per Arm
# =============================================================================


async def run_arm_sft_and_rl(
    *,
    arm_name: str,
    is_looped: bool,
    base_model: str,
    base_ckpt: Path,
    loop_config: LoopConfig,
    vllm: ManagedLoopedVLLM,
    rollouts: Rollouts,
    http: httpx.AsyncClient,
    search_url: str,
    proxy_url: str,
    max_rl_steps: int = 100,
    questions_per_step: int = 8,
    attempts_per_q: int = 4,
    eval_every: int = 20,
    save_every: int = 10,
    gate_lr: float = 2e-3,
    sft_gate_lr: float = 2e-3,
    sync_cmd: str | None = None,
) -> Path:
    arm_dir = EXP_ROOT / arm_name
    ckpt_root = arm_dir / "checkpoints"
    sft_done_path = arm_dir / "sft_done.json"
    cursor_path = arm_dir / "cursor.json"
    steps_path = arm_dir / "steps.jsonl"
    evals_path = arm_dir / "evals.jsonl"
    status_path = arm_dir / "status.json"
    clock_path = arm_dir / "clock.json"

    prev_clock = (_read_json(clock_path) or {}).get("seconds", 0.0)
    t_arm_start = time.time()

    def gpu_hours() -> float:
        return round((prev_clock + (time.time() - t_arm_start)) / 3600.0, 4)

    def save_clock() -> None:
        _write_json(clock_path, {"seconds": round(prev_clock + (time.time() - t_arm_start), 1), "updated": time.time()})

    dev_qs = _read_jsonl(DATA_DIR / "dev_select.jsonl")
    rl_pool_meta = _read_json(EXP_ROOT / "filter" / "rl_pool.json")
    assert rl_pool_meta is not None, "Stage 1 (filter-rl) must finish before RL"
    rl_pool = _read_jsonl(EXP_ROOT / "filter" / "rl_pool.jsonl")

    # Determine resume checkpoint: latest RL step -> post-SFT step 0000 -> base 0060
    latest_dir = ckpt_root / "latest"
    step0_dir = ckpt_root / "0000"
    cursor = _read_json(cursor_path) or {
        "arm": arm_name,
        "step": 0,
        "next_question_idx": 0,
        "used_qids": [],
        "skipped_qids": [],
        "pool_sha256": rl_pool_meta["pool_sha256"],
    }
    if latest_dir.exists() and (latest_dir / "adapter_model.safetensors").exists() and cursor["step"] > 0:
        init_ckpt = latest_dir
    elif sft_done_path.exists() and step0_dir.exists():
        init_ckpt = step0_dir
    else:
        init_ckpt = base_ckpt

    trainer = LoopedPyTorchTrainer(
        base_model=base_model,
        init_lora_dir=init_ckpt,
        loop_config=loop_config if is_looped else None,
        lora_lr=5e-6,
        gate_lr=gate_lr,
    )

    # --- Stage 3: SFT Warm-Up (skipped if already completed) ---
    if not sft_done_path.exists():
        log.info("[%s] starting Stage 3: 1-epoch SFT warm-up", arm_name)
        _update_global_status(f"sft:{arm_name}", {"arm": arm_name, "is_looped": is_looped})
        sft_rows = _read_jsonl(EXP_ROOT / "sft_data" / "verified_sft.jsonl")
        tokenized: list[TokenizedHistory] = []
        for r in sft_rows:
            th = tokenize_sft_conversation(trainer.tokenizer, r["messages"], r.get("tools"))
            if th is not None:
                tokenized.append(th)
        log.info("[%s] tokenized %d/%d verified SFT conversations", arm_name, len(tokenized), len(sft_rows))
        await vllm.sleep()
        sft_metrics = trainer.train_sft_epoch(
            tokenized,
            lora_lr=2e-5,
            gate_lr=sft_gate_lr,
            grad_accum=8,
            passes_schedule=(1, 2, 3) if is_looped else (1,),
        )
        trainer.save_checkpoint(step0_dir, save_optimizer=False, extra_meta={"arm": arm_name, "step": 0, "stage": "sft"})
        trainer.save_checkpoint(latest_dir, save_optimizer=False, extra_meta={"arm": arm_name, "step": 0, "stage": "sft"})
        sft_done = {
            "arm": arm_name,
            "is_looped": is_looped,
            "metrics": sft_metrics,
            "digests": _dir_digests(step0_dir),
            "gpu_hours": gpu_hours(),
        }
        _write_json(sft_done_path, sft_done)
        save_clock()
        _sync_drive(sync_cmd)
        log.info("[%s] SFT complete: %s", arm_name, sft_metrics)

    # --- Helper for dev_select checkpoint evaluation ---
    existing_eval_tags = {r["tag"] for r in _read_jsonl(evals_path)}

    async def maybe_dev_eval(step_num: int, ckpt_path: Path, passes_to_eval: tuple[int, ...]) -> None:
        for p in passes_to_eval:
            tag = f"step{step_num:04d}-p{p}"
            if tag in existing_eval_tags:
                continue
            out_file = arm_dir / "evals" / f"{tag}.jsonl"
            summary = await eval_checkpoint_slice(
                vllm=vllm,
                rollouts=rollouts,
                http=http,
                search_url=search_url,
                proxy_url=proxy_url,
                ckpt_dir=ckpt_path,
                lora_name=f"{arm_name}-s{step_num:04d}",
                questions=dev_qs,
                corpus_id="musique-v1",
                num_passes=p,
                out_jsonl=out_file,
                tag=tag,
                with_reader=False,
                batch_size=24,
            )
            row = {
                "tag": tag,
                "step": step_num,
                "num_passes": p,
                "recall": summary["overall"]["recall_at_10"]["mean"],
                "full_coverage": summary["overall"]["full_coverage"]["mean"],
                "ndcg": summary["overall"]["ndcg_at_10"]["mean"],
                "malformed_rate": summary["overall"]["malformed_rate"],
                "search_calls_mean": summary["overall"]["search_calls_mean"],
                "tokens_mean": summary["overall"]["tokens_mean"],
                "by_hop_recall": {h: v["recall_at_10"]["mean"] for h, v in summary["by_hop"].items()},
                "gpu_hours": gpu_hours(),
            }
            _append_jsonl(evals_path, row)
            existing_eval_tags.add(tag)
            log.info(
                "[%s] dev eval %s: recall=%.4f full_cov=%.4f malformed=%.4f by_hop=%s",
                arm_name,
                tag,
                row["recall"],
                row["full_coverage"],
                row["malformed_rate"],
                row["by_hop_recall"],
            )
        save_clock()
        _sync_drive(sync_cmd)

    # Step 0 (post-SFT) dev sanity check
    step0_passes = (1, 3) if is_looped else (1,)
    await maybe_dev_eval(0, step0_dir, step0_passes)

    # --- Stage 4: 100-Step GRPO RL Loop ---
    step = int(cursor["step"])
    q_idx = int(cursor["next_question_idx"])

    while step < max_rl_steps:
        if (arm_dir / "STOP").exists():
            log.info("[%s] STOP sentinel found at step %d", arm_name, step)
            break

        t_step = time.perf_counter()
        # Pick 8 questions from the ordered RL pool (advancing cursor cleanly)
        batch_qs = [rl_pool[(q_idx + i) % len(rl_pool)] for i in range(questions_per_step)]
        q_idx += questions_per_step

        # Assign static pass counts evenly across the 8 questions: for Arm 3 cycle (1, 2, 3)
        if is_looped:
            q_passes = [((step * questions_per_step + i) % 3) + 1 for i in range(questions_per_step)]
        else:
            q_passes = [1] * questions_per_step

        cur_ckpt = latest_dir if latest_dir.exists() else step0_dir
        await vllm.wake_up()
        await vllm.load_checkpoint(cur_ckpt, lora_name=f"{arm_name}-s{step:04d}", temperature=TRAIN_TEMP)

        # Group rollouts by pass count so we switch active_passes at most 3 times per step
        t_roll0 = time.perf_counter()
        episodes_by_q: dict[str, tuple[int, list[Episode]]] = {}
        for p_val in sorted(set(q_passes)):
            await vllm.set_passes(p_val)
            sub_qs = [q for q, p in zip(batch_qs, q_passes) if p == p_val]
            sub_groups = await asyncio.gather(
                *(
                    _score_episodes_for_question(
                        rollouts, f"loop-rl-{SESSION_TAG}/{arm_name}/s{step + 1:04d}/p{p_val}", q, attempts_per_q
                    )
                    for q in sub_qs
                )
            )
            for q, eps in zip(sub_qs, sub_groups):
                episodes_by_q[q["qid"]] = (p_val, eps)
        rollout_s = time.perf_counter() - t_roll0

        # Build trainable GRPO groups
        all_eps: list[Episode] = []
        grpo_groups: list[list[GRPOEpisodeInput]] = []
        flat_groups = 0
        infra_dropped = 0
        for q in batch_qs:
            p_val, eps = episodes_by_q[q["qid"]]
            all_eps.extend(eps)
            scored = [e for e in eps if e.reward is not None]
            infra_dropped += len(eps) - len(scored)
            if len(scored) < 2 or len({round(e.reward.reward, 9) for e in scored}) == 1:  # type: ignore[union-attr]
                flat_groups += 1
                continue
            grp_in: list[GRPOEpisodeInput] = []
            for e in scored:
                built = episode_histories(e.traces, e.root, e.coordinator)
                tok_hists = [
                    th
                    for h in built.histories
                    if (th := tokenize_history(trainer.tokenizer, h, max_seq_len=8192)) is not None
                ]
                if tok_hists:
                    grp_in.append(
                        GRPOEpisodeInput(
                            qid=e.qid,
                            attempt=e.attempt,
                            reward=e.reward.reward,  # type: ignore[union-attr]
                            num_passes=p_val,
                            histories=tok_hists,
                        )
                    )
            if len(grp_in) >= 2:
                grpo_groups.append(grp_in)
            else:
                flat_groups += 1

        # Sleep vLLM -> run PyTorch GRPO update on full GPU
        train_metrics: dict[str, Any] = {}
        if grpo_groups:
            await vllm.sleep()
            train_metrics = trainer.train_grpo_step(grpo_groups)
            step += 1
            cursor["used_qids"].extend(q["qid"] for q in batch_qs)
            trainer.save_checkpoint(
                latest_dir,
                save_optimizer=True,
                extra_meta={"arm": arm_name, "step": step, "next_question_idx": q_idx},
            )
            if step % save_every == 0 or step == max_rl_steps:
                step_ckpt = ckpt_root / f"{step:04d}"
                trainer.save_checkpoint(
                    step_ckpt,
                    save_optimizer=False,
                    extra_meta={
                        "arm": arm_name,
                        "step": step,
                        "next_question_idx": q_idx,
                        "digests": _dir_digests(latest_dir),
                    },
                )
        else:
            log.warning("[%s] all %d groups flat after step %d; advancing cursor", arm_name, len(batch_qs), step)
            cursor["skipped_qids"].extend(q["qid"] for q in batch_qs)

        cursor["step"] = step
        cursor["next_question_idx"] = q_idx
        _write_json(cursor_path, cursor)
        save_clock()

        ok_eps = [e for e in all_eps if e.reward is not None]
        stats_list = [e.stats() for e in ok_eps]
        step_row = {
            "step": step,
            "next_question_idx": q_idx,
            "qids": [q["qid"] for q in batch_qs],
            "passes": q_passes,
            "reward": round(mean(e.reward.reward for e in ok_eps), 4) if ok_eps else None,  # type: ignore[union-attr]
            "recall": round(mean(e.reward.recall for e in ok_eps), 4) if ok_eps else None,  # type: ignore[union-attr]
            "ndcg": round(mean(e.reward.ndcg for e in ok_eps), 4) if ok_eps else None,  # type: ignore[union-attr]
            "malformed_rate": round(
                sum(e.reward.malformed for e in ok_eps) / max(1, sum(e.reward.calls for e in ok_eps)), 4  # type: ignore[union-attr]
            ),
            "agents_mean": round(mean(s["agents"] for s in stats_list), 3) if stats_list else None,
            "forks_mean": round(mean(s["forks"] for s in stats_list), 3) if stats_list else None,
            "tokens_mean": round(mean(s["tokens"] for s in stats_list), 1) if stats_list else None,
            "groups_trainable": len(grpo_groups),
            "flat_groups": flat_groups,
            "infra_dropped": infra_dropped,
            "rollout_s": round(rollout_s, 1),
            "step_s": round(time.perf_counter() - t_step, 1),
            "gpu_hours": gpu_hours(),
            "train": train_metrics,
        }
        _append_jsonl(steps_path, step_row)
        _write_json(
            status_path,
            {
                "arm": arm_name,
                "is_looped": is_looped,
                "step": step,
                "max_steps": max_rl_steps,
                "next_question_idx": q_idx,
                "gpu_hours": gpu_hours(),
                "last_step": step_row,
                "finished": step >= max_rl_steps,
                "updated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            },
        )
        _update_global_status(
            f"rl:{arm_name}",
            {
                "arm": arm_name,
                "step": step,
                "max_steps": max_rl_steps,
                "recall": step_row["recall"],
                "g_out": train_metrics.get("g_out_mean"),
                "gpu_hours": gpu_hours(),
            },
        )
        log.info(
            "[%s] step %d/%d | recall=%s reward=%s groups=%d/%d rollout=%.1fs train=%.1fs g_out=%s",
            arm_name,
            step,
            max_rl_steps,
            step_row["recall"],
            step_row["reward"],
            len(grpo_groups),
            len(batch_qs),
            rollout_s,
            train_metrics.get("elapsed_s", 0.0),
            train_metrics.get("g_out_mean"),
        )

        # Periodic dev_select eval (every 20 steps: p1 & p3 for Arm 3; plus p2 at step 100!)
        if step > 0 and (step % eval_every == 0 or step == max_rl_steps):
            eval_ckpt = ckpt_root / f"{step:04d}" if (ckpt_root / f"{step:04d}").exists() else latest_dir
            if is_looped:
                eval_passes = (1, 2, 3) if step == max_rl_steps else (1, 3)
            else:
                eval_passes = (1,)
            await maybe_dev_eval(step, eval_ckpt, eval_passes)
        else:
            _sync_drive(sync_cmd)

    # Pick best dev checkpoint (for Arm 3, best across step 20..100 on pass 3; also ensure pass 1/2/3 scored on best)
    eval_rows = _read_jsonl(evals_path)
    target_pass = 3 if is_looped else 1
    candidates = [r for r in eval_rows if r["num_passes"] == target_pass and r["step"] > 0]
    best = max(candidates, key=lambda r: (r["recall"], r["full_coverage"], r["step"])) if candidates else {"step": max_rl_steps, "recall": 0.0}
    best_step = int(best["step"])
    best_ckpt = ckpt_root / f"{best_step:04d}" if (ckpt_root / f"{best_step:04d}").exists() else latest_dir
    if is_looped:
        await maybe_dev_eval(best_step, best_ckpt, (1, 2, 3))

    _write_json(
        arm_dir / "best_checkpoint.json",
        {
            "arm": arm_name,
            "best_step": best_step,
            "best_dev_recall": best["recall"],
            "ckpt_dir": str(best_ckpt),
            "digests": _dir_digests(best_ckpt),
        },
    )
    del trainer
    import gc as _gc
    import torch as _torch

    _gc.collect()
    if _torch.cuda.is_available():
        _torch.cuda.empty_cache()
    _sync_drive(sync_cmd)
    return best_ckpt


# =============================================================================
# Stage 5: Reserved Final Evaluation (MuSiQue 2,061 Qs + 2Wiki 123 Qs)
# =============================================================================


async def run_final_eval(
    *,
    vllm: ManagedLoopedVLLM,
    rollouts: Rollouts,
    http: httpx.AsyncClient,
    search_url: str,
    proxy_url: str,
    base_ckpt: Path,
    arm3_name: str = "arm3-loop",
    sync_cmd: str | None = None,
) -> dict[str, Any]:
    eval_dir = EXP_ROOT / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    musique_qs = _read_jsonl(DATA_DIR / "eval_reserved.jsonl")
    twiki_qs = _read_jsonl(DATA_DIR / "2wiki_eval.jsonl")

    arm2_best_info = _read_json(EXP_ROOT / "arm2-noloop" / "best_checkpoint.json")
    arm3_best_info = _read_json(EXP_ROOT / arm3_name / "best_checkpoint.json")
    assert arm2_best_info and arm3_best_info, f"Both Arm 2 and {arm3_name} must complete before final eval"
    arm2_ckpt = Path(arm2_best_info["ckpt_dir"])
    arm3_ckpt = Path(arm3_best_info["ckpt_dir"])

    # Check if wiki18-v1 is served by search-svc for secondary 2Wiki check
    has_wiki18 = False
    try:
        r = await http.get(f"{search_url}/corpora")
        if r.status_code == 200 and "wiki18-v1" in r.text:
            has_wiki18 = True
    except httpx.HTTPError:
        pass

    conditions: list[tuple[str, Path, int]] = [
        ("arm1_base0060_p1", base_ckpt, 1),
        ("arm2_noloop_p1", arm2_ckpt, 1),
        ("arm3_loop_p1", arm3_ckpt, 1),
        ("arm3_loop_p2", arm3_ckpt, 2),
        ("arm3_loop_p3", arm3_ckpt, 3),
    ]

    musique_summaries: dict[str, Any] = {}
    twiki_summaries: dict[str, Any] = {}
    musique_rows_by_cond: dict[str, list[dict[str, Any]]] = {}

    for tag, ckpt, passes in conditions:
        out_m = eval_dir / f"musique_{tag}.jsonl"
        musique_summaries[tag] = await eval_checkpoint_slice(
            vllm=vllm,
            rollouts=rollouts,
            http=http,
            search_url=search_url,
            proxy_url=proxy_url,
            ckpt_dir=ckpt,
            lora_name=f"eval-{tag}",
            questions=musique_qs,
            corpus_id="musique-v1",
            num_passes=passes,
            out_jsonl=out_m,
            tag=f"musique_{tag}",
            with_reader=True,
            batch_size=32,
            sync_cmd=sync_cmd,
        )
        musique_rows_by_cond[tag] = [r for r in _read_jsonl(out_m) if r.get("infra_error") is None]
        _sync_drive(sync_cmd)

        if has_wiki18 and twiki_qs:
            out_w = eval_dir / f"2wiki_{tag}.jsonl"
            twiki_summaries[tag] = await eval_checkpoint_slice(
                vllm=vllm,
                rollouts=rollouts,
                http=http,
                search_url=search_url,
                proxy_url=proxy_url,
                ckpt_dir=ckpt,
                lora_name=f"eval-{tag}",
                questions=twiki_qs,
                corpus_id="wiki18-v1",
                num_passes=passes,
                out_jsonl=out_w,
                tag=f"2wiki_{tag}",
                with_reader=True,
                batch_size=32,
                sync_cmd=sync_cmd,
            )
            _sync_drive(sync_cmd)

    # Paired bootstrap comparisons on MuSiQue (overall + per-hop)
    def _pair(a_tag: str, b_tag: str) -> dict[str, Any]:
        ra = musique_rows_by_cond[a_tag]
        rb = musique_rows_by_cond[b_tag]
        out: dict[str, Any] = {
            "overall_recall": paired_bootstrap_diff({r["qid"]: r["recall"] for r in ra}, {r["qid"]: r["recall"] for r in rb}),
            "overall_full_cov": paired_bootstrap_diff(
                {r["qid"]: r["full_coverage"] for r in ra}, {r["qid"]: r["full_coverage"] for r in rb}
            ),
            "overall_em": paired_bootstrap_diff({r["qid"]: r["em"] for r in ra}, {r["qid"]: r["em"] for r in rb}),
            "by_hop_recall": {},
        }
        for h in ("2hop", "3hop", "4hop"):
            out["by_hop_recall"][h] = paired_bootstrap_diff(
                {r["qid"]: r["recall"] for r in ra if r["hop"] == h},
                {r["qid"]: r["recall"] for r in rb if r["hop"] == h},
            )
        return out

    comparisons = {
        "arm3_p3_vs_arm2_p1": _pair("arm3_loop_p3", "arm2_noloop_p1"),
        "arm3_p2_vs_arm2_p1": _pair("arm3_loop_p2", "arm2_noloop_p1"),
        "arm3_p3_vs_arm1_base": _pair("arm3_loop_p3", "arm1_base0060_p1"),
        "arm2_p1_vs_arm1_base": _pair("arm2_noloop_p1", "arm1_base0060_p1"),
        "arm3_p3_vs_arm3_p1": _pair("arm3_loop_p3", "arm3_loop_p1"),
        "arm3_p2_vs_arm3_p1": _pair("arm3_loop_p2", "arm3_loop_p1"),
        "arm3_p3_vs_arm3_p2": _pair("arm3_loop_p3", "arm3_loop_p2"),
    }

    report = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "arm2_best_step": arm2_best_info["best_step"],
        "arm3_name": arm3_name,
        "arm3_best_step": arm3_best_info["best_step"],
        "musique_reserved": musique_summaries,
        "2wiki_reserved": twiki_summaries,
        "paired_comparisons": comparisons,
    }
    _write_json(eval_dir / "final_report.json", report)
    _update_global_status("completed", {"report": str(eval_dir / "final_report.json")})
    _sync_drive(sync_cmd)
    return report


async def run_pipeline(args: argparse.Namespace) -> None:
    loop_cfg = LoopConfig(
        core_start=args.core_start,
        core_end=args.core_end,
        num_passes=3,
        gate_rank=args.gate_rank,
        in_gate_init_bias=args.in_gate_init_bias,
        out_gate_init_bias=args.out_gate_init_bias,
    )
    search_url = args.search_url.rstrip("/")
    gateway_url = args.gateway_url.rstrip("/")
    proxy_url = f"http://127.0.0.1:{args.proxy_port}/v1"

    await _wait_http(f"{search_url}/healthz", "search-svc")

    # Only stages that run >1 pass need LoopedQwen3ForCausalLM (76 KV slots + eager mode for
    # dynamic collective_rpc pass switching). Pure pass-1 stages run standard 36-layer Qwen3
    # with CUDA graphs enabled (2.1x KV cache capacity + ~3x decode speedup).
    needs_looped_vllm = args.stage in ("all", "arm3", "eval")
    vllm = ManagedLoopedVLLM(
        base_model=args.base_model,
        loop_config=loop_cfg if needs_looped_vllm else None,
        vllm_python=args.vllm_python,
        vllm_port=args.vllm_port,
        proxy_port=args.proxy_port,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=needs_looped_vllm,
        log_path=REPO_ROOT / "logs" / "trackb" / "vllm_looped.log",
        pythonpath=str(REPO_ROOT / "training" / "src"),
    )
    rollouts = Rollouts(
        gateway_url,
        search_url,
        proxy_url,
        "tb-policy",
        "musique-v1",
        coordinator_temperature=TRAIN_TEMP,
        concurrency=args.concurrency,
    )
    http = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))

    try:
        await vllm.start(initial_ckpt_dir=args.base_ckpt, lora_name="base0060")
        await _wait_http(f"{gateway_url}/readyz", "gateway")
        stage = args.stage
        if stage in ("all", "filter-rl"):
            await run_filter_rl(
                vllm=vllm,
                rollouts=rollouts,
                base_ckpt=args.base_ckpt,
                target_size=args.rl_pool_size,
                attempts=args.filter_attempts,
                concurrency=args.concurrency,
                sync_cmd=args.sync_cmd,
            )
        if stage in ("all", "gen-sft"):
            await run_gen_sft(
                vllm=vllm,
                rollouts=rollouts,
                base_ckpt=args.base_ckpt,
                concurrency=args.concurrency,
                sync_cmd=args.sync_cmd,
            )
        if stage in ("all", "arm2"):
            await run_arm_sft_and_rl(
                arm_name="arm2-noloop",
                is_looped=False,
                base_model=args.base_model,
                base_ckpt=args.base_ckpt,
                loop_config=loop_cfg,
                vllm=vllm,
                rollouts=rollouts,
                http=http,
                search_url=search_url,
                proxy_url=proxy_url,
                max_rl_steps=args.max_steps,
                sync_cmd=args.sync_cmd,
            )
        if stage in ("all", "arm3"):
            await run_arm_sft_and_rl(
                arm_name=args.arm3_name,
                is_looped=True,
                base_model=args.base_model,
                base_ckpt=args.base_ckpt,
                loop_config=loop_cfg,
                vllm=vllm,
                rollouts=rollouts,
                http=http,
                search_url=search_url,
                proxy_url=proxy_url,
                max_rl_steps=args.max_steps,
                gate_lr=args.gate_lr,
                sft_gate_lr=args.sft_gate_lr,
                sync_cmd=args.sync_cmd,
            )
        if stage in ("all", "eval"):
            await run_final_eval(
                vllm=vllm,
                rollouts=rollouts,
                http=http,
                search_url=search_url,
                proxy_url=proxy_url,
                base_ckpt=args.base_ckpt,
                arm3_name=args.arm3_name,
                sync_cmd=args.sync_cmd,
            )
    finally:
        await http.aclose()
        await rollouts.aclose()
        await vllm.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable Looped Qwen3 MuSiQue pipeline.")
    parser.add_argument("--stage", choices=("all", "filter-rl", "gen-sft", "arm2", "arm3", "eval"), default="all")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--vllm-python", default=None)
    parser.add_argument("--vllm-port", type=int, default=8301)
    parser.add_argument("--proxy-port", type=int, default=8300)
    parser.add_argument("--search-url", default="http://127.0.0.1:8100")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8200")
    parser.add_argument("--core-start", type=int, default=8)
    parser.add_argument("--core-end", type=int, default=27)
    parser.add_argument("--gate-rank", type=int, default=128)
    parser.add_argument("--arm3-name", default="arm3-loop", help="Run directory name for Arm 3 (e.g. arm3-loop-v2)")
    parser.add_argument("--in-gate-init-bias", type=float, default=0.0)
    parser.add_argument("--out-gate-init-bias", type=float, default=-3.0)
    parser.add_argument("--gate-lr", type=float, default=2e-3, help="RL AdamW learning rate for LoopGate params")
    parser.add_argument("--sft-gate-lr", type=float, default=2e-3, help="SFT AdamW learning rate for LoopGate params")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--rl-pool-size", type=int, default=1200)
    parser.add_argument("--filter-attempts", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--gpu-mem-util", type=float, default=0.82)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--sync-cmd", default=None, help="Shell command run after each step/stage to sync to Drive")
    args = parser.parse_args(argv)
    asyncio.run(run_pipeline(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
