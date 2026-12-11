"""Evaluation metrics and paired bootstrap confidence intervals for multi-hop AgenticSearch.

Computes:
  - Recall@10
  - Complete supporting-evidence coverage (1.0 iff all gold passages are retrieved in top-10)
  - nDCG@10
  - Normalized Exact Match (EM) and token-level F1 (standard SQuAD / MuSiQue normalization)
  - Paired percentile bootstrap 95% confidence intervals stratified by hop count (2hop/3hop/4hop)
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from typing import Any


def normalize_answer(text: str) -> str:
    """Standard SQuAD / MuSiQue / 2Wiki answer normalization."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold_answers: list[str]) -> float:
    if not gold_answers:
        return 0.0
    pred = normalize_answer(prediction)
    return 1.0 if any(pred == normalize_answer(g) for g in gold_answers) else 0.0


def token_f1(prediction: str, gold_answers: list[str]) -> float:
    if not gold_answers:
        return 0.0
    pred_toks = normalize_answer(prediction).split()
    best = 0.0
    for gold in gold_answers:
        gold_toks = normalize_answer(gold).split()
        if not pred_toks and not gold_toks:
            return 1.0
        if not pred_toks or not gold_toks:
            continue
        common = Counter(pred_toks) & Counter(gold_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / len(pred_toks)
        rec = n_same / len(gold_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def retrieval_metrics(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> dict[str, float]:
    gold = {d for d, r in qrels.items() if r > 0}
    if not gold:
        return {"recall": 0.0, "full_coverage": 0.0, "ndcg": 0.0}
    seen: list[str] = []
    for d in ranked_ids:
        if d not in seen:
            seen.append(d)
        if len(seen) >= k:
            break
    hits = sum(1 for d in seen if d in gold)
    recall = hits / len(gold)
    full_cov = 1.0 if hits == len(gold) else 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(seen) if d in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return {"recall": recall, "full_coverage": full_cov, "ndcg": ndcg}


def bootstrap_ci(
    values: list[float],
    *,
    resamples: int = 10000,
    seed: int = 20261201,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean_val = sum(values) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4), "n": 1}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return {"mean": round(mean_val, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": n}


def paired_bootstrap_diff(
    a_by_qid: dict[str, float],
    b_by_qid: dict[str, float],
    *,
    resamples: int = 10000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Paired bootstrap CI for ``a - b`` on common sorted QIDs."""
    common = sorted(set(a_by_qid) & set(b_by_qid))
    diffs = [a_by_qid[q] - b_by_qid[q] for q in common]
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = len(diffs) - wins - losses
    ci = bootstrap_ci(diffs, resamples=resamples, seed=seed)
    return {
        "delta": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n": len(common),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def summarize_eval_rows(rows: list[dict[str, Any]], *, resamples: int = 10000) -> dict[str, Any]:
    """Aggregate overall and hop-stratified (2hop/3hop/4hop) metrics with 95% CIs."""

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        latencies = sorted(float(r.get("elapsed_s", 0.0)) for r in sub)
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
        return {
            "n": len(sub),
            "recall_at_10": bootstrap_ci([float(r["recall"]) for r in sub], resamples=resamples),
            "full_coverage": bootstrap_ci([float(r["full_coverage"]) for r in sub], resamples=resamples),
            "ndcg_at_10": bootstrap_ci([float(r["ndcg"]) for r in sub], resamples=resamples),
            "answer_em": bootstrap_ci([float(r.get("em", 0.0)) for r in sub], resamples=resamples),
            "answer_f1": bootstrap_ci([float(r.get("f1", 0.0)) for r in sub], resamples=resamples),
            "search_calls_mean": round(sum(float(r.get("search_calls", 0.0)) for r in sub) / len(sub), 3),
            "agents_mean": round(sum(float(r.get("agents", 0.0)) for r in sub) / len(sub), 3),
            "forks_mean": round(sum(float(r.get("forks", 0.0)) for r in sub) / len(sub), 3),
            "tokens_mean": round(sum(float(r.get("tokens", 0.0)) for r in sub) / len(sub), 1),
            "malformed_rate": round(
                sum(float(r.get("malformed", 0.0)) for r in sub) / max(1.0, sum(float(r.get("calls", 0.0)) for r in sub)),
                4,
            ),
            "latency_p50_s": round(p50, 2),
            "latency_p95_s": round(p95, 2),
        }

    hops = sorted({str(r.get("hop", "unknown")) for r in rows})
    return {
        "overall": _agg(rows),
        "by_hop": {h: _agg([r for r in rows if str(r.get("hop")) == h]) for h in hops},
    }
