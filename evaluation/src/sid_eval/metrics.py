"""Frozen evaluator.

T-Search protocol for Recall@k: truncate the (chunk-level) ranking to k, map each chunk to its
document, de-duplicate, then compute recall against the qrels. A query with no output scores zero.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np


def dedup(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def recall_at(ranked_docs: Sequence[str], qrels: dict[str, int], k: int) -> float:
    relevant = {d for d, r in qrels.items() if r > 0}
    if not relevant:
        raise ValueError("query has no relevant documents")
    return len(set(dedup(ranked_docs[:k])) & relevant) / len(relevant)


def ndcg_at(ranked_docs: Sequence[str], qrels: dict[str, int], k: int) -> float:
    """Linear-gain nDCG with log2(rank + 1) discount, matching trec_eval's ndcg_cut."""
    dcg = sum(qrels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(dedup(ranked_docs[:k])))
    ideal = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def set_recall(docs: Iterable[str], qrels: dict[str, int]) -> float:
    relevant = {d for d, r in qrels.items() if r > 0}
    return len(set(docs) & relevant) / len(relevant)


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, seed: int = 0
) -> dict[str, float | int]:
    """Mean of per-query (a - b) with a percentile 95% CI over resampled queries."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("paired samples must be non-empty and equal length")
    diff = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    means = diff[idx].mean(axis=1)
    return {
        "n": int(diff.size),
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "diff": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p_le_zero": float((means <= 0).mean()),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "resamples": n_resamples,
        "seed": seed,
    }
