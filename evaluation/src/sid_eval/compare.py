"""Compare runs on their common queries: ``sid-eval compare BASE OTHER [...]``.

Each spec is ``experiment:variant``. Every later spec is compared with the first by a paired
bootstrap. Rows still waiting for an infrastructure retry are left out rather than scored as zero.
"""

from __future__ import annotations

import json
from typing import Any

from .datasets import load_dataset
from .metrics import paired_bootstrap
from .report import SEED, _fmt
from .runner import experiment_dir, needs_retry, read_results
from .scoring import registry_ids, score_query

KEYS = ("recall@10", "ndcg@10")


def _scores(spec: str) -> tuple[str, dict[str, dict[str, Any]]]:
    experiment, _, variant = spec.rpartition(":")
    if not experiment or not variant:
        raise SystemExit(f"{spec!r}: expected experiment:variant")
    meta = json.loads((experiment_dir(experiment) / "experiment.json").read_text())
    rows = read_results(experiment_dir(experiment) / variant / "results.jsonl")
    if not rows:
        raise SystemExit(f"{spec}: no results")
    ds = load_dataset(meta["dataset"])
    registry = registry_ids(ds.corpus_id)
    return meta["dataset"], {q: score_query(q, r, ds, registry) for q, r in rows.items() if not needs_retry(r)}


def _cost_mean(rows: list[dict[str, Any]], key: str) -> str:
    if key == "tokens":
        vals = [r["prompt_tokens"] + (r.get("completion_tokens") or 0) for r in rows if r.get("prompt_tokens") is not None]
    else:
        vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return "–"
    m = sum(vals) / len(vals)
    return f"{m:,.0f}" if m >= 100 else f"{m:.2f}"


def build_compare(specs: list[str], seed: int = SEED) -> str:
    if len(specs) < 2:
        raise SystemExit("compare needs at least two experiment:variant specs")
    loaded = [_scores(s) for s in specs]
    if len({dataset for dataset, _ in loaded}) > 1:
        raise SystemExit("all specs must use the same dataset")
    scores = [s for _, s in loaded]
    common = sorted(set.intersection(*(set(s) for s in scores)), key=lambda q: (len(q), q))
    if not common:
        raise SystemExit("no queries in common")

    lines = [f"# Compare on {len(common)} common queries", "", "Cells are Recall@10 / nDCG@10.", ""]
    lines += ["| Query | " + " | ".join(specs) + " |", "|---" * (len(specs) + 1) + "|"]
    for q in common:
        cells = [f"{_fmt(s[q]['recall@10'], 2)} / {_fmt(s[q]['ndcg@10'], 2)}" for s in scores]
        lines.append(f"| {q} | " + " | ".join(cells) + " |")
    means = [
        " / ".join(_fmt(sum(s[q][k] for q in common) / len(common)) for k in KEYS) for s in scores
    ]
    lines.append("| **mean** | " + " | ".join(f"**{m}**" for m in means) + " |")

    lines += ["", "Cost on the common queries (means per query; tokens are worker prompt + completion):", ""]
    lines += ["| Spec | Agents | Model calls | Tokens | Messages |", "|---|---|---|---|---|"]
    for spec, s in zip(specs, scores):
        cells = [_cost_mean([s[q] for q in common], key) for key in ("n_agents", "model_calls", "tokens", "messages_sent")]
        lines.append(f"| {spec} | " + " | ".join(cells) + " |")

    lines += ["", f"Paired bootstrap against `{specs[0]}` (95% CI of the mean difference, seed {seed}):", ""]
    lines += ["| Spec | Metric | Diff | 95% CI | Wins / losses |", "|---|---|---|---|---|"]
    for spec, s in zip(specs[1:], scores[1:]):
        for k in KEYS:
            b = paired_bootstrap([s[q][k] for q in common], [scores[0][q][k] for q in common], seed=seed)
            lines.append(
                f"| {spec} | {k} | {b['diff']:+.3f} | [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] "
                f"| {b['wins']} / {b['losses']} |"
            )
    return "\n".join(lines) + "\n"
