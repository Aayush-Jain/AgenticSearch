"""Experiment report: metric table, paired bootstrap comparisons, efficiency and reliability."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .datasets import load_dataset
from .metrics import paired_bootstrap
from .runner import ALL_VARIANTS, experiment_dir
from .scoring import score_variant

COMPARISONS = [
    ("B", "A"), ("C", "B"), ("D1", "C-matched"), ("D1", "C"), ("D2", "C"), ("D2", "D1"),
    ("D2-deep", "D1"), ("D2-deep", "D2"), ("D2-deep", "B"), ("D2-deep", "C"), ("D2-deep", "C-matched"),
    ("E-C", "C"), ("E-D1", "D1"), ("F", "C"), ("F-tree", "F"), ("F-ss", "F"), ("F-ss-tree", "F-ss"),
]  # fmt: skip
QUALITY_KEYS = ("recall@10", "ndcg@10", "recall@20", "gold_recall@10", "trajectory_recall")
SEED = 20261119


def _mean_over(rows: dict[str, dict[str, Any]], qids: list[str], key: str) -> float | None:
    vals = [rows[q][key] for q in qids if rows[q].get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _per_query(vdir: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in (vdir / "per_query.jsonl").read_text().splitlines()]
    return {r["query_id"]: r for r in rows}


def _fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _sec(ms: float | None) -> str:
    return "–" if ms is None else f"{ms / 1000:.0f}s"


def build_report(experiment_id: str) -> Path:
    exp_dir = experiment_dir(experiment_id)
    spec = json.loads((exp_dir / "experiment.json").read_text())
    ds = load_dataset(spec["dataset"])
    matched = sorted(p.parent.name for p in exp_dir.glob("C-matched:*/results.jsonl"))
    variants = [v for v in [*ALL_VARIANTS, *matched] if (exp_dir / v / "results.jsonl").exists()]
    metrics = {v: score_variant(experiment_id, v, ds, spec["slice"]) for v in variants}
    per_query = {v: _per_query(exp_dir / v) for v in variants}

    comparisons = []
    pairs = COMPARISONS + [(m.removeprefix("C-matched:"), m) for m in matched]
    for a, b in pairs:
        if a in metrics and b in metrics:
            qids = sorted(q for q in per_query[a] if per_query[a][q]["present"] and per_query[b][q]["present"])
            if qids:
                stats = paired_bootstrap(
                    [per_query[a][q]["recall@10"] for q in qids],
                    [per_query[b][q]["recall@10"] for q in qids],
                    seed=SEED,
                )
                comparisons.append({"a": a, "b": b, "metric": "recall@10", **stats})
    common = sorted(set.intersection(*({q for q, r in per_query[v].items() if r["present"]} for v in variants)))
    common_means = {
        v: {k: _mean_over(per_query[v], common, k) for k in QUALITY_KEYS} for v in variants
    }
    summary = {
        "experiment": spec,
        "metrics": metrics,
        "common_queries": common,
        "common_means": common_means,
        "comparisons": comparisons,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    n_slice = len(next(iter(per_query.values())))
    lines = [
        f"# {experiment_id}",
        "",
        f"Dataset `{spec['dataset']}`, slice `{spec['slice']}` ({n_slice} queries, "
        f"sha `{spec['slice_sha256'][:12]}`), profile `{spec['profile']}`, max_agents {spec['max_agents']}, "
        f"deadline {spec['deadline_s'] or 'none'}.",
        "",
        f"## Retrieval quality (the {len(common)} queries completed by every variant)",
        "",
        "| Variant | Recall@10 | nDCG@10 | Recall@20 | Gold R@10 | Trajectory recall | Ran | Invalid IDs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v, m in metrics.items():
        c = common_means[v]
        lines.append(
            f"| {v} | {_fmt(c['recall@10'])} | {_fmt(c['ndcg@10'])} | {_fmt(c['recall@20'])} | "
            f"{_fmt(c['gold_recall@10'])} | {_fmt(c['trajectory_recall'])} | {m['n_present']}/{m['n_queries']} | "
            f"{m['invalid_ids']} |"
        )
    lines += [
        "",
        "Recall@10 follows the T-Search protocol (truncate to 10, map to document, dedup). Runs that failed "
        "score zero. Recall@20 is shown only where the ranking is at least 20 deep.",
        "",
        "## Paired comparisons (Recall@10, bootstrap 95% CI, 10k resamples)",
        "",
        "| Comparison | n | Mean A | Mean B | Δ | 95% CI | W/L |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['a']} vs {c['b']} | {c['n']} | {c['mean_a']:.3f} | {c['mean_b']:.3f} | {c['diff']:+.3f} | "
            f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['wins']}/{c['losses']} |"
        )
    graph = {v: m for v, m in metrics.items() if "workers" in m}
    if graph:
        lines += [
            "",
            "## Efficiency (means per query)",
            "",
            "Wall time is per query, end to end. Worker, queue, model and search times, model calls and tokens are "
            "summed over the query's agents.",
            "",
            "| Variant | Wall p50 | Wall p95 | Agents | Σ worker | Σ queue | Σ model | Σ search | Model calls | "
            "Prompt tok | Cached | Completion tok | Coord tok | R@10 / 1M tok |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for v, m in graph.items():
            lines.append(
                f"| {v} | {_sec(m['elapsed_ms_p50'])} | {_sec(m['elapsed_ms_p95'])} | {_fmt(m['mean_n_agents'], 2)} | "
                f"{_sec(m['mean_worker_elapsed_ms'])} | {_sec(m['mean_queue_ms'])} | {_sec(m['mean_model_ms'])} | "
                f"{_sec(m['mean_search_ms'])} | {_fmt(m['mean_model_calls'], 1)} | {_fmt(m['mean_prompt_tokens'], 0)} | "
                f"{_fmt(m['prefix_cache_rate'], 2)} | {_fmt(m['mean_completion_tokens'], 0)} | "
                f"{_fmt(m['mean_coordinator_tokens'], 0)} | {_fmt(m['recall@10_per_1m_tokens'], 2)} |"
            )
        lines += [
            "",
            "## Reliability",
            "",
            "| Variant | Run status | Finalized workers | Plan fallback | Follow-up rate | Agent counts | Terminations |",
            "|---|---|---|---|---|---|---|",
        ]
        for v, m in graph.items():
            lines.append(
                f"| {v} | {m['status']} | {_fmt(m['finalized_rate'], 2)} | {_fmt(m['plan_fallback_rate'], 2)} | "
                f"{_fmt(m['followup_rate'], 2)} | {m['agent_count_hist']} | {m['termination_hist']} |"
            )
    teams = {v: m for v, m in metrics.items() if m.get("team_rows")}
    if teams:
        lines += [
            "",
            "## Collaboration and spawning (means per query)",
            "",
            "Delivered: share of intended (message, recipient) pairs that reached the recipient. Lag: recipient turns "
            "between commit and delivery. Uptake: deliveries after which the recipient searched new terms from the "
            "message. Useful: delivered messages naming a relevant document. Child-only: fused top-10 documents "
            "found only by spawned agents (relevant ones in brackets).",
            "",
            "| Variant | Messages | Delivered | Lag | Uptake | Useful | Dup queries | Overlap | Team docs | Spawns | "
            "Refused | Child-only | Abstain | Violations | Stops |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for v, m in teams.items():
            lines.append(
                f"| {v} | {_fmt(m['mean_messages_sent'], 1)} | {_fmt(m['mean_delivered_rate'], 2)} | "
                f"{_fmt(m['mean_delivery_lag_turns'], 1)} | {_fmt(m['mean_uptake_rate'], 2)} | "
                f"{_fmt(m['mean_useful_messages'], 1)} | {_fmt(m['mean_dup_query_rate'], 2)} | "
                f"{_fmt(m['mean_pairwise_overlap'], 2)} | {_fmt(m['mean_team_unique_docs'], 0)} | "
                f"{_fmt(m['mean_spawns'], 2)} | {_fmt(m['mean_spawn_refusals'], 2)} | "
                f"{_fmt(m['mean_child_unique_top10'], 1)} ({_fmt(m['mean_child_unique_relevant_top10'], 1)}) | "
                f"{_fmt(m['mean_abstentions'], 2)} | {m['admission_violations']} | {m['team_stop']} |"
            )
        leads = {v: m for v, m in teams.items() if m.get("mean_recall@10_lead") is not None}
        if leads:
            lines += [
                "",
                "Lead-only recall: the documents the root's final answer cites, without the padding from its "
                "children that the team ranking (recall@10 above) adds.",
                "",
                "| Variant | R@10 team | R@10 lead only | Docs cited by lead |",
                "|---|---|---|---|",
            ]
            lines += [
                f"| {v} | {_fmt(m['recall@10'])} | {_fmt(m['mean_recall@10_lead'])} | {_fmt(m['mean_lead_cited'], 1)} |"
                for v, m in leads.items()
            ]
    if "A" in metrics:
        lines += ["", f"BM25 (A) wall p50 {_fmt(metrics['A']['elapsed_ms_p50'], 0)} ms."]
    path = exp_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    try:
        from .research import write_record

        write_record(experiment_id)
    except Exception as exc:  # the research record must never fail a run or its report
        logging.getLogger("sid_eval").warning("research record for %s not written: %s", experiment_id, exc)
    return path
