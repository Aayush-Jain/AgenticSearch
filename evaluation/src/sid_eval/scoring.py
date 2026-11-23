"""Scores one variant's results.jsonl into per_query.jsonl, metrics.json and TREC runs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from .datasets import REPO_ROOT, Dataset
from .metrics import ndcg_at, percentile, recall_at, set_recall
from .runner import experiment_dir, read_results
from .slices import load_slice
from .team_metrics import aggregate_team, team_metrics


def registry_ids(corpus_id: str) -> set[str]:
    spec = yaml.safe_load((REPO_ROOT / "configs" / "corpora.yaml").read_text())["corpora"][corpus_id]
    with (REPO_ROOT / spec["registry"]).open(encoding="utf-8") as f:
        return {line.split("\t", 1)[0] for line in f if line.strip()}


def _ranking(row: dict[str, Any] | None) -> list[tuple[str, float]]:
    if row is None or row.get("exception"):
        return []
    if row.get("agent") == "external":
        return [(d, 1.0 / i) for i, d in enumerate(row["doc_ids"], 1)]
    if row["variant"] == "A":
        return [(r["doc_id"], r["score"]) for r in row["ranked"]]
    return [(f["doc_id"], f["score"]) for f in row["fused"]]


def score_query(qid: str, row: dict[str, Any] | None, ds: Dataset, registry: set[str]) -> dict[str, Any]:
    ranking = [d for d, _ in _ranking(row)]
    qrels = ds.qrels[qid]
    rec: dict[str, Any] = {
        "query_id": qid,
        "present": row is not None,
        "status": "missing" if row is None else row.get("status", "failed"),
        "recall@10": recall_at(ranking, qrels, 10),
        "ndcg@10": ndcg_at(ranking, qrels, 10),
        "recall@20": recall_at(ranking, qrels, 20) if len(ranking) >= 20 else None,
        "depth": len(ranking),
    }
    if "gold" in ds.extra_qrels and qid in ds.extra_qrels["gold"]:
        rec["gold_recall@10"] = recall_at(ranking, ds.extra_qrels["gold"][qid], 10)
    seen_ids = list(ranking)
    if row is not None and row.get("agent") == "external" and not row.get("exception"):
        trajectory = set(row["retrieved_docids"])
        seen_ids += sorted(trajectory)
        usage = row.get("usage", {})
        rec |= {
            "trajectory_recall": set_recall(trajectory, qrels),
            "ext_agents": row["ext_agents"],
            "search_calls": row["search_calls"],
            "prompt_tokens": usage.get("input_tokens"),
            "cached_prompt_tokens": usage.get("cached_input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "answer_match": row.get("answer_match"),
            "elapsed_ms": row["elapsed_ms"],
        }
    elif row is not None and row.get("variant") != "A" and not row.get("exception"):
        results = row["results"]
        trajectory = {d for r in results for d in r["retrieved_docids"]}
        seen_ids += [c["doc_id"] for r in results for c in r["ranked"]] + sorted(trajectory)
        usage = row["usage"]
        coord = row.get("coordinator_usage", {}).get("calls", [])
        tool_calls: Counter[str] = Counter()
        for r in results:
            tool_calls.update(r["tool_calls"])
        rec |= {
            "trajectory_recall": set_recall(trajectory, qrels),
            "n_agents": len(row["tasks"]),
            "plan_source": row["plan_source"],
            "followup": any(t["task_id"].startswith("f") for t in row["tasks"]),
            "elapsed_ms": row["elapsed_ms"],
            "worker_elapsed_ms": sum(r["elapsed_ms"] for r in results),
            "queue_ms": sum(r["queue_ms"] for r in results),
            "model_ms": usage["model_ms"],
            "search_ms": usage["search_ms"],
            "model_calls": usage["model_calls"],
            "failed_model_calls": usage["failed_model_calls"],
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "processed_prompt_tokens": usage["processed_prompt_tokens"],
            "cached_prompt_tokens": usage["cached_prompt_tokens"],
            "draft_tokens": usage["draft_tokens"],
            "draft_tokens_accepted": usage["draft_tokens_accepted"],
            "coordinator_ms": sum(c.get("ms", 0.0) for c in coord),
            "coordinator_tokens": sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in coord),
            "search_calls": sum(r["total_search_calls"] for r in results),
            "rounds": sum(r["rounds_completed"] for r in results),
            "tool_calls": dict(tool_calls),
            "workers": len(results),
            "workers_finalized": sum(r["finalized"] for r in results),
            "worker_status": dict(Counter(r["status"] for r in results)),
            "termination": dict(Counter(r["termination_reason"] or r["status"] for r in results)),
            "finalize_rejects": sum(r["finalize_reject_count"] for r in results),
            "events": dict(Counter(e["kind"] for e in row.get("events", []))),
        }
        if row.get("team"):
            rec |= team_metrics(row, qrels)
    elif row is not None and not row.get("exception"):
        rec["elapsed_ms"] = row["elapsed_ms"]
    rec["invalid_ids"] = len({d for d in seen_ids if d not in registry})
    return rec


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return mean(vals) if vals else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    present = [r for r in rows if r["present"]]
    out: dict[str, Any] = {
        "n_queries": len(rows),
        "n_present": len(present),
        "complete": len(present) == len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "invalid_ids": sum(r["invalid_ids"] for r in rows),
    }
    # Means cover queries that ran; a run that failed is present and scores zero.
    for key in ("recall@10", "ndcg@10", "recall@20", "gold_recall@10", "trajectory_recall"):
        out[key] = _mean(present, key)
    elapsed = [r["elapsed_ms"] for r in present if r.get("elapsed_ms") is not None]
    out["elapsed_ms_p50"] = percentile(elapsed, 50)
    out["elapsed_ms_p95"] = percentile(elapsed, 95)
    graph = [r for r in present if "n_agents" in r]
    if graph:
        for key in (
            "n_agents", "worker_elapsed_ms", "queue_ms", "model_ms", "search_ms", "model_calls", "prompt_tokens",
            "completion_tokens", "processed_prompt_tokens", "cached_prompt_tokens", "draft_tokens",
            "draft_tokens_accepted", "coordinator_ms", "coordinator_tokens", "search_calls", "rounds",
        ):  # fmt: skip
            out[f"mean_{key}"] = _mean(graph, key)
        workers = sum(r["workers"] for r in graph)
        termination: Counter[str] = Counter()
        tool_calls: Counter[str] = Counter()
        events: Counter[str] = Counter()
        for r in graph:
            termination.update(r["termination"])
            tool_calls.update(r["tool_calls"])
            events.update(r["events"])
        tokens = (out["mean_prompt_tokens"] or 0) + (out["mean_completion_tokens"] or 0)
        tokens += out["mean_coordinator_tokens"] or 0
        drafts = out["mean_draft_tokens"] or 0
        out |= {
            "workers": workers,
            "finalized_rate": sum(r["workers_finalized"] for r in graph) / workers if workers else None,
            "plan_fallback_rate": sum(r["plan_source"] == "fallback" for r in graph) / len(graph),
            "followup_rate": sum(r["followup"] for r in graph) / len(graph),
            "agent_count_hist": dict(sorted(Counter(r["n_agents"] for r in graph).items())),
            "termination_hist": dict(termination),
            "tool_calls": dict(tool_calls),
            "events": dict(events),
            "prefix_cache_rate": (out["mean_cached_prompt_tokens"] or 0) / (out["mean_prompt_tokens"] or 1),
            "draft_accept_rate": (out["mean_draft_tokens_accepted"] or 0) / drafts if drafts else None,
            "recall@10_per_1m_tokens": (out["recall@10"] or 0) / (tokens / 1e6) if tokens else None,
        }
    out |= aggregate_team(present)
    return out


def write_trec(path: Path, rankings: dict[str, list[tuple[str, float]]], tag: str) -> None:
    with path.open("w") as f:
        for qid, ranking in rankings.items():
            for rank, (doc, score) in enumerate(ranking, 1):
                f.write(f"{qid} Q0 {doc} {rank} {score:.6f} {tag}\n")


def score_variant(experiment_id: str, variant: str, ds: Dataset, slice_name: str) -> dict[str, Any]:
    vdir = experiment_dir(experiment_id) / variant
    results = read_results(vdir / "results.jsonl")
    ids, _ = load_slice(ds.name, slice_name)
    registry = registry_ids(ds.corpus_id)
    rows = [score_query(q, results.get(q), ds, registry) for q in ids]
    with (vdir / "per_query.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    metrics = aggregate(rows) | {"variant": variant, "experiment_id": experiment_id}
    (vdir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_trec(vdir / "fused.trec", {q: _ranking(results.get(q)) for q in ids if q in results}, f"sid-{variant}")
    if variant != "A":
        per_worker: dict[str, dict[str, list[tuple[str, float]]]] = {}
        for q in ids:
            row = results.get(q)
            if row is None or row.get("exception"):
                continue
            for r in row["results"]:
                per_worker.setdefault(r["task_id"], {})[q] = [(c["doc_id"], 1.0 / c["rank"]) for c in r["ranked"]]
        wdir = vdir / "workers"
        wdir.mkdir(exist_ok=True)
        for task_id, rankings in per_worker.items():
            write_trec(wdir / f"{task_id}.trec", rankings, f"sid-{variant}-{task_id}")
    return metrics
