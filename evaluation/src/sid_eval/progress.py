"""At-a-glance progress of an experiment: ``sid-eval progress`` and ``runs/<exp>/progress.md``."""

from __future__ import annotations

import json
import logging
import shutil
import statistics
import time
from datetime import datetime
from typing import Any

import httpx

from .datasets import REPO_ROOT
from .runner import ALL_VARIANTS, experiment_dir, needs_retry, read_results
from .slices import load_slice

# Seconds per query when a variant has too few finished rows to measure: dev model times
# (C counts only its extra agents, since its first agent is reused from B; C-matched is derived).
FALLBACK_S = {"A": 2.0, "B": 451.0, "C": 934.0, "D1": 1187.0, "D2": 967.0, "D2-deep": 350.0, "C-matched": 0.0}
HEALTH = {
    "t-search": "http://127.0.0.1:8000/health",
    "coordinator": "http://127.0.0.1:8001/health",
    "search-svc": "http://127.0.0.1:8100/healthz",
    "gateway": "http://127.0.0.1:8200/readyz",
}
ERROR_MARKERS = (" ERROR ", "Traceback", "[stage1] FAIL", "unavailable for")


def seconds_per_query(rows: list[dict[str, Any]], variant: str) -> tuple[float, bool]:
    """Median gap between consecutive finished rows (robust to the pauses while other variants run),
    and whether it was measured rather than assumed."""
    stamps = sorted(r["finished_at"] for r in rows if "finished_at" in r)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    if len(gaps) >= 3:
        return statistics.median(gaps), True
    return FALLBACK_S.get(variant, 0.0), False


def _health() -> dict[str, str]:
    out = {}
    for name, url in HEALTH.items():
        try:
            out[name] = "up" if httpx.get(url, timeout=2.0).status_code == 200 else "not ready"
        except httpx.HTTPError:
            out[name] = "down"
    return out


def _log_errors(experiment_id: str, n: int = 5) -> list[str]:
    log = REPO_ROOT / "logs" / f"{experiment_id}.log"
    if not log.exists():
        return []
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 2_000_000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    return [line[:300] for line in lines if any(m in line for m in ERROR_MARKERS)][-n:]


def _duration(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    return f"{h // 24}d {h % 24}h {rem // 60}m" if h >= 24 else f"{h}h {rem // 60}m"


def build_progress(experiment_id: str, health: bool = True) -> str:
    exp_dir = experiment_dir(experiment_id)
    if not (exp_dir / "experiment.json").exists():
        launcher = exp_dir / "launcher.json"
        state = json.loads(launcher.read_text()).get("state", "?") if launcher.exists() else "not started"
        return f"# Progress: {experiment_id}\n\nNo queries have run yet (launcher: {state}).\n"
    spec = json.loads((exp_dir / "experiment.json").read_text())
    ids, _ = load_slice(spec["dataset"], spec["slice"])
    launcher_path = exp_dir / "launcher.json"
    launcher = json.loads(launcher_path.read_text()) if launcher_path.exists() else {}
    planned = [v for v in launcher.get("variants", "").split(",") if v]
    variants = [v for v in ALL_VARIANTS if v in planned or (exp_dir / v / "results.jsonl").exists()]

    lines = [f"# Progress: {experiment_id}", "", f"Updated {datetime.now():%Y-%m-%d %H:%M:%S}. Slice `{spec['slice']}`."]
    if launcher:
        lines.append(
            f"Launcher: **{launcher.get('state', '?')}**, batch up to query {launcher.get('batch_limit', '?')}"
            f" of {launcher.get('total', len(ids))} (updated {launcher.get('updated', '?')})."
        )
    lines += ["", "| Variant | Done | Retry pending | Failed (model) | s/query | Remaining |", "|---|---|---|---|---|---|"]
    eta, assumed = 0.0, []
    for v in variants:
        rows = read_results(exp_dir / v / "results.jsonl")
        rows = [rows[q] for q in ids if q in rows]
        retry = sum(needs_retry(r) for r in rows)
        model_failed = sum(1 for r in rows if not needs_retry(r) and r.get("status") == "failed")
        done = len(rows) - retry
        rate, measured = seconds_per_query(rows, v)
        if not measured and rate:
            assumed.append(v)
        remaining = (len(ids) - done) * rate
        eta += remaining
        lines.append(
            f"| {v} | {done}/{len(ids)} | {retry} | {model_failed} | {rate:.0f}{'' if measured else '*'} "
            f"| {_duration(remaining)} |"
        )
    lines += ["", f"**ETA: {_duration(eta)}** (finishes about {datetime.fromtimestamp(time.time() + eta):%a %d %b %H:%M})."]
    if assumed:
        lines.append(f"\\* assumed from dev model times until a few queries finish: {', '.join(assumed)}.")

    if health:
        status = _health()
        lines += ["", "Services: " + ", ".join(f"{k} {v}" for k, v in status.items()) + "."]
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    lines.append(f"Free disk: {free_gb:.0f} GB{' (low)' if free_gb < 10 else ''}.")
    errors = _log_errors(experiment_id)
    if errors:
        lines += ["", "Recent errors in the log:", "", "```", *errors, "```"]
    return "\n".join(lines) + "\n"


def write_progress(experiment_id: str, health: bool = True) -> str:
    text = build_progress(experiment_id, health)
    path = experiment_dir(experiment_id) / "progress.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    try:
        from .research import touch

        touch(experiment_id)
    except Exception as exc:  # the research ledger must never fail a run
        logging.getLogger("sid_eval").warning("research ledger for %s not updated: %s", experiment_id, exc)
    return text
