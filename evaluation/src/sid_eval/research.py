"""Experiment records for the swarm paper: ``research/`` and ``sid-eval research``.

A record joins an experiment's hand-written design (``research/experiments/<exp>.yaml``) with what its
runs recorded (manifests, scored per-query rows, launcher state, log counts) into one validated
document, ``research/records/<exp>.json`` plus a Markdown view. Records hold query IDs and numbers
only, never query, answer or document text. ``build_report`` rebuilds the record after every batch
and ``write_progress`` appends a ledger line after every finished query; both hooks are best-effort.

Two kinds: ``eval`` (``sid-eval run`` experiments under runs/<exp>/) and ``rl_run`` (a Track B arm
of configs/trackb.yaml under runs/track-b/<arm>/: training steps, checkpoint evaluations, warm
start, GPU hours, verified checkpoint copies), rebuilt locally after each pull.
A design may cover several experiment ids with ``experiments: [glob, ...]`` (track-b-r3-*).

    sid-eval research record --experiment pilot-d | --all | --match 'track-b-*'
    sid-eval research index | paper | schema
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from . import runner
from .metrics import paired_bootstrap
from .report import COMPARISONS, SEED
from .runner import ALL_VARIANTS, needs_retry, read_results

SCHEMA_VERSION = "experiment_record.v1"
RL_SCHEMA_VERSION = "rl_run_record.v1"
METRICS = (("recall@10", "recall10"), ("ndcg@10", "ndcg10"))
LOG_MARKERS = {
    "errors": (" ERROR ", "Traceback"),
    "batch_failures": ("[stage1] FAIL",),
    "batch_retries": ("retrying once after a service check",),
    "service_restarts": ("services not ready; (re)starting",),
}
_QUANT = re.compile(r"(IQ\d\w*?|Q\d_K(?:_[SML])?|Q\d_\d|Q\d|BF16|F16|F32)(?=[.-]|$)", re.I)
Status = Literal["planned", "running", "partial", "done", "stopped", "failed"]


def research_root() -> Path:
    return Path(os.environ.get("SID_RESEARCH_DIR") or runner.RUNS.parent / "research")


def _logs_dir() -> Path:
    return runner.RUNS.parent / "logs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelArtifact(_Strict):
    role: str | None = None
    repo: str | None = None
    revision: str | None = None
    file: str | None = None
    sha256: str | None = None
    quantization: str | None = None


class VariantSetup(_Strict):
    variant: str
    description: str | None = None
    kind: str | None = None
    created_at: str | None = None
    config: dict[str, Any] = {}
    served_model: ModelArtifact | None = None
    coordinator: dict[str, Any] | None = None
    harness: dict[str, Any] | None = None
    serving: dict[str, Any] = {}
    retrieval: dict[str, Any] = {}
    hardware: dict[str, Any] = {}


class VariantResult(_Strict):
    variant: str
    n_queries: int
    n_present: int
    complete: bool
    recall10: float | None = None
    recall10_ci: list[float] | None = None
    ndcg10: float | None = None
    ndcg10_ci: list[float] | None = None
    recall20: float | None = None
    gold_recall10: float | None = None
    trajectory_recall: float | None = None
    cost: dict[str, Any] = {}
    reliability: dict[str, Any] = {}
    team: dict[str, Any] | None = None
    deep_reading: dict[str, Any] | None = None


class Comparison(_Strict):
    a: str
    b: str
    metric: Literal["recall@10", "ndcg@10"]
    n: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int


class QueryRow(_Strict):
    qid: str
    variant: str
    status: str | None = None
    recall10: float | None = None
    ndcg10: float | None = None
    n_agents: int | None = None
    followup: bool | None = None
    elapsed_s: float | None = None
    tokens: int | None = None
    termination: dict[str, int] | None = None


class DatasetInfo(_Strict):
    name: str
    slice: str
    n: int
    ids_sha256: str | None = None
    train_allowed: bool | None = None


class Operations(_Strict):
    launcher: dict[str, Any] | None = None
    first_finished: str | None = None
    last_finished: str | None = None
    wall_hours: float | None = None
    query_hours: float | None = None
    log_counts: dict[str, int] = {}


class Provenance(_Strict):
    generated_at: str
    code_sha256: list[str] = []
    manifest_sha256: dict[str, str] = {}
    summary_sha256: str | None = None
    serving_snapshot: dict[str, Any] | None = None
    notes: list[str] = []


class Phase(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    variants: list[str] = []
    launch: str | None = None


class Design(BaseModel):
    """Hand-written before launch; ``verdict`` and ``findings`` are filled in after the run."""

    model_config = ConfigDict(extra="allow")
    title: str | None = None
    hypotheses: list[str] = []
    rationale: str | None = None
    constraints: list[str] = []
    deviations: list[str] = []
    phases: list[Phase] = []
    comparisons: list[str] = []
    legacy: bool = False
    status: Status | None = None
    verdict: str | None = None
    findings: list[str] = []
    experiments: list[str] = []  # globs of the experiment ids this one design covers
    arm: str | None = None  # Track B: the configs/trackb.yaml arm of an rl_run record


class ExperimentRecord(_Strict):
    schema_version: Literal["experiment_record.v1"] = SCHEMA_VERSION
    id: str
    kind: Literal["eval"] = "eval"
    status: Status
    updated_at: str
    dataset: DatasetInfo
    design: Design | None = None
    design_missing: bool
    legacy: bool
    setup: list[VariantSetup]
    results: list[VariantResult]
    comparisons: list[Comparison]
    per_query: list[QueryRow]
    operations: Operations
    provenance: Provenance


class TrainStep(_Strict):
    """One RL step (runs/track-b/<arm>/steps.jsonl), training-temperature rollouts."""

    step: int
    episodes: int | None = None
    groups: int | None = None
    reward: float | None = None
    recall10: float | None = None
    ndcg10: float | None = None
    malformed_rate: float | None = None
    agents_mean: float | None = None
    forks_mean: float | None = None
    messages_mean: float | None = None
    tokens_mean: float | None = None
    turn_cap_hits: int | None = None
    trained_calls: int | None = None
    skipped_calls: int | None = None
    flat_groups: int | None = None
    infra_dropped: int | None = None
    untrainable_episodes: int | None = None
    step_s: float | None = None
    gpu_hours: float | None = None
    art: dict[str, float] = {}


class CheckpointEval(_Strict):
    """One evaluation row (evals.jsonl): a checkpoint on ckpt100, or an R0 sweep / reference row."""

    tag: str
    step: int
    policy: str | None = None
    variant: str | None = None
    slice: str | None = None
    temperature: float | None = None
    n: int | None = None
    infra_failed: int | None = None
    recall10: float | None = None
    ndcg10: float | None = None
    reward: float | None = None
    agents_mean: float | None = None
    forks_mean: float | None = None
    messages_mean: float | None = None
    tokens_mean: float | None = None
    malformed_rate: float | None = None
    recall_by_source: dict[str, float] = {}
    gpu_hours: float | None = None
    slope_per_20: float | None = None
    stop_suggested: bool | None = None


class WarmStart(_Strict):
    arm: str
    model: str | None = None
    step: int
    start_step: int | None = None
    forked: bool = False  # R2b: a copy of another model's warm-start checkpoint
    sample_variant: str | None = None
    hint_stripped: bool | None = None
    candidates: int | None = None
    kept: int | None = None
    kept_questions: int | None = None
    conversations: int | None = None
    reward_all: float | None = None
    reward_kept: float | None = None
    forks_kept: float | None = None
    sft_s: float | None = None
    gpu_hours: float | None = None
    finished: str | None = None


class Baseline(_Strict):
    """R0: the training-pool filter, the bring-up checks and the chosen evaluation temperature."""

    pool_examined: int | None = None
    pool_kept: int | None = None
    filter_rule: dict[str, float] = {}
    checks: dict[str, Any] = {}
    eval_temperature: float | None = None


class CheckpointCopies(_Strict):
    """Locally sha256-verified checkpoint copies (verified.json); the GPU host prunes only these."""

    verified_steps: list[int] = []
    mismatched: list[int] = []
    updated: str | None = None


class RLOperations(_Strict):
    updated: str | None = None
    finished: bool = False
    last_step: int | None = None
    gpu_hours: float | None = None
    gpu_hours_with_warm_start: float | None = None
    skipped_steps: int = 0
    checkpoints_on_box: list[int] = []


class RLRunRecord(_Strict):
    schema_version: Literal["rl_run_record.v1"] = RL_SCHEMA_VERSION
    id: str
    kind: Literal["rl_run"] = "rl_run"
    arm: str
    arm_kind: str
    model: str | None = None
    variant: str | None = None
    status: Status
    updated_at: str
    dataset: DatasetInfo
    design: Design | None = None
    design_missing: bool
    config_hash: str | None = None
    config: dict[str, Any] = {}
    warm_start: WarmStart | None = None
    baseline: Baseline | None = None
    steps: list[TrainStep]
    evals: list[CheckpointEval]
    checkpoints: CheckpointCopies | None = None
    operations: RLOperations
    provenance: Provenance


AnyRecord = Annotated[ExperimentRecord | RLRunRecord, Field(discriminator="kind")]
_ANY_RECORD: TypeAdapter[ExperimentRecord | RLRunRecord] = TypeAdapter(AnyRecord)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds") if ts else None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def quantization(file: str | None) -> str | None:
    m = _QUANT.search(Path(file).stem) if file else None
    return m.group(1).upper() if m else None


def _design_bodies() -> dict[str, dict[str, Any]]:
    return {p.stem: yaml.safe_load(p.read_text()) or {} for p in sorted((research_root() / "experiments").glob("*.yaml"))}


def design_name(experiment_id: str) -> str | None:
    """``<exp>.yaml`` itself, else the first design whose ``experiments`` globs match the id."""
    bodies = _design_bodies()
    if experiment_id in bodies:
        return experiment_id
    return next((n for n, b in bodies.items() if any(fnmatch.fnmatchcase(experiment_id, g) for g in b.get("experiments") or [])), None)


def load_design(experiment_id: str) -> Design | None:
    name = design_name(experiment_id)
    if name is None:
        return None
    return Design.model_validate(yaml.safe_load((research_root() / "experiments" / f"{name}.yaml").read_text()) or {})


def _variants(exp_dir: Path) -> list[str]:
    matched = sorted(p.parent.name for p in exp_dir.glob("C-matched:*/per_query.jsonl"))
    known = [v for v in [*ALL_VARIANTS, *matched] if (exp_dir / v / "per_query.jsonl").exists()]
    extra = sorted(p.parent.name for p in exp_dir.glob("*/per_query.jsonl") if p.parent.name not in known)
    return known + extra


def _per_query(vdir: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in (vdir / "per_query.jsonl").read_text().splitlines() if line.strip()]
    return {r["query_id"]: r for r in rows}


def _description(variant: str) -> tuple[str | None, str | None]:
    try:
        vdef = runner.variant_def(variant)
    except SystemExit:
        return None, None
    return vdef.description, vdef.kind


def _setup(variant: str, manifest: dict[str, Any] | None) -> VariantSetup:
    description, kind = _description(variant)
    if manifest is None:
        return VariantSetup(variant=variant, description=description, kind=kind)
    gw = manifest.get("gateway") or {}
    served = gw.get("served_model")
    profile = (manifest.get("variant_config") or {}).get("profile")
    prof = (gw.get("profiles") or {}).get(profile) or {}
    harness = gw.get("harness") or {}
    search = manifest.get("search") or {}
    coord = manifest.get("coordinator") or {}
    return VariantSetup(
        variant=variant,
        description=description,
        kind=kind,
        created_at=manifest.get("created_at"),
        config=manifest.get("variant_config") or {},
        served_model=ModelArtifact(
            **{k: served.get(k) for k in ("role", "repo", "revision", "file", "sha256")},
            quantization=quantization(served.get("file")),
        )
        if served
        else None,
        coordinator={k: coord.get(k) for k in ("model", "temperature", "seed", "prompts_hash")} if coord else None,
        harness={
            "commit": harness.get("commit"),
            "profile": profile,
            "profile_hash": prof.get("hash"),
            "config": {k: v for k, v in (prof.get("config") or {}).items() if not isinstance(v, (dict, list))},
        }
        if harness
        else None,
        serving={
            "llama_build": gw.get("llama_build"),
            "slots": gw.get("slots"),
            "chat_template_sha256": gw.get("chat_template_sha256"),
            "agent_profile": gw.get("agent_profile"),
            "team_relay": gw.get("team_relay"),
        },
        retrieval={
            "backend": search.get("backend"),
            "corpus_id": search.get("corpus_id"),
            "doc_count": search.get("doc_count"),
            "snippet_max_tokens": (search.get("snippet_policy") or {}).get("max_tokens"),
            "index_fingerprint": search.get("index_fingerprint"),
        },
        hardware=manifest.get("hardware") or {},
    )


def _mean_ci(values: list[float], n_resamples: int = 10_000) -> list[float] | None:
    if len(values) < 2:
        return None
    x = np.asarray(values, dtype=float)
    means = x[np.random.default_rng(SEED).integers(0, x.size, size=(n_resamples, x.size))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _deep_reading(results: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    reads = [
        e for r in results.values() for e in (r.get("events") or []) if isinstance(e, dict) and e.get("kind") == "assess_reading"
    ]
    if not reads:
        return None
    clues = [len(e.get("clues") or []) for e in reads]
    unsupported = [len(e.get("unsupported") or []) / c for e, c in zip(reads, clues) if c]
    return {
        "queries": len(reads),
        "mean_clues": _mean([float(c) for c in clues]),
        "mean_chunks_read": _mean([float(e.get("chunks") or 0) for e in reads]),
        "mean_docs_read": _mean([float(len(e.get("docs") or [])) for e in reads]),
        "read_failures": int(sum(e.get("read_failed") or 0 for e in reads)),
        "mean_unsupported_share": _mean(unsupported),
    }


_COST_KEYS = (
    "elapsed_ms_p50", "elapsed_ms_p95", "mean_n_agents", "mean_model_calls", "mean_search_calls",
    "mean_prompt_tokens", "mean_completion_tokens", "mean_coordinator_tokens", "prefix_cache_rate",
    "recall@10_per_1m_tokens",
)  # fmt: skip
_RELIABILITY_KEYS = (
    "status", "invalid_ids", "finalized_rate", "plan_fallback_rate", "followup_rate", "agent_count_hist",
    "termination_hist",
)  # fmt: skip
_TEAM_KEYS = (
    "mean_messages_sent", "mean_delivered_rate", "mean_uptake_rate", "mean_useful_messages", "mean_spawns",
    "mean_spawn_refusals", "mean_child_unique_top10", "mean_recall@10_lead", "admission_violations",
)  # fmt: skip


def _result(variant: str, rows: dict[str, dict[str, Any]], metrics: dict[str, Any], results: dict[str, Any]) -> VariantResult:
    present = [r for r in rows.values() if r.get("present")]
    vals = {k: [float(r[k]) for r in present if r.get(k) is not None] for k in ("recall@10", "ndcg@10")}
    return VariantResult(
        variant=variant,
        n_queries=len(rows),
        n_present=len(present),
        complete=len(present) == len(rows),
        recall10=_mean(vals["recall@10"]),
        recall10_ci=_mean_ci(vals["recall@10"]),
        ndcg10=_mean(vals["ndcg@10"]),
        ndcg10_ci=_mean_ci(vals["ndcg@10"]),
        recall20=_mean([float(r["recall@20"]) for r in present if r.get("recall@20") is not None]),
        gold_recall10=_mean([float(r["gold_recall@10"]) for r in present if r.get("gold_recall@10") is not None]),
        trajectory_recall=_mean([float(r["trajectory_recall"]) for r in present if r.get("trajectory_recall") is not None]),
        cost={k: metrics[k] for k in _COST_KEYS if metrics.get(k) is not None},
        reliability={k: metrics[k] for k in _RELIABILITY_KEYS if metrics.get(k) is not None},
        team={k: metrics[k] for k in _TEAM_KEYS if metrics.get(k) is not None} or None,
        deep_reading=_deep_reading(results),
    )


def _query_rows(variant: str, rows: dict[str, dict[str, Any]]) -> list[QueryRow]:
    out = []
    for qid, r in rows.items():
        if not r.get("present"):
            continue
        prompt, completion = r.get("prompt_tokens"), r.get("completion_tokens")
        elapsed = r.get("elapsed_ms")
        out.append(
            QueryRow(
                qid=qid,
                variant=variant,
                status=r.get("status"),
                recall10=r.get("recall@10"),
                ndcg10=r.get("ndcg@10"),
                n_agents=r.get("n_agents"),
                followup=r.get("followup"),
                elapsed_s=round(elapsed / 1000, 1) if elapsed is not None else None,
                tokens=(prompt or 0) + (completion or 0) if prompt is not None else None,
                termination=r.get("termination") if isinstance(r.get("termination"), dict) else None,
            )
        )
    return out


def _side(spec: str, experiment_id: str) -> tuple[str, str]:
    """``D1`` and ``C-matched:F`` are variants of this experiment; ``bcp-dev:B`` names another one."""
    spec = spec.strip()
    if ":" not in spec or spec.startswith("C-matched:"):
        return experiment_id, spec
    exp, _, variant = spec.partition(":")
    return exp, variant


def parse_comparison(text: str) -> tuple[str, str]:
    a, sep, b = text.partition(" vs ")
    if not sep or not a.strip() or not b.strip():
        raise ValueError(f"comparison {text!r}: expected 'A vs B' (each a variant or experiment:variant)")
    return a.strip(), b.strip()


def _comparisons(experiment_id: str, design: Design | None, local: dict[str, dict[str, dict[str, Any]]]) -> list[Comparison]:
    if design and design.comparisons:
        pairs = [parse_comparison(c) for c in design.comparisons]
        if design.experiments:  # a shared design: only the comparisons this experiment takes part in
            pairs = [(a, b) for a, b in pairs if experiment_id in (_side(a, experiment_id)[0], _side(b, experiment_id)[0])]
    else:
        matched = [v for v in local if v.startswith("C-matched:")]
        pairs = [*COMPARISONS, *[(m.removeprefix("C-matched:"), m) for m in matched]]
    cache: dict[tuple[str, str], dict[str, dict[str, Any]] | None] = {}

    def rows(spec: str) -> dict[str, dict[str, Any]] | None:
        exp, variant = _side(spec, experiment_id)
        if exp == experiment_id:
            return local.get(variant)
        if (exp, variant) not in cache:
            path = runner.experiment_dir(exp) / variant
            cache[(exp, variant)] = _per_query(path) if (path / "per_query.jsonl").exists() else None
        return cache[(exp, variant)]

    out = []
    for a, b in pairs:
        ra, rb = rows(a), rows(b)
        if not ra or not rb:
            continue
        qids = sorted(q for q in ra if q in rb and ra[q].get("present") and rb[q].get("present"))
        if not qids:
            continue
        for metric, _ in METRICS:
            stats = paired_bootstrap([ra[q][metric] for q in qids], [rb[q][metric] for q in qids], seed=SEED)
            out.append(
                Comparison(a=a, b=b, metric=metric, **{k: stats[k] for k in Comparison.model_fields if k in stats})
            )
    return out


def _log_counts(experiment_id: str) -> dict[str, int]:
    log = _logs_dir() / f"{experiment_id}.log"
    if not log.exists():
        return {}
    counts = dict.fromkeys(LOG_MARKERS, 0)
    with log.open("rb") as f:
        for raw in f:
            line = raw.decode("utf-8", "replace")
            for key, markers in LOG_MARKERS.items():
                if any(m in line for m in markers):
                    counts[key] += 1
    return counts


def _status(launcher: dict[str, Any] | None, design: Design | None, results: list[VariantResult]) -> Status:
    if design and design.status:
        return design.status
    state = (launcher or {}).get("state")
    if state in ("preflight", "running"):
        return "running"
    if state in ("stopped", "failed"):
        return state
    planned = {v for p in design.phases for v in p.variants} if design else set()
    by_variant = {r.variant: r for r in results}
    if not results:
        return "planned"
    if all(v in by_variant and by_variant[v].complete for v in planned) and all(r.complete for r in results):
        return "done"
    return "partial"


def build_record(experiment_id: str) -> ExperimentRecord:
    exp_dir = runner.experiment_dir(experiment_id)
    spec = _json(exp_dir / "experiment.json")
    if spec is None:
        raise FileNotFoundError(f"{exp_dir / 'experiment.json'} not found")
    design = load_design(experiment_id)
    notes: list[str] = []
    variants = _variants(exp_dir)
    local = {v: _per_query(exp_dir / v) for v in variants}
    manifests = {v: _json(exp_dir / v / "manifest.json") for v in variants}
    setup = [_setup(v, manifests[v]) for v in variants]
    results, per_query, stamps = [], [], []
    for v in variants:
        raw = read_results(exp_dir / v / "results.jsonl") if (exp_dir / v / "results.jsonl").exists() else {}
        metrics = _json(exp_dir / v / "metrics.json") or {}
        results.append(_result(v, local[v], metrics, raw))
        per_query += _query_rows(v, local[v])
        stamps += [r["finished_at"] for r in raw.values() if r.get("finished_at") and not needs_retry(r)]
        if manifests[v] is None:
            notes.append(f"{v}: no manifest; setup reconstructed from configs/variants.yaml")
    query_ms = sum(r.elapsed_s or 0.0 for r in per_query) * 1000
    corpus = next((s.retrieval.get("corpus_id") for s in setup if s.retrieval.get("corpus_id")), None)
    train_allowed = None
    if corpus:
        try:
            from .trajectories import train_allowed as _allowed

            train_allowed = _allowed(corpus)
        except (KeyError, FileNotFoundError):
            notes.append(f"corpus {corpus} not in configs/corpora.yaml")
    launcher = _json(exp_dir / "launcher.json")
    summary = exp_dir / "summary.json"
    if design is None:
        notes.append("design missing: write research/experiments/<exp>.yaml")
    n = max((r.n_queries for r in results), default=0)
    return ExperimentRecord(
        id=experiment_id,
        status=_status(launcher, design, results),
        updated_at=_now(),
        dataset=DatasetInfo(
            name=spec["dataset"],
            slice=spec["slice"],
            n=n,
            ids_sha256=spec.get("slice_sha256"),
            train_allowed=train_allowed,
        ),
        design=design,
        design_missing=design is None,
        legacy=bool(design and design.legacy),
        setup=setup,
        results=results,
        comparisons=_comparisons(experiment_id, design, local),
        per_query=per_query,
        operations=Operations(
            launcher=launcher,
            first_finished=_iso(min(stamps)) if stamps else None,
            last_finished=_iso(max(stamps)) if stamps else None,
            wall_hours=round((max(stamps) - min(stamps)) / 3600, 2) if len(stamps) > 1 else None,
            query_hours=round(query_ms / 3.6e6, 2) if query_ms else None,
            log_counts=_log_counts(experiment_id),
        ),
        provenance=Provenance(
            generated_at=_now(),
            code_sha256=sorted({c for m in manifests.values() if m for c in [(m.get("code") or {}).get("source_sha256")] if c}),
            manifest_sha256={v: _sha256(exp_dir / v / "manifest.json") for v in variants if manifests[v]},
            summary_sha256=_sha256(summary) if summary.exists() else None,
            serving_snapshot=_json(exp_dir / "serving.json"),
            notes=notes,
        ),
    )


# --------------------------------------------------------------------------- Track B rl_run records


def _trackb_dir() -> Path:
    return runner.RUNS / "track-b"


def _trackb_config() -> dict[str, Any]:
    path = runner.RUNS.parent / "configs" / "trackb.yaml"
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def rl_arm(experiment_id: str) -> str | None:
    """The Track B arm behind ``experiment_id``: the design's ``arm``, else ``track-b-<arm>``."""
    design = load_design(experiment_id)
    arms = _trackb_config().get("arms") or {}
    arm = (design.arm if design else None) or experiment_id.removeprefix("track-b-")
    return arm if arm in arms and arm != experiment_id else None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn final line while the box is writing
    return out


def _pick(model: type[BaseModel], row: dict[str, Any]) -> dict[str, Any]:
    row = {{"recall": "recall10", "ndcg": "ndcg10"}.get(k, k): v for k, v in row.items()}
    return {k: row[k] for k in model.model_fields if k in row and row[k] is not None}


def _warm_start(cfg: dict[str, Any], arm: str) -> WarmStart | None:
    arms = cfg.get("arms") or {}
    body = arms.get(arm) or {}
    fork = body.get("fork_from") or {}
    warm = fork.get("arm") or next(
        (n for n, b in arms.items() if b.get("kind") == "warmstart" and b.get("model") == body.get("model")), None
    )
    if body.get("kind") == "warmstart":
        warm = arm
    rec = _json(_trackb_dir() / warm / "warmstart.json") if warm else None
    if rec is None:
        return None
    rec = {**rec, "finished": _iso(rec.get("finished")), "forked": bool(fork)}
    return WarmStart(**_pick(WarmStart, rec))


def _baseline(d: Path) -> Baseline | None:
    pool, checks, temp = _json(d / "filtered_pool.json"), _json(d / "checks.json"), _json(d / "eval_temperature.json")
    if not (pool or checks or temp):
        return None
    return Baseline(
        pool_examined=(pool or {}).get("examined"),
        pool_kept=(pool or {}).get("kept"),
        filter_rule={k: float(v) for k, v in ((pool or {}).get("rule") or {}).items()},
        checks=checks or {},
        eval_temperature=(temp or {}).get("temperature"),
    )


def _rl_status(design: Design | None, body: dict[str, Any], d: Path, steps: list[TrainStep], evals: list[CheckpointEval]) -> Status:
    if design and design.status:
        return design.status
    if body.get("kind") == "baseline":
        tags = {e.tag for e in evals}
        want = {f"sweep-t{float(t):g}" for t in body.get("sweep") or []} | {f"ref-{v}" for v in body.get("references") or {}}
        return "done" if want and want <= tags else ("partial" if evals or (d / "pool.jsonl").exists() else "planned")
    status = _json(d / "status.json") or {}
    if status.get("finished"):
        return "done"
    if status and time.time() - float(status.get("updated") or 0) < 3600:
        return "running"
    return "partial" if steps or evals else "planned"


def build_rl_record(experiment_id: str, arm: str) -> RLRunRecord:
    cfg = _trackb_config()
    body = cfg["arms"][arm]
    d = _trackb_dir() / arm
    if not d.exists():
        raise FileNotFoundError(f"{d} not found")
    design = load_design(experiment_id)
    frozen = _json(d / "config.json") or {}
    steps = [TrainStep(**_pick(TrainStep, r) | {"art": {k: float(v) for k, v in (r.get("art") or {}).items()
                                                          if isinstance(v, (int, float))}}) for r in _jsonl(d / "steps.jsonl")]  # fmt: skip
    evals = [CheckpointEval(**_pick(CheckpointEval, r)) for r in _jsonl(d / "evals.jsonl") if "tag" in r and "step" in r]
    warm = _warm_start(cfg, arm)
    status = _json(d / "status.json") or {}
    clock = _json(d / "clock.json") or {}
    hours = round(float(clock["seconds"]) / 3600, 3) if "seconds" in clock else None
    warm_hours = warm.gpu_hours if warm and warm.arm != arm else None
    verified = _json(d / "verified.json")
    dev = cfg.get("dev_dataset", "opendev")
    ckpt_slice = (cfg.get("rl") or {}).get("ckpt_eval_slice", "ckpt100")
    try:
        from .slices import load_slice

        ids, ids_sha = load_slice(dev, ckpt_slice)
        n = len(ids)
    except (FileNotFoundError, SystemExit):
        ids_sha, n = None, max((e.n or 0 for e in evals), default=0)
    notes = [] if design else ["design missing: write research/experiments/<exp>.yaml"]
    return RLRunRecord(
        id=experiment_id,
        arm=arm,
        arm_kind=body["kind"],
        model=body.get("model"),
        variant=body.get("variant") or body.get("train_variant"),
        status=_rl_status(design, body, d, steps, evals),
        updated_at=_now(),
        dataset=DatasetInfo(name=dev, slice=ckpt_slice, n=n, ids_sha256=ids_sha, train_allowed=True),
        design=design,
        design_missing=design is None,
        config_hash=frozen.get("hash"),
        config=frozen.get("config") or {},
        warm_start=warm,
        baseline=_baseline(d) if body["kind"] == "baseline" else None,
        steps=steps,
        evals=evals,
        checkpoints=CheckpointCopies(
            verified_steps=sorted(int(s) for s in verified.get("steps") or {}),
            mismatched=list(verified.get("mismatched") or []),
            updated=_iso(verified.get("updated")),
        )
        if verified
        else None,
        operations=RLOperations(
            updated=_iso(status.get("updated") or clock.get("updated")),
            finished=bool(status.get("finished")),
            last_step=status.get("step", steps[-1].step if steps else None),
            gpu_hours=hours,
            gpu_hours_with_warm_start=round(hours + warm_hours, 3) if hours is not None and warm_hours is not None else None,
            skipped_steps=len(_jsonl(d / "skipped_steps.jsonl")),
            checkpoints_on_box=list(status.get("checkpoints") or []),
        ),
        provenance=Provenance(
            generated_at=_now(),
            summary_sha256=_sha256(d / "config.json") if (d / "config.json").exists() else None,
            notes=notes,
        ),
    )


def build_any(experiment_id: str) -> ExperimentRecord | RLRunRecord:
    if (runner.experiment_dir(experiment_id) / "experiment.json").exists():
        return build_record(experiment_id)
    arm = rl_arm(experiment_id)
    if arm is None:
        raise FileNotFoundError(f"{runner.experiment_dir(experiment_id) / 'experiment.json'} not found and no Track B arm")
    return build_rl_record(experiment_id, arm)


def _f(x: float | None, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _ci(ci: list[float] | None) -> str:
    return "" if not ci else f" [{ci[0]:.2f}, {ci[1]:.2f}]"


def results_table(rec: ExperimentRecord) -> list[list[str]]:
    rows = [["Variant", "n", "Recall@10 [95% CI]", "nDCG@10 [95% CI]", "Agents", "Tokens / query"]]
    for r in rec.results:
        rows.append(
            [
                r.variant,
                f"{r.n_present}/{r.n_queries}",
                _f(r.recall10) + _ci(r.recall10_ci),
                _f(r.ndcg10) + _ci(r.ndcg10_ci),
                _f(r.cost.get("mean_n_agents"), 2),
                _f((r.cost.get("mean_prompt_tokens") or 0) + (r.cost.get("mean_completion_tokens") or 0), 0)
                if r.cost.get("mean_prompt_tokens") is not None
                else "–",
            ]
        )
    return rows


def comparisons_table(rec: ExperimentRecord) -> list[list[str]]:
    rows = [["Comparison", "Metric", "n", "Mean A", "Mean B", "Diff", "95% CI", "W/L"]]
    for c in rec.comparisons:
        rows.append(
            [
                f"{c.a} vs {c.b}",
                c.metric,
                str(c.n),
                _f(c.mean_a),
                _f(c.mean_b),
                f"{c.diff:+.3f}",
                f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}]",
                f"{c.wins}/{c.losses}",
            ]
        )
    return rows


def _md_table(rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0]), *("| " + " | ".join(r) + " |" for r in rows[1:])]


def _csv(rows: list[list[str]]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def _tex(rows: list[list[str]], caption: str) -> str:
    def esc(s: str) -> str:
        return re.sub(r"([&%$#_{}])", r"\\\1", s).replace("–", "--")

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{esc(caption)}}}",
        "\\begin{tabular}{l" + "r" * (len(rows[0]) - 1) + "}",
        "\\toprule",
        " & ".join(esc(c) for c in rows[0]) + " \\\\",
        "\\midrule",
        *(" & ".join(esc(c) for c in r) + " \\\\" for r in rows[1:]),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_md(rec: ExperimentRecord) -> str:
    d = rec.design
    lines = [f"# {rec.id}" + (f": {d.title}" if d and d.title else ""), ""]
    lines.append(
        f"Status **{rec.status}**{' (legacy)' if rec.legacy else ''}. Dataset `{rec.dataset.name}`, slice "
        f"`{rec.dataset.slice}` ({rec.dataset.n} queries). Updated {rec.updated_at}. Generated from runs/{rec.id}; "
        "edit research/experiments/<exp>.yaml, not this file."
    )
    if d:
        if d.hypotheses:
            lines += ["", "**Hypotheses:** " + ", ".join(d.hypotheses)]
        if d.rationale:
            lines += ["", "**Rationale:** " + d.rationale.strip()]
        for title, items in (("Constraints", d.constraints), ("Deviations", d.deviations)):
            if items:
                lines += ["", f"**{title}:**", *(f"- {x}" for x in items)]
        if d.phases:
            lines += ["", "**Phases:**"]
            lines += [f"- {p.name}: {', '.join(p.variants)}" + (f" — `{p.launch}`" if p.launch else "") for p in d.phases]
    lines += ["", "## Setup", "", "| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |"]
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in rec.setup:
        m = s.served_model
        lines.append(
            f"| {s.variant} | {m.repo if m else '–'} | {m.quantization if m else '–'} | "
            f"{(s.coordinator or {}).get('model') or '–'} | {s.serving.get('slots') or '–'} | "
            f"{s.config.get('max_agents', '–')} | {s.config.get('deadline_s') or '–'} | "
            f"{((s.harness or {}).get('commit') or '–')[:7]} |"
        )
    lines += ["", "## Results (present queries)", "", *_md_table(results_table(rec))]
    if rec.comparisons:
        lines += ["", "## Paired comparisons (bootstrap 95% CI, 10k resamples)", "", *_md_table(comparisons_table(rec))]
        lines += ["", "On 20 queries, differences under 0.1 are read as ties."]
    deep = [(r.variant, r.deep_reading) for r in rec.results if r.deep_reading]
    if deep:
        lines += ["", "## Deep reading", "", "| Variant | Queries | Clues | Chunks read | Unsupported share | Read failures |"]
        lines.append("|---|---|---|---|---|---|")
        for v, dr in deep:
            lines.append(
                f"| {v} | {dr['queries']} | {_f(dr['mean_clues'], 1)} | {_f(dr['mean_chunks_read'], 1)} | "
                f"{_f(dr['mean_unsupported_share'], 2)} | {dr['read_failures']} |"
            )
    ops = rec.operations
    lines += [
        "",
        "## Operations",
        "",
        f"- First / last finished query: {ops.first_finished or '–'} / {ops.last_finished or '–'}",
        f"- Wall hours: {_f(ops.wall_hours, 2)}; summed query hours: {_f(ops.query_hours, 2)}",
        f"- Log counts: {ops.log_counts or '–'}",
        f"- Launcher: {ops.launcher or '–'}",
    ]
    if d and (d.verdict or d.findings):
        lines += ["", "## Verdict", ""]
        if d.verdict:
            lines.append(d.verdict.strip())
        lines += [f"- {x}" for x in d.findings]
    if rec.provenance.notes:
        lines += ["", "## Notes", "", *(f"- {n}" for n in rec.provenance.notes)]
    return "\n".join(lines) + "\n"


def evals_table(rec: RLRunRecord) -> list[list[str]]:
    rows = [["Tag", "Step", "Variant", "T", "n", "Recall@10", "nDCG@10", "Agents", "Forks", "Messages", "Malformed", "GPU h", "Slope/20"]]
    for e in rec.evals:
        rows.append(
            [
                e.tag, str(e.step), e.variant or "–", _f(e.temperature, 1), str(e.n or "–"), _f(e.recall10), _f(e.ndcg10),
                _f(e.agents_mean, 2), _f(e.forks_mean, 2), _f(e.messages_mean, 2), _f(e.malformed_rate),
                _f(e.gpu_hours, 1), _f(e.slope_per_20, 4),
            ]
        )  # fmt: skip
    return rows


def render_rl_md(rec: RLRunRecord) -> str:
    d = rec.design
    lines = [f"# {rec.id}" + (f": {d.title}" if d and d.title else ""), ""]
    lines.append(
        f"Status **{rec.status}**. Track B arm `{rec.arm}` ({rec.arm_kind}), model `{rec.model or 'base'}`, variant "
        f"`{rec.variant}`. Evaluations on `{rec.dataset.name}` / `{rec.dataset.slice}` ({rec.dataset.n} questions). "
        f"Updated {rec.updated_at}. Generated from runs/track-b/{rec.arm}; edit research/experiments/<exp>.yaml, not this file."
    )
    if d:
        if d.hypotheses:
            lines += ["", "**Hypotheses:** " + ", ".join(d.hypotheses)]
        if d.rationale:
            lines += ["", "**Rationale:** " + d.rationale.strip()]
        for title, items in (("Constraints", d.constraints), ("Deviations", d.deviations)):
            if items:
                lines += ["", f"**{title}:**", *(f"- {x}" for x in items)]
        if d.phases:
            lines += ["", "**Phases:**", *(f"- {p.name}" + (f" — `{p.launch}`" if p.launch else "") for p in d.phases)]
    if w := rec.warm_start:
        lines += [
            "",
            "## Warm start",
            "",
            f"- `{w.arm}`{' (forked copy)' if w.forked else ''}: {w.model}@{w.step} from step {w.start_step}, sampled with "
            f"{w.sample_variant}{' (fork hint stripped)' if w.hint_stripped else ''}",
            f"- kept {w.kept} of {w.candidates} episodes on {w.kept_questions} questions ({w.conversations} conversations); "
            f"reward {_f(w.reward_all)} -> kept {_f(w.reward_kept)}, forks kept {_f(w.forks_kept, 2)}; {_f(w.gpu_hours, 2)} GPU h",
        ]
    if b := rec.baseline:
        lines += [
            "",
            "## R0",
            "",
            f"- Pool filter: kept {b.pool_kept} of {b.pool_examined} questions ({b.filter_rule or '–'})",
            f"- Evaluation temperature: {b.eval_temperature}",
            f"- Checks: {json.dumps({k: v for k, v in b.checks.items() if k != 'gold_coverage'})}",
        ]
    if rec.steps:
        last = rec.steps[-10:]
        lines += ["", f"## Training steps (last {len(last)} of {len(rec.steps)})", ""]
        lines += _md_table(
            [["Step", "Reward", "Recall@10", "Forks", "Messages", "Malformed", "Trained calls", "Step s", "GPU h"]]
            + [[str(s.step), _f(s.reward), _f(s.recall10), _f(s.forks_mean, 2), _f(s.messages_mean, 2), _f(s.malformed_rate),
                str(s.trained_calls or "–"), _f(s.step_s, 0), _f(s.gpu_hours, 1)] for s in last]  # fmt: skip
        )
    if rec.evals:
        lines += ["", "## Evaluations", "", *_md_table(evals_table(rec))]
        lines += ["", "One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas."]
    ops = rec.operations
    lines += [
        "",
        "## Operations",
        "",
        f"- Last step {ops.last_step}; finished {ops.finished}; skipped steps {ops.skipped_steps}",
        f"- GPU hours: {_f(ops.gpu_hours, 2)} (with warm start {_f(ops.gpu_hours_with_warm_start, 2)})",
        f"- Checkpoints on GPU host: {ops.checkpoints_on_box or '–'}; verified locally: "
        f"{rec.checkpoints.verified_steps if rec.checkpoints else '–'}",
    ]
    if d and (d.verdict or d.findings):
        lines += ["", "## Verdict", ""]
        if d.verdict:
            lines.append(d.verdict.strip())
        lines += [f"- {x}" for x in d.findings]
    if rec.provenance.notes:
        lines += ["", "## Notes", "", *(f"- {n}" for n in rec.provenance.notes)]
    return "\n".join(lines) + "\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_record(experiment_id: str) -> Path:
    rec = build_any(experiment_id)
    root = research_root()
    path = root / "records" / f"{experiment_id}.json"
    _write(path, rec.model_dump_json(indent=2) + "\n")
    if isinstance(rec, RLRunRecord):
        _write(root / "records" / f"{experiment_id}.md", render_rl_md(rec))
        tables = [("evals", evals_table(rec))]
    else:
        _write(root / "records" / f"{experiment_id}.md", render_md(rec))
        tables = [("results", results_table(rec)), ("comparisons", comparisons_table(rec))]
    gen = root / "paper" / "generated"
    for name, rows in tables:
        if len(rows) < 2:
            continue
        _write(gen / f"{experiment_id}_{name}.md", "\n".join(_md_table(rows)) + "\n")
        _write(gen / f"{experiment_id}_{name}.csv", _csv(rows))
        _write(gen / f"{experiment_id}_{name}.tex", _tex(rows, f"{experiment_id}: {name}"))
    write_index()
    return path


def write_index() -> Path:
    root = research_root()
    records: list[ExperimentRecord | RLRunRecord] = []
    for p in sorted((root / "records").glob("*.json")):
        try:
            records.append(_ANY_RECORD.validate_json(p.read_text()))
        except ValueError:
            continue
    records.sort(key=lambda r: r.updated_at, reverse=True)
    lines = [
        "# Experiment index",
        "",
        "Generated by `sid-eval research index`; one row per record in `research/records/`.",
        "",
        "| Experiment | Status | Dataset / slice | Variants: Recall@10 over present queries | Updated | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        if isinstance(r, RLRunRecord):
            ckpts = [e for e in r.evals if e.tag.startswith("step") and e.recall10 is not None]
            best = max(ckpts, key=lambda e: e.recall10 or 0.0, default=None)
            variants = (
                f"{r.arm} {r.variant}: step {ckpts[-1].step} {_f(ckpts[-1].recall10)}, best {_f(best.recall10)} at {best.step}"
                if ckpts and best
                else ", ".join(f"{e.tag} {_f(e.recall10)}" for e in r.evals) or "–"
            )
        else:
            variants = ", ".join(f"{v.variant} {_f(v.recall10)} (n={v.n_present})" for v in r.results) or "–"
        verdict = "–"
        if r.design and r.design.verdict:
            first = re.split(r"(?<=\.)\s", r.design.verdict.strip(), maxsplit=1)[0]
            verdict = first if len(first) <= 160 else first[:157] + "..."
        lines.append(
            f"| [{r.id}](records/{r.id}.md) | {r.status}{' (legacy)' if getattr(r, 'legacy', False) else ''} | "
            f"{r.dataset.name} / {r.dataset.slice} ({r.dataset.n}) | {variants} | {r.updated_at[:16]} | {verdict} |"
        )
    recorded = {r.id for r in records}
    for exp, body in _design_bodies().items():
        globs = body.get("experiments") or []
        if exp in recorded or any(fnmatch.fnmatchcase(r, g) for r in recorded for g in globs):
            continue
        lines.append(f"| [{exp}](experiments/{exp}.yaml) | planned | – | – | – | – |")
    path = root / "index.md"
    _write(path, "\n".join(lines) + "\n")
    return path


def _progress_counts(experiment_id: str) -> dict[str, int]:
    exp_dir = runner.experiment_dir(experiment_id)
    counts = {}
    for path in sorted(exp_dir.glob("*/results.jsonl")):
        rows = read_results(path)
        counts[path.parent.name] = sum(1 for r in rows.values() if not needs_retry(r))
    return counts


def _last_ledger_entry(path: Path, experiment_id: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 200_000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("experiment") == experiment_id:
            return entry
    return None


def touch(experiment_id: str) -> dict[str, Any] | None:
    """Append a ledger line when the experiment's finished-query counts or launcher state changed."""
    launcher = _json(runner.experiment_dir(experiment_id) / "launcher.json") or {}
    entry = {
        "ts": _now(),
        "experiment": experiment_id,
        "state": launcher.get("state"),
        "done": _progress_counts(experiment_id),
    }
    path = research_root() / "ledger.jsonl"
    last = _last_ledger_entry(path, experiment_id)
    if last and last.get("state") == entry["state"] and last.get("done") == entry["done"]:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def export_schema() -> list[Path]:
    out = []
    for version, model in ((SCHEMA_VERSION, ExperimentRecord), (RL_SCHEMA_VERSION, RLRunRecord)):
        path = research_root() / "schema" / f"{version}.json"
        _write(path, json.dumps(model.model_json_schema(), indent=2) + "\n")
        out.append(path)
    return out


def build_paper() -> Path:
    root = research_root()
    parts = [p.read_text() for p in sorted((root / "paper" / "sections").glob("*.md"))]
    tables = sorted((root / "paper" / "generated").glob("*.md"))
    if tables:
        parts.append("# Appendix: generated tables\n")
        parts += [f"## {p.stem}\n\n{p.read_text()}" for p in tables]
    path = root / "paper" / "build" / "paper.md"
    _write(path, "\n\n".join(parts))
    return path


def designed_experiments() -> list[str]:
    """Experiment ids with a design: each ``<exp>.yaml`` without ``experiments`` globs, plus the runs/
    experiments a shared design's globs match."""
    bodies = _design_bodies()
    ids = {n for n, b in bodies.items() if not b.get("experiments")}
    globs = [g for b in bodies.values() for g in b.get("experiments") or []]
    if globs and runner.RUNS.exists():
        ids |= {p.parent.name for p in runner.RUNS.glob("*/experiment.json") if any(fnmatch.fnmatchcase(p.parent.name, g) for g in globs)}
    return sorted(ids)


def matching_experiments(pattern: str) -> list[str]:
    """Designed experiments and runs/ experiments whose id matches ``pattern`` (fnmatch)."""
    ids = set(designed_experiments())
    if runner.RUNS.exists():
        ids |= {p.parent.name for p in runner.RUNS.glob("*/experiment.json")}
    return sorted(i for i in ids if fnmatch.fnmatchcase(i, pattern))
