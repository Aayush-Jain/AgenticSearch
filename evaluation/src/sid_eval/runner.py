"""Runs ladder variants over a frozen slice. Resumable: completed query IDs are skipped, and
interrupted graph runs resume from the SQLite checkpointer."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import httpx

from sid_contracts import RunManifest, RunOutput, Usage, WorkerResult, WorkerTask, stable_hash
from sid_orchestrator import (
    CoordinatorUnavailable,
    Deps,
    GatewayTeamRunner,
    GatewayUnavailable,
    GatewayWorkerRunner,
    Orchestrator,
    QwenCoordinator,
    RunConfig,
    SearchDocs,
    SearchUnavailable,
    prompts_hash,
    rrf,
    sqlite_checkpointer,
)
from sid_orchestrator.retry import request_with_retry
from sid_orchestrator.variants import (
    VariantDef,
    all_variants,
    apply_team_overrides,
    graph_variants,
    resolve,
    split_overrides,
)

from .datasets import REPO_ROOT, Dataset
from .slices import load_slice

log = logging.getLogger("sid_eval")

RUNS = REPO_ROOT / "runs"
GRAPH_VARIANTS = graph_variants()
ALL_VARIANTS = all_variants()
BM25_DEPTH = 1000
# Run order within one invocation: C reuses B, and C-matched variants derive from C plus the matched variant.
KIND_ORDER = {"bm25": 0, "single": 1, "replicate": 2, "planned": 3, "team": 4, "matched": 5}
# Fields whose drift between resumed invocations would silently mix configurations.
PINNED = (
    ("gateway", "harness"),
    ("gateway", "profiles"),
    ("gateway", "models"),
    ("gateway", "llama_build"),
    ("gateway", "chat_template_sha256"),
    ("gateway", "slots"),
    ("search", "index_fingerprint"),
    ("search", "registry_sha256"),
    ("coordinator", "prompts_hash"),
    ("coordinator", "model"),
)
# Pinned once recorded; manifests written before these fields existed keep validating.
PINNED_IF_RECORDED = (
    ("gateway", "served_model"),
    ("gateway", "agent_profile"),
    ("gateway", "team_prompts"),
    ("gateway", "team_relay"),
)


@dataclass(frozen=True)
class Services:
    gateway: str = "http://127.0.0.1:8200"
    search: str = "http://127.0.0.1:8100"
    coordinator: str = "http://127.0.0.1:8001/v1"
    coordinator_model: str = "qwen3-4b-instruct-2507"
    coordinator_temperature: float = 0.0
    coordinator_seed: int | None = 0
    coordinator_backend: Literal["llamacpp", "openai"] = "llamacpp"  # openai: vLLM (Track B on the GPU box)


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    dataset: str
    slice: str
    max_agents: int = 3
    profile: str = "reference"
    deadline_s: float | None = None

    @property
    def fused_k(self) -> int:
        return 20 if self.profile == "recall20" else 10


def experiment_dir(experiment_id: str) -> Path:
    return RUNS / experiment_id


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    """Rows keyed by query ID; a later row supersedes an earlier one. A torn final line (a crash
    mid-write) is skipped; a corrupt line anywhere else is an error."""
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            log.warning("%s: skipping a torn final line (%d chars)", path, len(line))
            continue
        out[row["query_id"]] = row
    return out


def _drop_torn_tail(path: Path) -> None:
    """Cut an unterminated final line so the next append starts on a fresh line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)
            f.flush()
            os.fsync(f.fileno())


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _freeze_spec(spec: ExperimentSpec, slice_sha: str) -> None:
    path = experiment_dir(spec.experiment_id) / "experiment.json"
    body = asdict(spec) | {"slice_sha256": slice_sha}
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != body:
            raise SystemExit(f"experiment {spec.experiment_id} was created with {stored}; refusing {body}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n")


# --------------------------------------------------------------------------- manifest


def _code_identity() -> dict[str, Any]:
    tracked = ["contracts/src", "orchestrator/src", "evaluation/src", "services/gateway/src", "services/search/src", "configs"]
    h = hashlib.sha256()
    for root in tracked:
        for p in sorted((REPO_ROOT / root).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".yaml", ".json"}:
                h.update(str(p.relative_to(REPO_ROOT)).encode())
                h.update(p.read_bytes())
    out: dict[str, Any] = {"source_sha256": h.hexdigest()}
    try:
        out["git_head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        out["git_dirty"] = bool(
            subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True).stdout
        )
    except subprocess.CalledProcessError:
        out["git_head"] = None
    return out


def _hardware() -> dict[str, Any]:
    def sysctl(key: str) -> str:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()

    return {
        "machine": platform.machine(),
        "os": platform.platform(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(sysctl("hw.memsize") or 0),
    }


async def build_manifest(
    spec: ExperimentSpec, variant: str, config: dict[str, Any], ds: Dataset, ids_sha: str, services: Services
) -> RunManifest:
    async with httpx.AsyncClient(timeout=30.0) as client:
        search = (await client.get(f"{services.search}/corpora/{ds.corpus_id}/info")).json()
        gateway: dict[str, Any] = {}
        if variant != "A":
            info = (await client.get(f"{services.gateway}/v1/info")).json()
            team = config.get("team")
            profile = team["agent_profile"] if team else config.get("worker_profile")
            gateway = {
                "harness": info.get("harness"),
                "profiles": info.get("profiles"),
                "models": info.get("models_lock"),
                "served_model": info.get("served_model"),
                "llama_build": info.get("llm", {}).get("build_info"),
                "chat_template_sha256": info.get("llm", {}).get("chat_template_sha256"),
                "slots": info.get("slots"),
                "agent_profile": (info.get("agent_profiles") or {}).get(profile) if profile else None,
                "team_prompts": info.get("team_prompts_sha256") if team else None,
                "team_relay": info.get("team_relay") if team else None,
                "raw": info,
            }
    coordinator: dict[str, Any] = {}
    if variant != "A" and needs_coordinator(vdef := variant_def(variant)):
        coordinator = {
            "base_url": services.coordinator,
            "model": services.coordinator_model,
            "prompts_hash": prompts_hash(vdef.deep_assess is not None),
            "temperature": services.coordinator_temperature,
            "seed": services.coordinator_seed,
            "backend": services.coordinator_backend,
        }
    return RunManifest(
        experiment_id=spec.experiment_id,
        created_at=datetime.now(UTC).isoformat(),
        variant=variant,
        variant_config=config,
        dataset={
            "name": ds.name,
            "slice": spec.slice,
            "ids_sha256": ids_sha,
            "provenance": ds.provenance,
        },
        gateway=gateway,
        search=search,
        coordinator=coordinator,
        orchestrator={
            "sid_orchestrator": version("sid-orchestrator"),
            "langgraph": version("langgraph"),
            "langgraph_checkpoint_sqlite": version("langgraph-checkpoint-sqlite"),
        },
        hardware=_hardware(),
        code=_code_identity(),
    )


def _recorded_models(stored: Any, fresh: Any) -> Any:
    """``models.lock`` gains an artifact when a new model is fetched; that changes nothing a run used,
    so only the artifacts the manifest recorded (by role) are compared."""
    if not isinstance(stored, dict) or not isinstance(fresh, dict):
        return fresh
    roles = {a.get("role") for a in stored.get("artifacts") or []}
    return {**fresh, "artifacts": [a for a in fresh.get("artifacts") or [] if a.get("role") in roles]}


def _check_manifest(path: Path, manifest: RunManifest) -> None:
    fresh = manifest.model_dump(mode="json")
    if not path.exists():
        path.write_text(json.dumps(fresh, indent=2) + "\n")
        return
    stored = json.loads(path.read_text())
    recorded = [(s, k) for s, k in PINNED_IF_RECORDED if k in stored.get(s, {})]
    for section, key in (*PINNED, *recorded):
        old, new = stored.get(section, {}).get(key), fresh.get(section, {}).get(key)
        if (section, key) == ("gateway", "models"):
            new = _recorded_models(old, new)
        if old != new:
            raise SystemExit(f"{path}: {section}.{key} changed since this variant started; use a new experiment id")
    if stored["variant_config"] != fresh["variant_config"]:
        raise SystemExit(f"{path}: variant_config changed; use a new experiment id")


def preflight(variant: str, cfg: RunConfig, info: dict[str, Any], concurrency: int | None) -> int:
    """Checks the serving setup against the variant and returns the query concurrency to use.

    Gateway slots must equal llama-server's ``--parallel``. A team variant needs its agent profile
    on the gateway, the matching model served, and at most ``slots // max_agents`` teams in flight,
    so concurrent teams never compete for slots (1 in relay mode)."""
    slots = info.get("slots")
    llm = info.get("llm") or {}
    if llm.get("total_slots") is not None and slots is not None and llm["total_slots"] != slots:
        raise SystemExit(f"gateway has {slots} slots but llama-server runs --parallel {llm['total_slots']}")
    alias = llm.get("model_alias")
    worker_profile = cfg.definition.worker_profile
    if worker_profile and worker_profile not in (info.get("agent_profiles") or {}):
        raise SystemExit(f"{variant}: the gateway has no agent profile {worker_profile!r} for its searchers")
    if cfg.team is None:
        harness = ((info.get("profiles") or {}).get(cfg.profile) or {}).get("config") or {}
        if alias and harness.get("model") and alias != harness["model"]:
            raise SystemExit(
                f"{variant}: harness profile {cfg.profile} expects {harness['model']!r} but llama-server serves "
                f"{alias!r}; swap models with `make serve-model MODEL=...`"
            )
        if cfg.kind == "planned":
            return concurrency or max(1, int(slots or 1) // cfg.initial_cap)
        return concurrency or 2
    profile = (info.get("agent_profiles") or {}).get(cfg.team.agent_profile)
    if profile is None:
        raise SystemExit(f"{variant}: the gateway has no agent profile {cfg.team.agent_profile!r}")
    collab = cfg.team.collab
    if collab.enabled and collab.delivery == "round_start" and profile.get("loop") != "tsearch":
        raise SystemExit(f"{variant}: collab.delivery=round_start needs round-based agents; {cfg.team.agent_profile} has none")
    if profile.get("base_url") is None and alias and profile.get("model") and alias != profile["model"]:
        raise SystemExit(
            f"{variant}: {cfg.team.agent_profile} expects {profile['model']!r} but llama-server serves {alias!r}; "
            "swap models with `make serve-model MODEL=...`"
        )
    relay = bool(info.get("team_relay"))
    need = cfg.team_slots
    allowed = 1 if relay else int(slots or 0) // need
    if allowed < 1:
        raise SystemExit(
            f"{variant}: a team with up to {need} agents running at once needs {need} gateway slots (the gateway has "
            f"{slots}); serve more slots, or 1 slot with SID_GATEWAY_TEAM_RELAY=1"
        )
    if concurrency is not None and concurrency > allowed:
        raise SystemExit(
            f"{variant}: --concurrency {concurrency} exceeds slots // team slots = {allowed}; "
            "concurrent teams would compete for slots"
        )
    return concurrency or allowed


# --------------------------------------------------------------------------- variants


def variant_def(variant: str) -> VariantDef:
    try:
        return resolve(variant)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def applicable_overrides(variant: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    """``--set`` keys that apply to this variant: run-level keys to every graph variant, team keys to
    team variants. Other variants in the same invocation keep their registry settings."""
    vdef = variant_def(variant)
    if not overrides or vdef.kind == "bm25":
        return {}
    run_keys, team_keys = split_overrides(overrides)
    return run_keys | (team_keys if vdef.kind == "team" else {})


def run_config(
    spec: ExperimentSpec,
    variant: str,
    corpus_id: str,
    matched: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    vdef = variant_def(variant)
    run_keys, team_keys = split_overrides(applicable_overrides(variant, overrides))
    extra: dict[str, Any] = {"fused_k": spec.fused_k} | run_keys
    if vdef.team is not None:
        try:
            extra["team"] = apply_team_overrides(vdef.team, team_keys)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    return RunConfig(
        variant=variant,
        corpus_id=corpus_id,
        profile=spec.profile,
        max_agents=spec.max_agents,
        matched_agents=matched,
        deadline_s=spec.deadline_s,
        **extra,
    )


def variant_config(
    spec: ExperimentSpec,
    variant: str,
    corpus_id: str,
    c_matched: str = "derive",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if variant == "A":
        return {"variant": "A", "backend": "search-svc /rank", "depth": BM25_DEPTH, "query": "raw question"}
    vdef = variant_def(variant)
    cfg = run_config(spec, variant, corpus_id, matched=1 if vdef.kind == "matched" else None, overrides=overrides)
    body = cfg.model_dump(mode="json")
    if vdef.worker_profile:
        body["worker_profile"] = vdef.worker_profile
    if vdef.reuse_b:
        body["w0"] = "reused from B when B has a model-level result (same raw-question task, i.i.d. rollout)"
    if vdef.reuse_wave:
        body["first_wave"] = (
            f"plan and workers reused from {vdef.reuse_wave} on the same query when its row is complete "
            "(deterministic planner, i.i.d. worker rollouts); otherwise planned and run here"
        )
    if vdef.kind == "matched":
        body["matched_agents"] = f"per-query: number of agents used by {vdef.match}"
        body["mode"] = c_matched
        if c_matched == "derive":
            body["derived_from"] = "C: RRF over workers w0..w{k-1} (i.i.d. raw-question rollouts)"
    applied = applicable_overrides(variant, overrides)
    if applied:
        body["overrides"] = applied
    return body


INFRA_ERRORS = frozenset({"gateway_unavailable", "gateway_restart"})
INFRA_EXCEPTIONS = (CoordinatorUnavailable, SearchUnavailable, GatewayUnavailable, httpx.TransportError)
MAX_INFRA_RETRIES = 3


def needs_retry(row: dict[str, Any]) -> bool:
    """Rows that raised, or finished with workers lost to infrastructure; ``--retry-failed`` re-runs them."""
    if row.get("exception"):
        return True
    return any(r.get("error") in INFRA_ERRORS for r in row.get("results", []))


async def retry_run_id(orch: Orchestrator, base: str) -> str:
    """A finished run whose workers were lost to infrastructure is retried as a new run (its gateway
    jobs are stored under the old request IDs); an interrupted run resumes under its own ID."""
    run_id = base
    for n in range(1, MAX_INFRA_RETRIES + 1):
        prior = await orch.finished_output(run_id)
        if prior is None or not needs_retry(prior.model_dump(mode="json")):
            return run_id
        run_id = f"{base}/retry{n}"
    return run_id


def reusable_b(b_row: dict[str, Any] | None) -> list[WorkerResult]:
    if not b_row or b_row.get("exception") or len(b_row.get("results", [])) != 1:
        return []
    result = WorkerResult.model_validate(b_row["results"][0])
    return [] if result.error in INFRA_ERRORS else [result]


def reusable_wave(row: dict[str, Any] | None) -> tuple[list[WorkerResult], dict[str, Any]] | None:
    """A finished planned row's plan and workers, when every planned task has a model-level result."""
    if not row or needs_retry(row) or not row.get("tasks"):
        return None
    results = [WorkerResult.model_validate(r) for r in row.get("results", [])]
    if {r.task_id for r in results} != {t["task_id"] for t in row["tasks"]}:
        return None
    seed = {"plan": row.get("plan"), "plan_source": row.get("plan_source", ""), "tasks": row["tasks"], "from": row["run_id"]}
    return results, seed


def derive_c_matched(c_row: dict[str, Any], k: int, cfg: RunConfig, run_id: str) -> dict[str, Any]:
    """C-matched(k) from C: C's workers are independent rollouts of the same raw-question task, so
    its first k workers are an exact sample of k independent agents."""
    keep = {f"w{i}" for i in range(k)}
    results = [WorkerResult.model_validate(r) for r in c_row["results"] if r["task_id"] in keep]
    tasks = [WorkerTask.model_validate(t) for t in c_row["tasks"] if t["task_id"] in keep]
    if len(results) != k:
        raise ValueError(f"C row {c_row['run_id']} has {len(results)} of the {k} workers needed")
    fused = rrf({r.task_id: r.ranked for r in results}, k=cfg.rrf_k, depth=cfg.fused_k)
    if all(r.status == "ok" for r in results):
        status = "ok"
    elif fused:
        status = "partial"
    else:
        status = "failed"
    return RunOutput(
        run_id=run_id,
        query_id=c_row["query_id"],
        question=c_row["question"],
        corpus_id=cfg.corpus_id,
        variant=cfg.variant,
        max_agents=cfg.max_agents,
        status=status,
        plan_source="derived:C",
        tasks=tasks,
        results=results,
        fused=fused,
        usage=Usage.total(r.usage for r in results),
        events=[{"kind": "derived", "from": c_row["run_id"], "k": k}],
        elapsed_ms=sum(r.elapsed_ms for r in results),
    ).model_dump(mode="json")


def matched_counts(spec: ExperimentSpec, variant: str, ids: list[str]) -> dict[str, int]:
    """Per-query agent count of the variant a C-matched variant matches (spawned agents included)."""
    target = variant_def(variant).match
    assert target is not None
    rows = read_results(experiment_dir(spec.experiment_id) / target / "results.jsonl")
    missing = [q for q in ids if q not in rows or rows[q].get("exception")]
    if missing:
        raise SystemExit(f"{variant} needs {target} results first; missing {len(missing)} queries")
    return {q: max(1, min(len(rows[q]["tasks"]), spec.max_agents)) for q in ids}


def _derive_all_c_matched(
    spec: ExperimentSpec, variant: str, ids: list[str], corpus_id: str, results_path: Path
) -> Path:
    """A C-matched variant is a pure function of C and the matched variant, so it is re-derived in
    full: a retried C or matched row is always reflected."""
    counts = matched_counts(spec, variant, ids)
    c_rows = read_results(experiment_dir(spec.experiment_id) / "C" / "results.jsonl")
    missing = [q for q in ids if q not in c_rows or c_rows[q].get("exception")]
    if missing:
        raise SystemExit(f"derived {variant} needs C results first; missing {len(missing)} queries")
    rows = {}
    for q in ids:
        k = counts[q]
        cfg = run_config(spec, variant, corpus_id, k)
        rows[q] = derive_c_matched(c_rows[q], k, cfg, f"{spec.experiment_id}/{variant}/{q}")
    _rewrite(results_path, rows)
    log.info("%s/%s: derived %d queries from C and %s", spec.experiment_id, variant, len(rows), variant_def(variant).match)
    return results_path


async def _bm25(client: httpx.AsyncClient, services: Services, corpus_id: str, qid: str, q: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = await request_with_retry(
        lambda: client.post(f"{services.search}/corpora/{corpus_id}/rank", json={"query": q, "top_k": BM25_DEPTH}),
        "search-svc",
        SearchUnavailable,
        600.0,
    )
    r.raise_for_status()
    ranked = r.json()["result"]
    return {
        "query_id": qid,
        "variant": "A",
        "status": "ok",
        "ranked": ranked,
        "elapsed_ms": (time.perf_counter() - t0) * 1000,
    }


async def run_variant(
    spec: ExperimentSpec,
    variant: str,
    ds: Dataset,
    services: Services,
    concurrency: int | None = None,
    limit: int | None = None,
    retry_failed: bool = False,
    c_matched: str = "derive",
    overrides: dict[str, Any] | None = None,
) -> Path:
    vdef = variant_def(variant)
    ids, ids_sha = load_slice(ds.name, spec.slice)
    _freeze_spec(spec, ids_sha)
    if limit:
        ids = ids[:limit]
    vdir = experiment_dir(spec.experiment_id) / variant
    vdir.mkdir(parents=True, exist_ok=True)
    vconfig = variant_config(spec, variant, ds.corpus_id, c_matched, overrides)
    manifest = await build_manifest(spec, variant, vconfig, ds, ids_sha, services)
    if variant != "A" and not (vdef.kind == "matched" and c_matched == "derive"):
        cfg0 = run_config(spec, variant, ds.corpus_id, 1 if vdef.kind == "matched" else None, overrides)
        concurrency = preflight(variant, cfg0, manifest.gateway.get("raw") or {}, concurrency)
    concurrency = concurrency or 2
    _check_manifest(vdir / "manifest.json", manifest)

    results_path = vdir / "results.jsonl"
    if vdef.kind == "matched" and c_matched == "derive":
        return _derive_all_c_matched(spec, variant, ids, ds.corpus_id, results_path)
    _drop_torn_tail(results_path)
    done = read_results(results_path)
    if retry_failed:
        done = {q: r for q, r in done.items() if not needs_retry(r)}
        _rewrite(results_path, done)
    todo = [q for q in ids if q not in done]
    matched = matched_counts(spec, variant, todo) if vdef.kind == "matched" else {}
    log.info("%s/%s: %d done, %d to run", spec.experiment_id, variant, len(done), len(todo))
    if not todo:
        return results_path

    lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)
    progress = {"n": 0, "t0": time.perf_counter()}

    async def record(row: dict[str, Any]) -> None:
        async with lock:
            _append(results_path, row | {"finished_at": time.time()})
            progress["n"] += 1
            rate = (time.perf_counter() - progress["t0"]) / progress["n"]
            log.info(
                "%s %s q=%s status=%s (%d/%d, %.0fs/query)",
                spec.experiment_id, variant, row["query_id"], row.get("status"), progress["n"], len(todo), rate,
            )  # fmt: skip
        await asyncio.to_thread(_refresh_progress, spec.experiment_id)

    def failed_row(qid: str, run_id: str, exc: Exception) -> dict[str, Any]:
        log.exception("run %s failed", run_id)
        return {
            "query_id": qid,
            "variant": variant,
            "run_id": run_id,
            "status": "failed",
            "exception": repr(exc),
            "infra": isinstance(exc, INFRA_EXCEPTIONS),
        }

    if variant == "A":
        async with httpx.AsyncClient(timeout=120.0) as client:

            async def one_bm25(qid: str) -> None:
                async with sem:
                    try:
                        row = await _bm25(client, services, ds.corpus_id, qid, ds.queries[qid])
                    except Exception as exc:  # recorded and scored as zero, never silently dropped
                        row = failed_row(qid, f"{spec.experiment_id}/A/{qid}", exc)
                    await record(row)

            await asyncio.gather(*(one_bm25(q) for q in todo))
        return results_path

    b_rows = read_results(experiment_dir(spec.experiment_id) / "B" / "results.jsonl") if vdef.reuse_b else {}
    wave_rows = (
        read_results(experiment_dir(spec.experiment_id) / vdef.reuse_wave / "results.jsonl") if vdef.reuse_wave else {}
    )
    runner = GatewayWorkerRunner(services.gateway)
    team_runner = GatewayTeamRunner(services.gateway) if vdef.kind == "team" or vdef.worker_profile else None
    coordinator = (
        QwenCoordinator(
            services.coordinator,
            services.coordinator_model,
            temperature=services.coordinator_temperature,
            seed=services.coordinator_seed,
            llamacpp_hints=services.coordinator_backend == "llamacpp",
        )
        if needs_coordinator(vdef)
        else None
    )
    docs = SearchDocs(services.search) if vdef.deep_assess is not None else None
    try:
        async with sqlite_checkpointer(experiment_dir(spec.experiment_id) / "checkpoints.sqlite") as saver:
            orch = Orchestrator(Deps(runner, coordinator, team_runner, docs), saver)

            async def one(qid: str) -> None:
                async with sem:
                    cfg = run_config(spec, variant, ds.corpus_id, matched.get(qid), overrides)
                    run_id = await retry_run_id(orch, f"{spec.experiment_id}/{variant}/{qid}")
                    try:
                        seeds, plan_seed = reusable_b(b_rows.get(qid)), None
                        if vdef.reuse_wave:
                            wave = reusable_wave(wave_rows.get(qid))
                            if wave is None:
                                log.warning("%s q=%s: no complete %s row to reuse; planning here", variant, qid, vdef.reuse_wave)
                            else:
                                seeds, plan_seed = wave
                        out = await orch.run(
                            run_id, ds.queries[qid], cfg, query_id=qid, seed_results=seeds, seed_plan=plan_seed
                        )
                        row = out.model_dump(mode="json")
                    except Exception as exc:  # recorded and scored as zero, never silently dropped
                        row = failed_row(qid, run_id, exc)
                    await record(row)

            await asyncio.gather(*(one(q) for q in todo))
    finally:
        await runner.aclose()
        if team_runner is not None:
            await team_runner.aclose()
        if coordinator is not None:
            await coordinator.aclose()
        if docs is not None:
            await docs.aclose()
    return results_path


def needs_coordinator(vdef: VariantDef) -> bool:
    return vdef.kind == "planned" or (vdef.team is not None and vdef.team.start == "plan")


def _refresh_progress(experiment_id: str) -> None:
    from .progress import write_progress

    try:
        write_progress(experiment_id)
    except Exception:  # progress is advisory; it must never stop a run
        log.warning("progress.md refresh failed", exc_info=True)


def _rewrite(path: Path, rows: dict[str, dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def spec_hash(spec: ExperimentSpec) -> str:
    return stable_hash(asdict(spec))
