"""Checkpoint digests, locally verified copies, and pruning on the GPU host.

A step's digest is sha256 over its files' "relative/path<TAB>sha256" lines in byte order. The flow
(ops/trackb/host/trackb.sh pull):
1. GPU host: ``sid-train manifest --arm A`` -> saved locally as runs/track-b/<A>/manifest.json
2. local host: ``sid-train pull-plan --arm A`` -> the steps to copy (checkpoint-evaluated, warm-start and
   newest steps not yet verified), then rsync into runs/track-b/checkpoints/<model>/<step>/
3. local host: ``sid-train verify --arm A`` -> runs/track-b/<A>/verified.json, pushed back to the GPU host
4. GPU host: ``sid-train prune --arm A --apply`` deletes a step only if it is on that list with a
   matching digest here, and never the newest step or a step a warm start or fork depends on.
   ``drop_unevaluated`` also deletes steps with no checkpoint evaluation that were never pulled.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .art_api import checkpoint_dir, checkpoint_steps
from .settings import TRACK_B, TrackB, append_jsonl, arm_dir, read_jsonl


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def step_digest(path: Path) -> str:
    files = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
    lines = "".join(f"{rel}\t{file_sha256(path / rel)}\n" for rel in files)
    return hashlib.sha256(lines.encode()).hexdigest()


def local_checkpoint(model: str, step: int) -> Path:
    """Locally stored checkpoint copy (runs/ is git-ignored)."""
    return TRACK_B / "checkpoints" / model / f"{step:04d}"


def _stamp(path: Path) -> list[float]:
    stats = [p.stat() for p in path.rglob("*") if p.is_file()]
    return [len(stats), sum(s.st_size for s in stats), max((s.st_mtime for s in stats), default=0.0)]


def manifest(cfg: TrackB, arm: str) -> dict[str, Any]:
    """Digests of every stored step. ART never rewrites a finished checkpoint, so a digest is reused
    while the step's file count, total size and newest mtime are unchanged (runs/track-b/digests.json);
    a step ART is still writing changes its stamp and is hashed again on the next call."""
    model = cfg.arm(arm).model or ""
    cache_path = TRACK_B / "digests.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    steps = {}
    for s in checkpoint_steps(cfg, model):
        path, key = checkpoint_dir(cfg, model, s), f"{model}/{s:04d}"
        stamp = _stamp(path)
        if (hit := cache.get(key)) is None or hit["stamp"] != stamp:
            hit = cache[key] = {"stamp": stamp, "digest": step_digest(path)}
        steps[str(s)] = hit["digest"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1) + "\n")
    tmp.replace(cache_path)
    return {"arm": arm, "model": model, "steps": steps}


def dependent_steps(cfg: TrackB, model: str) -> set[int]:
    """Steps a warm start produced or started from, or a fork copies: never deleted."""
    keep: set[int] = set()
    for name, body in cfg["arms"].items():
        warm = arm_dir(name) / "warmstart.json"
        if body["kind"] == "warmstart" and body.get("model") == model and warm.exists():
            rec = json.loads(warm.read_text())
            keep |= {int(rec["step"]), int(rec.get("start_step", 0))}
        fork = body.get("fork_from") or {}
        src = arm_dir(fork.get("arm", "")) / "warmstart.json"
        if fork.get("model") == model and src.exists():
            keep.add(int(json.loads(src.read_text())["step"]))
    return keep


def protected_steps(cfg: TrackB, model: str) -> set[int]:
    steps = checkpoint_steps(cfg, model)
    return ({max(steps)} if steps else set()) | dependent_steps(cfg, model)


def evaluated_steps(arm: str) -> set[int]:
    return {int(r["step"]) for r in read_jsonl(arm_dir(arm) / "evals.jsonl") if str(r.get("tag", "")).startswith("step")}


def _verified(arm: str) -> dict[int, str]:
    path = arm_dir(arm) / "verified.json"
    return {int(s): d for s, d in json.loads(path.read_text())["steps"].items()} if path.exists() else {}


def _remote(arm: str) -> dict[int, str]:
    path = arm_dir(arm) / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: save the box's `sid-train manifest --arm {arm}` there first")
    return {int(s): d for s, d in json.loads(path.read_text())["steps"].items()}


def pull_plan(cfg: TrackB, arm: str) -> list[int]:
    remote = _remote(arm)
    want = evaluated_steps(arm) | dependent_steps(cfg, cfg.arm(arm).model or "") | ({max(remote)} if remote else set())
    done = _verified(arm)
    return sorted(s for s in want if s in remote and done.get(s) != remote[s])


def verify(cfg: TrackB, arm: str) -> dict[str, Any]:
    model = cfg.arm(arm).model or ""
    verified = _verified(arm)
    mismatched = []
    for s, digest in _remote(arm).items():
        local = local_checkpoint(model, s)
        if not local.exists() or verified.get(s) == digest:
            continue
        if step_digest(local) == digest:
            verified[s] = digest
        else:
            mismatched.append(s)
    body = {"arm": arm, "model": model, "steps": {str(s): verified[s] for s in sorted(verified)}, "mismatched": mismatched,
            "updated": time.time()}  # fmt: skip
    path = arm_dir(arm) / "verified.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n")
    return body


def prune(cfg: TrackB, arm: str, drop_unevaluated: bool = False, apply: bool = False) -> dict[str, Any]:
    model = cfg.arm(arm).model or ""
    verified = _verified(arm)
    evaluated = evaluated_steps(arm)
    keep = protected_steps(cfg, model)
    delete, mismatched = [], []
    for s in checkpoint_steps(cfg, model):
        if s in keep:
            continue
        if s in verified:
            if step_digest(checkpoint_dir(cfg, model, s)) == verified[s]:
                delete.append(s)
            else:
                mismatched.append(s)
        elif drop_unevaluated and s not in evaluated:
            delete.append(s)
    if apply:
        for s in delete:
            shutil.rmtree(checkpoint_dir(cfg, model, s))
    row = {"arm": arm, "model": model, "deleted" if apply else "would_delete": delete, "kept_protected": sorted(keep),
           "digest_mismatch": mismatched, "at": time.time()}  # fmt: skip
    if apply:
        append_jsonl(arm_dir(arm) / "prune.jsonl", row)
    return row
