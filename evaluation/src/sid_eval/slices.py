"""Frozen, seeded query slices. Slice files hold only query IDs, so they are safe to commit."""

from __future__ import annotations

import json
import random
from pathlib import Path

from sid_contracts import stable_hash

from .datasets import REPO_ROOT, Dataset

SLICES_DIR = REPO_ROOT / "configs" / "slices"
SEED = 20261119

# pilot is the first 20 of dev; heldout is disjoint from dev.
# Track B: ckpt100 (the GPU box's in-loop checkpoint evaluation) is the first 100 of dev500; the
# training pool is every opentrain question.
PLANS: dict[str, dict[str, int]] = {
    "bcp": {"dev": 30, "heldout": 100},
    "scifact": {"smoke": 10, "dev": 50},
    "opendev": {"dev500": 500},
    "opentrain": {"pool": 5000},
}
PILOT_SIZE = 20
PREFIXES: dict[str, dict[str, tuple[str, int]]] = {"opendev": {"ckpt100": ("dev500", 100)}}


def slice_path(dataset: str) -> Path:
    return SLICES_DIR / f"{dataset}.json"


def freeze_slices(ds: Dataset, sizes: dict[str, int] | None = None, seed: int = SEED, force: bool = False) -> Path:
    path = slice_path(ds.name)
    if path.exists() and not force:
        raise SystemExit(f"{path} exists; slices are frozen (use --force only before any reported run)")
    sizes = sizes or PLANS[ds.name]
    pool = sorted((q for q in ds.queries if q in ds.qrels), key=lambda q: (len(q), q))
    order = random.Random(seed).sample(pool, len(pool))
    slices: dict[str, list[str]] = {}
    start = 0
    for name, n in sizes.items():
        slices[name] = order[start : start + n]
        start += n
    if "dev" in slices:
        slices["pilot"] = slices["dev"][:PILOT_SIZE]
    for name, (base, n) in PREFIXES.get(ds.name, {}).items():
        slices[name] = slices[base][:n]
    body = {
        "dataset": ds.name,
        "seed": seed,
        "pool_size": len(pool),
        "sizes": {k: len(v) for k, v in slices.items()},
        "slices": slices,
    }
    body["sha256"] = stable_hash(body["slices"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n")
    return path


def load_slice(dataset: str, name: str) -> tuple[list[str], str]:
    """``name``, ``name:N`` (the first N of a slice) or ``name:a-b`` (positions a..b, 1-based and
    inclusive). Slice order is the seeded shuffle, so any prefix or range is a seeded random sample."""
    body = json.loads(slice_path(dataset).read_text())
    base, _, size = name.partition(":")
    if base not in body["slices"]:
        raise SystemExit(f"unknown slice {base!r} for {dataset}; have {sorted(body['slices'])}")
    ids = body["slices"][base]
    if size:
        lo, dash, hi = size.partition("-") if "-" in size else ("1", "-", size)
        if not (lo.isdigit() and hi.isdigit()) or not 1 <= int(lo) <= int(hi) <= len(ids):
            raise SystemExit(f"slice {name!r}: use {base}:N or {base}:a-b within 1..{len(ids)}")
        ids = ids[int(lo) - 1 : int(hi)]
    return ids, stable_hash({"slices_sha256": body["sha256"], "ids": ids})
