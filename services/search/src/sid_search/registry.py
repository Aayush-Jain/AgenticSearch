"""Corpus registry: one row per servable id with its content hash (doc_id, sha256, n_chars)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path


def write_registry(path: Path, docs: Iterable[tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for doc_id, text in docs:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            f.write(f"{doc_id}\t{digest}\t{len(text)}\n")
            n += 1
    tmp.replace(path)
    return n


def registry_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as f:
        return {line.split("\t", 1)[0] for line in f if line.strip()}
