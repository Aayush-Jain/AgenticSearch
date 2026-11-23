from __future__ import annotations

import hashlib
import io
import json
import queue
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from .config import REPO_ROOT

PYSERINI_CATALOG_URL = "https://raw.githubusercontent.com/castorini/prebuilt-indexes/"
PYSERINI_CATALOG_CACHE = REPO_ROOT / "data" / "pyserini-catalog"


@contextmanager
def _cached_pyserini_catalog() -> Iterator[None]:
    """Pyserini downloads its prebuilt-index catalog (JSON at a pinned commit) on import. Serve it
    from a local copy, filled on the first online start, so search-svc can restart offline."""
    real = urllib.request.urlopen

    def urlopen(url, *args, **kwargs):  # type: ignore[no-untyped-def]
        full = url if isinstance(url, str) else url.full_url
        if not full.startswith(PYSERINI_CATALOG_URL):
            return real(url, *args, **kwargs)
        path = PYSERINI_CATALOG_CACHE / full.removeprefix(PYSERINI_CATALOG_URL)
        if not path.exists():
            with real(url, *args, **kwargs) as r:
                data = r.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".tmp").write_bytes(data)
            path.with_suffix(".tmp").replace(path)
        return io.BytesIO(path.read_bytes())

    urllib.request.urlopen = urlopen
    try:
        yield
    finally:
        urllib.request.urlopen = real


class Backend(Protocol):
    doc_count: int
    fingerprint: str
    name: str

    def search(self, query: str, k: int) -> list[tuple[str, float]]: ...

    def text(self, doc_id: str) -> str | None: ...


def index_fingerprint(index_path: Path) -> str:
    entries = sorted(
        (p.name, p.stat().st_size) for p in index_path.iterdir() if p.is_file() and p.name != "write.lock"
    )
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def decode_raw(raw: str | None, field: str = "contents") -> str | None:
    """Stored raw JSON -> document text. Wikipedia passage indexes (DPR ``wikipedia-dpr-100w``) store
    ``contents`` as ``"Title"\\ntext``; indexes that store ``title`` and ``text`` separately get the
    same form, so the gateway's document view can read the title back."""
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(data, dict):
        return raw
    text = data.get(field) or data.get("contents")
    if text:
        return str(text)
    if data.get("text") is not None:
        title = str(data.get("title") or "").strip()
        return f'"{title}"\n{data["text"]}' if title else str(data["text"])
    return ""


class LuceneBackend:
    """Pyserini BM25 (Lucene) over a frozen index with stored raw documents.

    ``searchers`` > 1 opens the index that many times; each searcher is used by one request at a
    time, so up to that many searches run in parallel (the GPU box serves 16 teams at once)."""

    name = "pyserini-bm25"

    def __init__(self, index_path: Path, contents_field: str = "contents", searchers: int = 1) -> None:
        with _cached_pyserini_catalog():
            from pyserini.search.lucene import LuceneSearcher

        self._pool: queue.SimpleQueue[object] = queue.SimpleQueue()
        for _ in range(max(1, searchers)):
            self._pool.put(LuceneSearcher(str(index_path)))
        self._field = contents_field
        first = self._pool.get()
        self.doc_count = int(first.num_docs)  # type: ignore[attr-defined]
        self._pool.put(first)
        self.fingerprint = index_fingerprint(index_path)
        self.bm25 = {"k1": 0.9, "b": 0.4}  # Pyserini defaults

    @contextmanager
    def _searcher(self) -> Iterator[Any]:
        searcher = self._pool.get()
        try:
            yield searcher
        finally:
            self._pool.put(searcher)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not query.strip():
            return []
        with self._searcher() as s:
            hits = s.search(query, k)
        return [(h.docid, float(h.score)) for h in hits]

    def _decode(self, raw: str | None) -> str | None:
        return decode_raw(raw, self._field)

    def text(self, doc_id: str) -> str | None:
        with self._searcher() as s:
            doc = s.doc(doc_id)
        return None if doc is None else self._decode(doc.raw())

    def iter_docs(self) -> Iterator[tuple[str, str]]:
        for i in range(self.doc_count):
            with self._searcher() as s:
                doc = s.doc(i)
            yield doc.docid(), self._decode(doc.raw()) or ""
