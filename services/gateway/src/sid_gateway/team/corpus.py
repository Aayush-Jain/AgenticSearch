"""Corpus access for team agents.

``search_json`` is the harness ``SearchClient`` call (T-Search agents keep the exact upstream
``HttpSearchClient`` path); ``search`` parses the same result; ``docs`` fetches full text for
reads and for the sid document view.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import Any, Protocol

import httpx

DOC_MAX_TOKENS = 32768


class CorpusClient(Protocol):
    def search_json(self, query: str, top_k: int) -> str: ...

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]: ...

    def docs(self, ids: list[str]) -> dict[str, str | None]: ...


def parse_hits(raw: str) -> list[dict[str, Any]]:
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return []
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("docid"):
            out.append({"doc_id": str(item["docid"]), "snippet": str(item.get("snippet") or ""), "score": item.get("score", 0.0)})
    return out


class HttpCorpus:
    def __init__(self, harness_search: Any, base_url: str, timeout_s: float, cache_size: int = 512) -> None:
        self._harness = harness_search
        self._base = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout_s)
        self._cache: OrderedDict[str, str | None] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def search_json(self, query: str, top_k: int) -> str:
        out: str = self._harness.search(query, top_k)
        return out

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        return parse_hits(self.search_json(query, top_k))

    def docs(self, ids: list[str]) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        with self._lock:
            for i in dict.fromkeys(ids):
                if i in self._cache:
                    out[i] = self._cache[i]
        missing = [i for i in dict.fromkeys(ids) if i not in out]
        for start in range(0, len(missing), 100):
            batch = missing[start : start + 100]
            r = self._client.post(f"{self._base}/docs", json={"ids": batch, "max_tokens": DOC_MAX_TOKENS})
            r.raise_for_status()
            with self._lock:
                for d in r.json()["docs"]:
                    text = d["text"] if d["found"] else None
                    out[d["doc_id"]] = text
                    self._cache[d["doc_id"]] = text
                    self._cache.move_to_end(d["doc_id"])
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return {i: out.get(i) for i in ids}

    def close(self) -> None:
        self._client.close()
