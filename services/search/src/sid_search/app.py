"""search-svc: frozen-corpus BM25 behind the upstream HttpSearchClient wire contract.

``POST /corpora/{id}/search`` returns ``{"result": [{"doc_id", "snippet", "score"}]}``, which the
harness's own ``HttpSearchClient`` maps to its ``search(query, top_k) -> str`` contract. Relevance
labels never enter this service.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException

from sid_contracts import (
    CorpusInfo,
    DocsRequest,
    DocsResponse,
    DocText,
    RankedDoc,
    RankRequest,
    RankResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)

from .backend import Backend, LuceneBackend
from .config import CorpusSpec, SearchSettings, ServiceConfig, load_config
from .registry import registry_sha256
from .snippets import SnippetBounder

log = logging.getLogger("sid_search")


class LRU:
    def __init__(self, size: int) -> None:
        self._size = size
        self._data: OrderedDict[tuple[str, str, int], list[SearchHit]] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, str, int]) -> list[SearchHit] | None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
            self.misses += 1
            return None

    def put(self, key: tuple[str, str, int], value: list[SearchHit]) -> None:
        with self._lock:
            self._data[key] = value
            if len(self._data) > self._size:
                self._data.popitem(last=False)


@dataclass
class Corpus:
    spec: CorpusSpec
    backend: Backend
    info: CorpusInfo


def build_corpus(spec: CorpusSpec, backend: Backend, snippets: SnippetBounder) -> Corpus:
    info = CorpusInfo(
        corpus_id=spec.corpus_id,
        version=spec.version,
        backend=backend.name,
        doc_count=backend.doc_count,
        index_fingerprint=backend.fingerprint,
        registry_sha256=registry_sha256(spec.registry),
        snippet_policy={
            "max_tokens": snippets.max_tokens,
            "tokenizer": "t-tech/T-Search@bf0b272e0f69921ec39040807336602758448099:tokenizer.json",
            "rule": "first N tokens of the stored document contents, cut on token offsets",
        },
        chunk_separator=spec.chunk_separator,
    )
    return Corpus(spec, backend, info)


def load_corpora(config: ServiceConfig, snippets: SnippetBounder) -> dict[str, Corpus]:
    corpora: dict[str, Corpus] = {}
    for cid, spec in config.corpora.items():
        if not spec.index_path.exists():
            log.warning("corpus %s skipped: no index at %s", cid, spec.index_path)
            continue
        backend = LuceneBackend(spec.index_path, spec.contents_field, spec.searchers)
        corpora[cid] = build_corpus(spec, backend, snippets)
        log.info("corpus %s loaded: %d docs", cid, corpora[cid].info.doc_count)
    return corpora


def create_app(
    config: ServiceConfig,
    snippets: SnippetBounder,
    corpora: dict[str, Corpus] | None = None,
    cache_size: int = 8192,
) -> FastAPI:
    app = FastAPI(title="search-svc", version="0.1.0")
    loaded = corpora if corpora is not None else load_corpora(config, snippets)
    cache = LRU(cache_size)

    def corpus(cid: str) -> Corpus:
        if cid not in loaded:
            raise HTTPException(404, f"unknown corpus {cid!r}")
        return loaded[cid]

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {"status": "ok", "corpora": sorted(loaded)}

    @app.get("/corpora")
    def list_corpora() -> list[CorpusInfo]:
        return [c.info for c in loaded.values()]

    @app.get("/corpora/{cid}/info")
    def info(cid: str) -> CorpusInfo:
        return corpus(cid).info

    @app.post("/corpora/{cid}/search")
    def search(cid: str, req: SearchRequest) -> SearchResponse:
        c = corpus(cid)
        k = max(1, min(req.top_k, config.max_top_k))
        key = (cid, req.query, k)
        cached = cache.get(key)
        if cached is None:
            cached = []
            for doc_id, score in c.backend.search(req.query, k):
                text = c.backend.text(doc_id) or ""
                cached.append(SearchHit(doc_id=doc_id, snippet=snippets.bound(text), score=score))
            cache.put(key, cached)
        return SearchResponse(result=cached)

    @app.post("/corpora/{cid}/rank")
    def rank(cid: str, req: RankRequest) -> RankResponse:
        c = corpus(cid)
        k = min(req.top_k, config.max_rank_k)
        return RankResponse(result=[RankedDoc(doc_id=d, score=s) for d, s in c.backend.search(req.query, k)])

    @app.post("/corpora/{cid}/docs")
    def docs(cid: str, req: DocsRequest) -> DocsResponse:
        c = corpus(cid)
        out = []
        for doc_id in req.ids:
            text = c.backend.text(doc_id)
            out.append(
                DocText(doc_id=doc_id, found=text is not None, text=snippets.bound(text, req.max_tokens) if text else "")
            )
        return DocsResponse(docs=out)

    @app.get("/stats")
    def stats() -> dict[str, int]:
        return {"cache_hits": cache.hits, "cache_misses": cache.misses}

    return app


def serve() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = SearchSettings()
    config = load_config(settings.config_path)
    snippets = SnippetBounder(config.tokenizer, config.max_snippet_tokens)
    app = create_app(config, snippets, cache_size=settings.cache_size)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
