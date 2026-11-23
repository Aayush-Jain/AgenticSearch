from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sid_search.app import Corpus, build_corpus, create_app
from sid_search.config import REPO_ROOT, CorpusSpec, ServiceConfig, load_config
from sid_search.registry import load_ids
from sid_search.snippets import SnippetBounder

TOKENIZER = REPO_ROOT / "models" / "tsearch-tokenizer.json"
CONFIG = REPO_ROOT / "configs" / "corpora.yaml"

pytestmark = pytest.mark.skipif(not TOKENIZER.exists(), reason="T-Search tokenizer not downloaded")


class FakeBackend:
    name = "fake"
    fingerprint = "f" * 64

    def __init__(self, n: int = 200) -> None:
        self.docs = {f"d{i}": ("word " * (40 + 300 * (i % 3))).strip() for i in range(n)}
        self.doc_count = n
        self.calls = 0

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        self.calls += 1
        if not query.strip():
            return []
        return [(f"d{i}", float(len(self.docs) - i)) for i in range(min(k, len(self.docs)))]

    def text(self, doc_id: str) -> str | None:
        return self.docs.get(doc_id)


@pytest.fixture(scope="module")
def snippets() -> SnippetBounder:
    return SnippetBounder(TOKENIZER, 512)


@pytest.fixture
def fake(snippets: SnippetBounder, tmp_path: Path) -> tuple[TestClient, FakeBackend]:
    spec = CorpusSpec("toy-v1", "toy:1", tmp_path / "idx", tmp_path / "registry.tsv")
    config = ServiceConfig(TOKENIZER, 512, max_top_k=50, max_rank_k=1000, corpora={"toy-v1": spec})
    backend = FakeBackend()
    corpora = {"toy-v1": build_corpus(spec, backend, snippets)}
    return TestClient(create_app(config, snippets, corpora=corpora)), backend


def test_snippet_bounding(snippets: SnippetBounder) -> None:
    assert snippets.bound("short text") == "short text"
    long = "alpha beta gamma delta " * 400
    cut = snippets.bound(long)
    assert long.startswith(cut)
    assert snippets.count(cut) == 512
    assert snippets.count(snippets.bound(long, 64)) == 64


def test_wire_contract_and_clamp(fake: tuple[TestClient, FakeBackend]) -> None:
    client, _ = fake
    body = client.post("/corpora/toy-v1/search", json={"query": "q", "top_k": 500}).json()
    assert list(body) == ["result"]
    assert len(body["result"]) == 50
    assert set(body["result"][0]) == {"doc_id", "snippet", "score"}
    default = client.post("/corpora/toy-v1/search", json={"query": "q"}).json()
    assert len(default["result"]) == 5
    assert client.post("/corpora/toy-v1/search", json={"query": "  ", "top_k": 5}).json() == {"result": []}


def test_snippets_bounded_and_cached(fake: tuple[TestClient, FakeBackend], snippets: SnippetBounder) -> None:
    client, backend = fake
    first = client.post("/corpora/toy-v1/search", json={"query": "q", "top_k": 10}).json()
    assert all(snippets.count(h["snippet"]) <= 512 for h in first["result"])
    assert any(snippets.count(h["snippet"]) == 512 for h in first["result"])
    calls = backend.calls
    assert client.post("/corpora/toy-v1/search", json={"query": "q", "top_k": 10}).json() == first
    assert backend.calls == calls
    assert client.get("/stats").json()["cache_hits"] == 1


def test_rank_docs_info_and_errors(fake: tuple[TestClient, FakeBackend]) -> None:
    client, _ = fake
    ranked = client.post("/corpora/toy-v1/rank", json={"query": "q", "top_k": 1000}).json()["result"]
    assert len(ranked) == 200 and ranked[0]["doc_id"] == "d0"
    docs = client.post("/corpora/toy-v1/docs", json={"ids": ["d1", "nope"], "max_tokens": 32}).json()["docs"]
    assert docs[0]["found"] and not docs[1]["found"]
    info = client.get("/corpora/toy-v1/info").json()
    assert info["corpus_id"] == "toy-v1" and info["snippet_policy"]["max_tokens"] == 512
    assert client.post("/corpora/missing/search", json={"query": "q"}).status_code == 404
    assert client.post("/corpora/toy-v1/rank", json={"query": "q", "top_k": 5000}).status_code == 422


FIXED_QUERIES = [
    "vitamin D supplementation and bone fractures",
    "CRISPR off-target effects",
    "BRCA1 mutation breast cancer risk",
    "microRNA regulation of insulin secretion",
    "statins reduce cardiovascular mortality",
    "gut microbiome obesity",
    "T cell exhaustion PD-1",
    "malaria artemisinin resistance",
    "aspirin colorectal cancer prevention",
    "stem cell niche hematopoiesis",
]


def _real_corpus(cid: str) -> tuple[TestClient, set[str], SnippetBounder]:
    config = load_config(CONFIG)
    spec = config.corpora[cid]
    if not spec.index_path.exists() or not spec.registry.exists():
        pytest.skip(f"{cid} index not prepared")
    snippets = SnippetBounder(config.tokenizer, config.max_snippet_tokens)
    from sid_search.backend import LuceneBackend

    corpora: dict[str, Corpus] = {cid: build_corpus(spec, LuceneBackend(spec.index_path), snippets)}
    return TestClient(create_app(config, snippets, corpora=corpora)), load_ids(spec.registry), snippets


@pytest.mark.parametrize("cid", ["scifact-v1", "bcp-v1"])
def test_fixed_queries_return_only_registry_ids(cid: str) -> None:
    client, ids, snippets = _real_corpus(cid)
    info = client.get(f"/corpora/{cid}/info").json()
    assert info["doc_count"] == len(ids)
    for q in FIXED_QUERIES:
        hits = client.post(f"/corpora/{cid}/search", json={"query": q, "top_k": 10}).json()["result"]
        assert len(hits) == 10, q
        assert {h["doc_id"] for h in hits} <= ids
        assert all(h["snippet"] and snippets.count(h["snippet"]) <= 512 for h in hits)
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True)
