"""Deep follow-up assessment (variants with ``deep_assess``).

The coordinator splits the question into clues, reads the top fused documents in chunks and records
which clues each chunk supports (with a quote), then decides on the follow-up from that coverage and
the agents' own notes (focus, covered and unresolved concepts, save reasons).
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from sid_contracts import AssessDecision

from .coordinator import CoordinatorCall, DeepCoordinator
from .retry import SearchUnavailable, request_with_retry
from .variants import DeepAssess

# --------------------------------------------------------------------------- documents


class DocSource(Protocol):
    async def texts(self, corpus_id: str, doc_ids: list[str], max_tokens: int) -> dict[str, str]: ...


class SearchDocs:
    """Document text from search-svc (``POST /corpora/{id}/docs``)."""

    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None, max_unavailable_s: float = 600.0) -> None:
        self._base = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
        self._max_unavailable_s = max_unavailable_s

    async def texts(self, corpus_id: str, doc_ids: list[str], max_tokens: int) -> dict[str, str]:
        body = {"ids": doc_ids, "max_tokens": max_tokens}
        r = await request_with_retry(
            lambda: self._client.post(f"{self._base}/corpora/{corpus_id}/docs", json=body),
            "search-svc",
            SearchUnavailable,
            self._max_unavailable_s,
        )
        r.raise_for_status()
        return {d["doc_id"]: d["text"] for d in r.json()["docs"] if d["found"]}

    async def aclose(self) -> None:
        await self._client.aclose()


class FakeDocs:
    def __init__(self, texts: dict[str, str]) -> None:
        self._texts = texts
        self.calls: list[list[str]] = []

    async def texts(self, corpus_id: str, doc_ids: list[str], max_tokens: int) -> dict[str, str]:
        self.calls.append(list(doc_ids))
        return {d: self._texts[d] for d in doc_ids if d in self._texts}


_TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)
_WORD = re.compile(r"\S+")
_TERM = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the and for with from that this which who whom whose what when where how its his her their they "
    "she than then into over after before between during was were been are has had have not but also".split()
)


def split_front_matter(raw: str) -> tuple[str, str]:
    """(title, body) of a corpus document with optional YAML front matter."""
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            m = _TITLE.search(raw[3:end])
            return (m.group(1).strip().strip("'\"") if m else ""), raw[end + 4 :].lstrip("\n")
    return "", raw


def _terms(text: str) -> set[str]:
    return {t for t in _TERM.findall(text.lower()) if len(t) > 2 and t not in _STOP}


def chunk_text(text: str, words: int, keep: int, query: str) -> list[str]:
    """``text`` cut into runs of ``words`` words (line breaks kept). A longer text keeps the ``keep``
    chunks sharing the most distinct terms with ``query``, in document order."""
    spans = [m.span() for m in _WORD.finditer(text)]
    parts = [text[spans[i][0] : spans[min(i + words, len(spans)) - 1][1]] for i in range(0, len(spans), words)]
    if len(parts) <= keep:
        return parts
    q = _terms(query)
    best = sorted(range(len(parts)), key=lambda i: (-len(q & _terms(parts[i])), i))[:keep]
    return [parts[i] for i in sorted(best)]


# --------------------------------------------------------------------------- prompt blocks


def coverage_block(clues: list[str], support: dict[int, dict[str, str]], quotes_per_clue: int = 3) -> str:
    lines = []
    for i, clue in enumerate(clues, 1):
        hits = list(support.get(i, {}).items())[:quotes_per_clue]
        if hits:
            lines.append(f"{i}. {clue}\n   Supported: " + "; ".join(f'[doc {d}] "{q}"' for d, q in hits))
        else:
            lines.append(f"{i}. {clue}\n   NOT SUPPORTED by any document read")
    return "\n".join(lines)


def agents_block(tasks: list[dict[str, Any]], results: dict[str, dict[str, Any]], items: int = 8) -> str:
    lines = []
    for t in tasks:
        lines.append(f"- Focus: {t.get('focus') or '(the original question)'}")
        r = results.get(t["task_id"])
        if r is None:
            lines.append("  (no result)")
            continue
        if r.get("covered_concepts"):
            lines.append("  Covered: " + "; ".join(r["covered_concepts"][:items]))
        lines.append("  Unresolved: " + ("; ".join(r.get("unresolved_concepts", [])[:items]) or "none reported"))
        reasons = [f"[doc {c['doc_id']}] {c['reason'][:200]}" for c in r.get("ranked", [])[:5] if c.get("reason")]
        if reasons:
            lines.append("  Saved documents: " + " | ".join(reasons))
    return "\n".join(lines)


# --------------------------------------------------------------------------- assessment


@dataclass
class Reading:
    decision: AssessDecision | None
    calls: list[CoordinatorCall] = field(default_factory=list)
    event: dict[str, Any] = field(default_factory=dict)
    no_clues: bool = False


async def deep_assess(
    coordinator: DeepCoordinator,
    docs: DocSource,
    settings: DeepAssess,
    corpus_id: str,
    question: str,
    fused: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    remaining: int,
) -> Reading:
    clues, call = await coordinator.clues(question)
    if clues is None:
        return Reading(None, [call], {"error": call.error}, no_clues=True)
    calls = [call]
    doc_ids = list(dict.fromkeys(f["doc_id"] for f in fused))[: settings.docs]
    texts = await docs.texts(corpus_id, doc_ids, settings.doc_tokens) if doc_ids else {}
    query = " ".join([question, *clues])
    jobs: list[tuple[str, str, str]] = []
    for doc_id in doc_ids:
        raw = texts.get(doc_id) or next((f.get("text", "") for f in fused if f["doc_id"] == doc_id), "")
        title, body = split_front_matter(raw)
        jobs += [(doc_id, title, part) for part in chunk_text(body, settings.chunk_words, settings.max_chunks, query)]

    sem = asyncio.Semaphore(settings.parallel)

    async def read(job: tuple[str, str, str]) -> tuple[dict[str, Any] | None, CoordinatorCall]:
        async with sem:
            return await coordinator.read(question, clues, *job)

    reads = await asyncio.gather(*(read(j) for j in jobs))
    support: dict[int, dict[str, str]] = {}
    names: dict[str, None] = {}
    failed = 0
    for (doc_id, _, _), (parsed, read_call) in zip(jobs, reads, strict=True):
        calls.append(read_call)
        if parsed is None:
            failed += 1
            continue
        for s in parsed["supported"]:
            support.setdefault(s["clue"], {}).setdefault(doc_id, s["quote"])
        for n in parsed["names"]:
            names.setdefault(n.strip(), None)

    decision, call = await coordinator.assess_deep(
        question,
        len(doc_ids),
        coverage_block(clues, support),
        ", ".join(list(names)[:12]) or "(none)",
        agents_block(tasks, results),
        remaining,
    )
    calls.append(call)
    event = {
        "clues": clues,
        "docs": doc_ids,
        "chunks": len(jobs),
        "read_failed": failed,
        "support": {str(i): sorted(v) for i, v in sorted(support.items())},
        "unsupported": [i for i in range(1, len(clues) + 1) if i not in support],
        "names": list(names)[:12],
    }
    return Reading(decision, calls, event)
