"""Reciprocal rank fusion over worker rankings, keyed on canonical IDs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sid_contracts import FusedItem, RankedChunk


def stable_unique(chunks: Sequence[RankedChunk]) -> list[RankedChunk]:
    """Keep the first occurrence of each canonical ID, preserving rank order."""
    seen: set[str] = set()
    out: list[RankedChunk] = []
    for c in sorted(chunks, key=lambda c: c.rank):
        if c.canonical_id not in seen:
            seen.add(c.canonical_id)
            out.append(c)
    return out


def rrf(rankings: Mapping[str, Sequence[RankedChunk]], k: int = 60, depth: int = 10) -> list[FusedItem]:
    """score(d) = sum over lists of 1 / (k + rank_in_list); ties broken by canonical ID."""
    scores: dict[str, float] = {}
    sources: dict[str, list[str]] = {}
    first: dict[str, RankedChunk] = {}
    for source in sorted(rankings):
        for position, chunk in enumerate(stable_unique(rankings[source]), start=1):
            cid = chunk.canonical_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + position)
            sources.setdefault(cid, []).append(source)
            first.setdefault(cid, chunk)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))[:depth]
    return [
        FusedItem(
            rank=i,
            canonical_id=cid,
            chunk_id=first[cid].chunk_id,
            doc_id=first[cid].doc_id,
            score=scores[cid],
            sources=sources[cid],
            text=first[cid].text,
        )
        for i, cid in enumerate(order, start=1)
    ]
