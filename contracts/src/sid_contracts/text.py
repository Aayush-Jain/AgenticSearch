"""Text helpers shared by the coordinator (D1/D2) and the gateway team runtime (spawned agents)."""

from __future__ import annotations

import re

D_QUERY_TEMPLATE_ID = "d-query-v1"
D_QUERY_TEMPLATE = "{question}\n\nSearch focus for this agent: {focus}"

_STOP = frozenset(
    "a an and are as at be by for from in into is it of on or that the this to was were which who whom whose with"
    " find search identify documents document about any all its their".split()
)


def d_query(question: str, focus: str) -> str:
    return D_QUERY_TEMPLATE.format(question=question, focus=focus)


def signature(text: str) -> frozenset[str]:
    return frozenset(t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def is_duplicate(focus: str, existing: list[str], threshold: float) -> bool:
    sig = signature(focus)
    return any(jaccard(sig, signature(e)) >= threshold for e in existing)
