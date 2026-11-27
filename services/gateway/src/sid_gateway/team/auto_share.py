"""Evidence messages generated from an agent's own tool calls (collab.sources auto/both)."""

from __future__ import annotations

from collections.abc import Iterable

from .profiles import render

DEFAULTS = {
    "save": "saved after round {{round}}: {{chunks}}. Still open: {{unresolved}}. Next: {{next_goal}}",
    "finalize": "final ranking: {{chunks}}. Covered: {{covered}}. Still open: {{unresolved}}",
    "search": 'searched "{{query}}": {{chunks}}',
    "chunk": "{{chunk_id}} ({{reason}})",
    "report": "reported: {{chunks}}",
}


class AutoShare:
    def __init__(self, templates: dict[str, str] | None, top_n: int) -> None:
        self.t = {**DEFAULTS, **(templates or {})}
        self.top_n = top_n

    def _chunks(self, items: Iterable[tuple[str, str]]) -> str:
        parts = []
        for chunk_id, reason in list(items)[: self.top_n]:
            reason = " ".join(str(reason or "").split())[:160]
            parts.append(render(self.t["chunk"], chunk_id=chunk_id, reason=reason) if reason else chunk_id)
        return ", ".join(parts) if parts else "(none)"

    @staticmethod
    def _list(values: Iterable[str]) -> str:
        vals = [str(v) for v in values if str(v).strip()]
        return "; ".join(vals) if vals else "(none)"

    def save(self, round_no: int, saved: list[tuple[str, str]], unresolved: list[str], next_goal: str) -> str:
        return render(
            self.t["save"],
            round=round_no,
            chunks=self._chunks(saved),
            unresolved=self._list(unresolved),
            next_goal=" ".join(str(next_goal).split())[:300] or "(none)",
        )

    def finalize(self, ranked: list[tuple[str, str]], covered: list[str], unresolved: list[str]) -> str:
        return render(
            self.t["finalize"],
            chunks=self._chunks(ranked),
            covered=self._list(covered),
            unresolved=self._list(unresolved),
        )

    def search(self, query: str, hits: list[str]) -> str:
        return render(self.t["search"], query=query, chunks=self._chunks((h, "") for h in hits))

    def report(self, ids: list[str]) -> str:
        return render(self.t["report"], chunks=self._chunks((i, "") for i in ids))
