"""What a generic-loop agent sees of the corpus.

``native``: corpus ids are shown as-is (SearchSwarm sees them as URLs); snippets are BM25 windows
picked by the snippet selector; reads return the document text.

``sid``: the windowed document cache layer. One ``DocumentCache`` family per team (shared six-digit
model-facing ids, minted from a team-seeded ``IdStream``), one forked cache per agent (its own seen
ledger, so text already shown renders as ``[seen: "#a:b"]``), ranged reads ``id#start:end``.
The minting order is persisted, so a recovered team re-mints exactly the same ids.
"""

from __future__ import annotations

import hashlib
import itertools
import re
import threading
from typing import Any

from sid import DocumentCache, parse_rendered_model_facing_id
from sid.id_stream import IdStream

from .corpus import CorpusClient
from .profiles import AgentProfile, render
from .store import TeamStore

TEXT, TITLE = "text", "title"
_TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)


def parse_doc(raw: str) -> dict[str, str]:
    """Splits YAML front matter (``---`` ... ``---``) off a corpus document and keeps its title.
    Wikipedia passages (wiki18-v1) instead open with a quoted title line: ``"Title"\\ntext``."""
    title, body = "", raw
    head, sep, rest = raw.partition("\n")
    if sep and len(head) >= 2 and head.startswith('"') and head.endswith('"') and rest.strip():
        title, body = head[1:-1].strip(), rest
    elif raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            front = raw[3:end]
            body = raw[end + 4 :].lstrip("\n")
            m = _TITLE.search(front)
            if m:
                title = m.group(1).strip().strip("'\"")
    doc = {TEXT: body.strip() or raw.strip()}
    if title:
        doc[TITLE] = title
    return doc


def bm25_window(query: str, text: str, size: int) -> str:
    if not text:
        return ""
    try:
        a, b = DocumentCache.snippet_fn(query, text, size)
    except Exception:  # noqa: BLE001 - selector failures fall back to the head of the document
        a, b = 0, min(len(text), 400)
    prefix = "... " if a > 0 else ""
    suffix = " ..." if b < len(text) else ""
    return prefix + text[a:b].strip() + suffix


class TeamDocs:
    """Team-wide document state: fetched documents, the sid id family and every id any agent saw."""

    def __init__(self, team: str, store: TeamStore, corpus: CorpusClient) -> None:
        self.team = team
        self.store = store
        self.corpus = corpus
        self.lock = threading.RLock()
        self.docs: dict[str, dict[str, str]] = {}
        self.known: dict[str, None] = {}
        seed = int(hashlib.sha256(team.encode()).hexdigest()[:12], 16)
        self.root = DocumentCache(language="english", range_mode="lenient")
        self.root.model_facing_id_stream = IdStream(seed=seed)
        self.order: list[str] = []
        for data_id in store.docmap(team):
            self._bind(data_id)

    def _bind(self, data_id: str) -> str:
        """Mints the next id for ``data_id`` without needing its text (used for recovery)."""
        stream = self.root.model_facing_id_stream
        mfid = next(stream)
        with self.root._id_mapping_lock:
            self.root._add_mapping(data_id, mfid)
        self.order.append(data_id)
        return mfid

    def fetch(self, ids: list[str], fallback: dict[str, str] | None = None) -> None:
        missing = [i for i in dict.fromkeys(ids) if i not in self.docs]
        if missing:
            texts = self.corpus.docs(missing)
            with self.lock:
                for i in missing:
                    raw = texts.get(i) or (fallback or {}).get(i) or ""
                    self.docs[i] = parse_doc(raw) if raw else {TEXT: ""}
        with self.lock:
            for i in ids:
                if self.docs[i].get(TEXT):
                    self.known.setdefault(i, None)

    def add_sid(self, data_id: str) -> str:
        """The model-facing id of ``data_id`` (minting and persisting one if new)."""
        with self.lock:
            doc = self.docs[data_id]
            if data_id not in self.root._to_model_facing_id:
                ordinal = len(self.order)
                mfid = self._bind(data_id)
                self.store.docmap_add(self.team, ordinal, data_id)
            else:
                mfid = self.root.to_model_facing_id(data_id)
            if data_id not in self.root and doc.get(TEXT):
                self.root.add_document(data_id, doc)
            return mfid

    def title(self, data_id: str) -> str:
        return self.docs.get(data_id, {}).get(TITLE, "")


class AgentDocs:
    """One agent's view: formats search and read results and maps ids in reports back to corpus ids."""

    def __init__(self, team_docs: TeamDocs, profile: AgentProfile, seen: dict[str, list[list[int]]] | None = None) -> None:
        self.team = team_docs
        self.profile = profile
        self.mode = profile.doc_view
        self.read_order: dict[str, None] = {}
        self.seen_order: dict[str, None] = {}
        self.cache: DocumentCache | None = None
        if self.mode == "sid":
            self.cache = team_docs.root.fork(1)[0]
            for data_id, spans in (seen or {}).items():
                self.cache.seen_ledger[data_id] = [tuple(s) for s in spans]  # type: ignore[misc]

    # -- forking

    def seen_snapshot(self) -> dict[str, list[list[int]]]:
        if self.cache is None:
            return {}
        with self.cache._seen_lock:
            return {k: [list(s) for s in v] for k, v in self.cache.seen_ledger.items() if v}

    # -- search

    def search(
        self,
        queries: list[str],
        limit: int | None = None,
        snippet_size: int | None = None,
        limits: list[int | None] | None = None,
    ) -> tuple[str, list[str]]:
        """``limits``: per-query result counts (falling back to ``limit``)."""
        cfg = self.profile.search
        size = max(1, min(int(snippet_size or cfg.snippet_size), cfg.max_snippet_size))
        blocks: list[str] = []
        found: list[str] = []
        for n, query in enumerate(queries):
            query = str(query).strip()
            if not query:
                continue
            want = (limits[n] if limits and n < len(limits) else None) or limit
            k = max(1, min(int(want or cfg.default_limit), cfg.max_limit))
            hits = self.team.corpus.search(query, k)
            ids = [h["doc_id"] for h in hits]
            self.team.fetch(ids, {h["doc_id"]: h["snippet"] for h in hits})
            found += ids
            for i in ids:
                self.seen_order.setdefault(i, None)
            blocks.append(self._format_search(query, ids, size))
        joiner = cfg.joiner if cfg.format in ("searchswarm", "wideseek") else "\n\n"
        return joiner.join(blocks) if blocks else "No query given.", found

    def _format_search(self, query: str, ids: list[str], size: int) -> str:
        cfg = self.profile.search
        if cfg.format == "wideseek":
            entries = []
            for n, data_id in enumerate(ids, start=1):
                doc = self.team.docs[data_id]
                body = " ".join(p for p in (doc.get(TITLE, ""), bm25_window(query, doc.get(TEXT, ""), size)) if p)
                entries.append(f"[Doc {n}]({cfg.url_prefix}{data_id}):\n{body}")
            text = "\n\n".join(entries) if entries else "No search results are found."
            return render(cfg.header, query=query, n=len(entries)) + text
        if cfg.format == "searchswarm":
            if not ids:
                return f"No results found for '{query}'. Try with a more general query."
            entries = []
            for n, data_id in enumerate(ids, start=1):
                doc = self.team.docs[data_id]
                snippet = bm25_window(query, doc.get(TEXT, ""), size)
                head = f"{n}. [{doc.get(TITLE) or data_id}]({data_id})"
                entries.append(f"{head}\n\n{snippet}" if snippet else head)
            return render(cfg.header, query=query, n=len(entries)) + "\n" + "\n\n".join(entries)
        if self.cache is None:
            lines = [f"Results for '{query}':"]
            for data_id in ids:
                doc = self.team.docs[data_id]
                lines.append(f'<doc id="{data_id}" title="{doc.get(TITLE, "")}">\n{bm25_window(query, doc.get(TEXT, ""), size)}\n</doc>')
            return "\n".join(lines) if ids else f"Results for '{query}': none."
        views = []
        for data_id in ids:
            doc = self.team.docs[data_id]
            self.team.add_sid(data_id)
            if not doc.get(TEXT):
                continue
            fields = [TITLE, TEXT] if TITLE in doc else [TEXT]
            view = self.cache.apply_snippet(data_id, TEXT, query, snippet_size=size, display_fields=fields)
            self.cache.update_seen(view)  # type: ignore[arg-type]
            views.append(view.render_xml())
        if not views:
            return f"Results for '{query}': none."
        return f"Results for '{query}':\n" + "\n".join(views)

    # -- read

    def read(self, refs: list[str], goal: str | None = None, goals: list[str | None] | None = None) -> tuple[str, list[str]]:
        """``goals``: per-reference information goals (falling back to ``goal``)."""
        cfg = self.profile.search
        out: list[str] = []
        found: list[str] = []
        for n, ref in enumerate(refs):
            ref = str(ref).strip()
            if goals and n < len(goals) and goals[n]:
                goal = goals[n]
            if self.cache is None:
                data_id = self._strip_prefix(ref)
                self.team.fetch([data_id])
                text = self.team.docs[data_id].get(TEXT, "")
                if not text:
                    if cfg.format == "wideseek":
                        out.append(render(cfg.read_header, id=ref) + "No More Information is Found for this URL.")
                    else:
                        out.append(f"Error fetching {ref}: no such document in the collection.")
                    continue
                found.append(data_id)
                self.read_order.setdefault(data_id, None)
                body = text[: cfg.read_max_chars]
                if cfg.format == "wideseek":
                    title = self.team.title(data_id)
                    out.append(render(cfg.read_header, id=ref) + (f"{title}\n{body}" if title else body))
                elif cfg.format == "searchswarm":
                    out.append(
                        f"The useful information in {ref} for user goal {goal or ''} as follows: \n\n"
                        f"Evidence in page: \n{body}\n\n"
                    )
                else:
                    out.append(render(cfg.read_header, id=ref) + body)
                continue
            try:
                mfid, span = parse_rendered_model_facing_id(ref)
            except ValueError as exc:
                out.append(f"error: {exc}")
                continue
            if not self.team.root.contains_model_facing_id(mfid):
                out.append(f"error: unknown document id {mfid!r}; use an id from your search results")
                continue
            data_id = self.team.root.to_data_id(mfid)
            self.team.fetch([data_id])
            self.team.add_sid(data_id)
            text = self.team.docs[data_id].get(TEXT, "")
            if not text:
                out.append(f"error: document {mfid} has no text")
                continue
            start, end = span if span is not None else (0, len(text))
            try:
                start, end = self.cache.resolve_char_range(data_id, TEXT, (start, end))
            except ValueError as exc:
                out.append(f"error: {exc}")
                continue
            end = min(end, start + cfg.read_max_chars)
            doc = self.team.docs[data_id]
            fields = [TITLE, TEXT] if TITLE in doc else [TEXT]
            view = self.cache.get_single_span_document_view(data_id, TEXT, (start, end), display_fields=fields)
            self.cache.update_seen(view)  # type: ignore[arg-type]
            found.append(data_id)
            self.read_order.setdefault(data_id, None)
            out.append(view.render_xml())
        joiner = "\n=======\n" if cfg.format == "searchswarm" else "\n\n"
        return joiner.join(out).strip() if out else "No ids given.", found

    # -- reports

    def _strip_prefix(self, ref: str) -> str:
        prefix = self.profile.search.url_prefix
        return ref.removeprefix(prefix) if prefix else ref

    def to_data_id(self, model_id: str) -> str | None:
        ref = str(model_id).strip().strip("'\"")
        if self.cache is None:
            ref = self._strip_prefix(ref)
            return ref if ref in self.team.known else None
        try:
            mfid, _ = parse_rendered_model_facing_id(ref)
        except ValueError:
            return None
        return self.team.root.to_data_id(mfid) if self.team.root.contains_model_facing_id(mfid) else None

    def to_model_id(self, data_id: str) -> str:
        if self.cache is None:
            return data_id
        return self.team.add_sid(data_id)

    def resolve(self, model_ids: list[Any]) -> tuple[list[str], list[str]]:
        valid: dict[str, None] = {}
        invalid: list[str] = []
        for raw in model_ids:
            data_id = self.to_data_id(str(raw))
            if data_id is None:
                invalid.append(str(raw))
            else:
                valid.setdefault(data_id, None)
        return list(valid), invalid

    def ids_in_text(self, text: str) -> list[str]:
        """Corpus ids mentioned in free text, in order of first mention (team-wide known ids only)."""
        hits: list[tuple[int, str]] = []
        if self.cache is None:
            with self.team.lock:
                known = list(self.team.known)
            if self.profile.search.url_prefix:
                text = text.replace(self.profile.search.url_prefix, " ")
            for data_id in known:
                m = re.search(r"(?<![\w/.-])" + re.escape(data_id) + r"(?![\w-])", text)
                if m:
                    hits.append((m.start(), data_id))
        else:
            for m in re.finditer(r"(?<!\d)(\d{6})(?:#-?\d+:-?\d+)?(?!\d)", text):
                data_id = self.to_data_id(m.group(1))
                if data_id is not None:
                    hits.append((m.start(), data_id))
        out: dict[str, None] = {}
        for _, data_id in sorted(hits):
            out.setdefault(data_id, None)
        return list(out)

    def pad(
        self, ranked: list[str], kinds: list[str], limit: int, children: dict[str, list[list[str]]] | None = None
    ) -> list[str]:
        """``children``: per pad kind (child_cited, child_read, child_seen), one id list per child."""
        out = dict.fromkeys(ranked)
        for kind in kinds:
            if kind.startswith("child_"):
                lists = (children or {}).get(kind, [])
                source: Any = (i for row in itertools.zip_longest(*lists) for i in row if i is not None)
            else:
                source = self.read_order if kind == "read" else self.seen_order
            for data_id in source:
                if len(out) >= limit:
                    break
                out.setdefault(data_id, None)
        return list(out)[:limit]
