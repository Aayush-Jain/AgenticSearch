"""External-agent baseline ("Astra"): Codex running a GPT model whose only source of documents is the
local BM25 tool, on the same queries as the ladder.

Modes:
    astra-1       one agent; spawning sub-agents makes the run invalid
    astra-n       may spawn sub-agents, at most ``max_agents`` in total counting itself
    astra-closed  no tools: the model answers from its own knowledge (how much it already knows)

Isolation. The user's Codex config is ignored (no personal MCP servers, plugins or memories), web
search is disabled (it runs on OpenAI's side, so only config can turn it off), there is no shell, the
sandbox is read-only, the working directory is an empty temp directory outside the repo, and the
session is ephemeral. The built-in tools that remain have no network or file access. Every run's
event log is audited, and a run that used anything outside the allowed tools is recorded as invalid.
Only the model calls leave the machine.

    sid-eval astra --experiment astra-dev --dataset bcp --slice dev:6-10
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from sid_contracts import stable_hash

from .datasets import EVAL_DATA, REPO_ROOT, Dataset
from .runner import _append, experiment_dir, read_results
from .slices import load_slice

log = logging.getLogger("sid_eval.astra")

MODES = ("astra-1", "astra-n", "astra-closed")
LOCKDOWN = {
    "web_search": '"disabled"',
    "features.shell_tool": "false",
    "features.memories": "false",
    "features.plugins": "false",
    "features.apps": "false",
    "features.image_generation": "false",
}
# Item types that would mean the agent reached past the BM25 tool.
FORBIDDEN_ITEMS = {"web_search", "command_execution", "file_change"}
# "codex" is Codex's own MCP resource listing; bm25 serves no resources.
ALLOWED_MCP_SERVERS = {"bm25", "codex"}

RETRIEVE_PROMPT = """Find the documents in the corpus that contain the evidence needed to answer the question below.

The search_corpus tool (BM25 over the corpus) is your only source of documents: every document ID you return must come from its results. You have at most {max_searches} searches. {agents}

When you are done, return the 10 most useful document IDs, most useful first, and your best short answer to the question.

Question:
{question}"""
SOLO = "Work alone: do not spawn or message other agents."
TEAM = (
    "Work as a team: spawn sub-agents with spawn_agent, at most {helpers}, so {total} agents in total including you. "
    "Give each a distinct line of search; use fewer only if the question offers a single line of search. Tell each "
    "that search_corpus is its only source, that it has at most {max_searches} searches, and that it must report "
    "document IDs with a reason for each. You also have at most {max_searches} searches yourself. Merge everything "
    "into one ranking."
)
CLOSED_PROMPT = """Answer the question below from your own knowledge. You have no tools and no documents; do not call any tool. Give your best guess even if unsure, and your confidence from 0 to 1.

Question:
{question}"""
RETRIEVE_SCHEMA = {
    "type": "object",
    "properties": {
        "doc_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
        "answer": {"type": "string"},
    },
    "required": ["doc_ids", "answer"],
    "additionalProperties": False,
}
CLOSED_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}
PROMPTS_HASH = stable_hash(
    {"retrieve": RETRIEVE_PROMPT, "solo": SOLO, "team": TEAM, "closed": CLOSED_PROMPT, "lockdown": LOCKDOWN}
)


@dataclass(frozen=True)
class AstraSpec:
    experiment_id: str
    dataset: str
    slice: str
    model: str = "gpt-6.1-sol"
    effort: str = "high"
    max_searches: int = 70  # per agent; ~p90 of T-Search sessions on dev (median 48, max 84)
    max_agents: int = 3
    deadline_s: float = 1800.0
    search_port: int = 8101  # a separate search-svc instance, so the ladder run is not slowed


def codex_version(codex: str) -> str:
    return subprocess.run([codex, "--version"], capture_output=True, text=True).stdout.strip()


def _toml(value: Any) -> str:
    return json.dumps(value)


def codex_command(codex: str, spec: AstraSpec, mode: str, workdir: Path, trace: Path) -> list[str]:
    schema, searches, registry = trace / "schema.json", trace / "searches.jsonl", trace / "agents.txt"
    cmd = [
        codex, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "--json",
        "-C", str(workdir), "-s", "read-only", "-m", spec.model, "--output-schema", str(schema),
        "-c", f"model_reasoning_effort={_toml(spec.effort)}",
    ]  # fmt: skip
    for key, value in LOCKDOWN.items():
        cmd += ["-c", f"{key}={value}"]
    if mode != "astra-closed":
        server_args = [
            "-m", "sid_eval.bm25_mcp", "--search", f"http://127.0.0.1:{spec.search_port}",
            "--corpus", CORPUS_OF_DATASET[spec.dataset], "--log", str(searches),
            "--max-searches", str(spec.max_searches), "--registry", str(registry),
            "--max-agents", str(1 if mode == "astra-1" else spec.max_agents),
        ]  # fmt: skip
        cmd += ["-c", f"mcp_servers.bm25.command={_toml(sys.executable)}", "-c", f"mcp_servers.bm25.args={_toml(server_args)}"]
    return cmd


CORPUS_OF_DATASET = {"bcp": "bcp-v1", "scifact": "scifact-v1", "opendev": "wiki18-v1", "opentrain": "wiki18-v1"}


def prompt_for(spec: AstraSpec, mode: str, question: str) -> str:
    if mode == "astra-closed":
        return CLOSED_PROMPT.format(question=question)
    agents = SOLO if mode == "astra-1" else TEAM.format(
        helpers=spec.max_agents - 1, total=spec.max_agents, max_searches=spec.max_searches
    )
    return RETRIEVE_PROMPT.format(max_searches=spec.max_searches, agents=agents, question=question)


def audit(events_path: Path) -> dict[str, Any]:
    """Final message, token usage, tool use and isolation violations from a Codex JSONL event log.

    The log covers the root agent only: Codex does not stream sub-agents' items. Sub-agents run in
    the same process under the same config (no web search, no shell), and their searches are in the
    BM25 server's log.
    """
    final, usage, errors, violations = None, Counter(), [], []
    items: Counter[str] = Counter()
    mcp: Counter[str] = Counter()
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("{"):
            continue
        event = json.loads(line)
        kind = event.get("type")
        if kind == "turn.completed":
            usage.update({k: v for k, v in (event.get("usage") or {}).items() if isinstance(v, int)})
        elif kind in ("turn.failed", "error"):
            errors.append(str(event.get("error") or event.get("message"))[:300])
        elif kind == "item.completed":
            item = event.get("item") or {}
            itype = item.get("type", "?")
            items[itype] += 1
            if itype == "agent_message":
                final = item.get("text")
            elif itype == "mcp_tool_call":
                mcp[f"{item.get('server')}.{item.get('tool')}"] += 1
                if item.get("server") not in ALLOWED_MCP_SERVERS:
                    violations.append(f"mcp:{item.get('server')}.{item.get('tool')}")
            elif itype in FORBIDDEN_ITEMS:
                violations.append(itype)
    return {
        "final": final,
        "usage": dict(usage),
        "errors": errors,
        "violations": violations,
        "items": dict(items),
        "mcp_calls": dict(mcp),
    }


def read_searches(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(_ARTICLES.sub(" ", text).split())


def answer_match(predicted: str | None, gold: str | None) -> bool | None:
    """Heuristic: normalized equality or containment either way (a model judge can replace it)."""
    if gold is None or predicted is None:
        return None
    p, g = normalize_answer(predicted), normalize_answer(gold)
    if not p or not g:
        return False
    return p == g or (len(g) >= 4 and g in p) or (len(p) >= 4 and p in g)


def gold_answers(dataset: str) -> dict[str, str]:
    out = {}
    for line in (EVAL_DATA / dataset / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("answer"):
            out[row["query_id"]] = row["answer"]
    return out


async def run_query(
    codex: str, spec: AstraSpec, mode: str, qid: str, question: str, gold: str | None, vdir: Path
) -> dict[str, Any]:
    trace = vdir / "traces" / qid
    if trace.exists():
        shutil.rmtree(trace)
    trace.mkdir(parents=True)
    (trace / "schema.json").write_text(json.dumps(CLOSED_SCHEMA if mode == "astra-closed" else RETRIEVE_SCHEMA))
    events, searches = trace / "events.jsonl", trace / "searches.jsonl"
    workdir = Path(tempfile.mkdtemp(prefix="astra-"))
    t0 = time.perf_counter()
    row: dict[str, Any] = {"query_id": qid, "variant": mode, "agent": "external", "model": spec.model}
    try:
        with events.open("w") as out, (trace / "stderr.txt").open("w") as err:
            proc = await asyncio.create_subprocess_exec(
                *codex_command(codex, spec, mode, workdir, trace),
                prompt_for(spec, mode, question),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
            )
            try:
                await asyncio.wait_for(proc.wait(), timeout=spec.deadline_s)
            except TimeoutError:
                proc.kill()
                await proc.wait()
                row["timeout"] = True
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    a = audit(events)
    calls = read_searches(searches)
    inits = [c for c in calls if c.get("event") == "init"]
    retrieved = list(dict.fromkeys(d for c in calls for d in c.get("doc_ids", [])))
    parsed: dict[str, Any] = {}
    try:
        parsed = json.loads(a["final"] or "")
    except json.JSONDecodeError:
        pass
    doc_ids = [str(d) for d in parsed.get("doc_ids", [])][:10]
    status = "ok" if parsed and not row.get("timeout") else "failed"
    if a["violations"]:
        status, doc_ids = "invalid", []
    row |= {
        "status": status,
        "doc_ids": doc_ids,
        "answer": parsed.get("answer"),
        "confidence": parsed.get("confidence"),
        "answer_match": answer_match(parsed.get("answer"), gold) if status != "invalid" else False,
        "retrieved_docids": retrieved,
        "unseen_ids": [d for d in doc_ids if d not in set(retrieved)],
        "search_calls": sum(1 for c in calls if "doc_ids" in c),
        "searches_by_agent": dict(Counter(str(c["agent"]) for c in calls if "doc_ids" in c)),
        "refused_searches": dict(Counter(c["refused"] for c in calls if c.get("refused"))),
        "ext_agents": max(1, sum(1 for c in inits if not c["over_cap"])),
        "agents_over_cap": sum(1 for c in inits if c["over_cap"]),
        "usage": a["usage"],
        "items": a["items"],
        "mcp_calls": a["mcp_calls"],
        "violations": a["violations"],
        "errors": a["errors"],
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
    }
    return row


def _write_spec(spec: AstraSpec, codex: str) -> None:
    exp_dir = experiment_dir(spec.experiment_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    _, slice_sha = load_slice(spec.dataset, spec.slice)
    body = asdict(spec) | {
        "kind": "external",
        "slice_sha256": slice_sha,
        "codex": codex_version(codex),
        "prompts_hash": PROMPTS_HASH,
    }
    path = exp_dir / "experiment.json"
    if path.exists():
        prior = json.loads(path.read_text())
        if prior != body:
            changed = sorted(k for k in body if prior.get(k) != body[k])
            raise SystemExit(f"experiment {spec.experiment_id} was created with different settings: {changed}")
    else:
        path.write_text(json.dumps(body, indent=2) + "\n")


class SearchInstance:
    """A dedicated search-svc on its own port for the duration of the run (reused if already up)."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.proc: subprocess.Popen[bytes] | None = None

    def _healthy(self) -> bool:
        try:
            return httpx.get(f"http://127.0.0.1:{self.port}/healthz", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def __enter__(self) -> SearchInstance:
        if self._healthy():
            return self
        env = os.environ | {"SEARCH_PORT": str(self.port)}
        logf = (REPO_ROOT / "logs" / f"search-svc-{self.port}.log").open("ab")
        self.proc = subprocess.Popen(
            [str(REPO_ROOT / "serving" / "start_search.sh")], env=env, stdout=logf, stderr=logf, start_new_session=True
        )
        for _ in range(120):
            if self._healthy():
                log.info("search-svc ready on :%d", self.port)
                return self
            if self.proc.poll() is not None:
                raise SystemExit(f"search-svc on :{self.port} exited; see logs/search-svc-{self.port}.log")
            time.sleep(2)
        raise SystemExit(f"search-svc on :{self.port} did not become ready")

    def __exit__(self, *exc: object) -> None:
        if self.proc is not None:
            os.killpg(self.proc.pid, 15)
            self.proc.wait(timeout=60)


async def run_astra(
    spec: AstraSpec, modes: list[str], ds: Dataset, concurrency: int, limit: int | None, retry_failed: bool
) -> None:
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        raise SystemExit(f"unknown modes {unknown}; choose from {MODES}")
    codex = shutil.which("codex") or "/opt/homebrew/bin/codex"
    _write_spec(spec, codex)
    ids, _ = load_slice(spec.dataset, spec.slice)
    ids = ids[:limit] if limit else ids
    gold = gold_answers(spec.dataset)
    jobs = []
    for mode in modes:
        vdir = experiment_dir(spec.experiment_id) / mode
        vdir.mkdir(parents=True, exist_ok=True)
        done = read_results(vdir / "results.jsonl")
        if retry_failed:
            done = {q: r for q, r in done.items() if r.get("status") == "ok" or r.get("status") == "invalid"}
        jobs += [(mode, q) for q in ids if q not in done]
    log.info("%s: %d runs to do (%s)", spec.experiment_id, len(jobs), ", ".join(modes))
    if not jobs:
        return
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(mode: str, qid: str) -> None:
        vdir = experiment_dir(spec.experiment_id) / mode
        async with sem:
            try:
                row = await run_query(codex, spec, mode, qid, ds.queries[qid], gold.get(qid), vdir)
            except Exception as exc:  # recorded, never silently dropped
                log.exception("%s %s failed", mode, qid)
                row = {"query_id": qid, "variant": mode, "agent": "external", "status": "failed", "exception": repr(exc)}
        async with lock:
            _append(vdir / "results.jsonl", row | {"finished_at": time.time()})
        log.info(
            "%s %s q=%s status=%s searches=%s agents=%s %.0fs",
            spec.experiment_id, mode, qid, row.get("status"), row.get("search_calls"), row.get("ext_agents"),
            (row.get("elapsed_ms") or 0) / 1000,
        )  # fmt: skip

    needs_search = any(m != "astra-closed" for m in modes)
    if needs_search:
        with SearchInstance(spec.search_port):
            await asyncio.gather(*(one(m, q) for m, q in jobs))
    else:
        await asyncio.gather(*(one(m, q) for m, q in jobs))


def build_summary(experiment_id: str) -> str:
    from .compare import _scores

    exp_dir = experiment_dir(experiment_id)
    spec = json.loads((exp_dir / "experiment.json").read_text())
    lines = [
        f"# {experiment_id}: {spec['model']} ({spec['effort']}) via Codex, BM25 tool only",
        "",
        f"Slice `{spec['slice']}`; at most {spec['max_searches']} searches per agent, {spec['max_agents']} agents.",
        "",
        "| Mode | Runs | Valid | Recall@10 | nDCG@10 | Answer match | Searches | Agents | Tokens in / out | Time |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        rows = read_results(exp_dir / mode / "results.jsonl")
        if not rows:
            continue
        valid = [r for r in rows.values() if r.get("status") != "invalid"]
        scored = _scores(f"{experiment_id}:{mode}")[1] if mode != "astra-closed" else {}

        def mean(vals: list[float]) -> str:
            return f"{sum(vals) / len(vals):.3f}" if vals else "–"

        matches = [float(r["answer_match"]) for r in rows.values() if r.get("answer_match") is not None]
        tin = [r["usage"].get("input_tokens", 0) for r in rows.values() if r.get("usage")]
        tout = [r["usage"].get("output_tokens", 0) for r in rows.values() if r.get("usage")]
        lines.append(
            f"| {mode} | {len(rows)} | {len(valid)} | {mean([s['recall@10'] for s in scored.values()])} "
            f"| {mean([s['ndcg@10'] for s in scored.values()])} | {mean(matches)} "
            f"| {mean([r.get('search_calls', 0) for r in rows.values()])} "
            f"| {mean([r.get('ext_agents', 1) for r in rows.values()])} "
            f"| {mean(tin)} / {mean(tout)} | {mean([r.get('elapsed_ms', 0) / 1000 for r in rows.values()])}s |"
        )
    violations = [
        f"- {mode} {q}: {', '.join(r['violations'])}"
        for mode in MODES
        for q, r in read_results(exp_dir / mode / "results.jsonl").items()
        if r.get("violations")
    ]
    lines += ["", "Isolation violations:" if violations else "No isolation violations.", *violations]
    text = "\n".join(lines) + "\n"
    (exp_dir / "summary.md").write_text(text, encoding="utf-8")
    return text
