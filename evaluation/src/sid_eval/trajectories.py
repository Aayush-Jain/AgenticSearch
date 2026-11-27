"""Per-agent trajectories for later RL and supervised fine-tuning (``sid-eval export-trajectories``).

One JSONL record per agent: each team member, or each worker of a B/C/D run. A record keeps every
round's transcript once; a model call's prompt is ``rounds[round - 1][:n_messages]`` with the tool
schemas ``tool_sets[tools_sha256]``. That holds only while the transcript is append-only up to the
call, so ``prefix_ok`` checks it against the sha256 the gateway took when it sent the prompt.

Rewards: the team's fused Recall@10 and NDCG@10 (the same for every agent), the agent's own
ranking scores, and its unique contribution (fused top-10 documents no other agent ranked).
Datasets whose corpus is ``eval_only`` in configs/corpora.yaml (BrowseComp-Plus) export with
``train_allowed: false``, and ``--for-training`` refuses them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from .datasets import REPO_ROOT, load_dataset
from .metrics import ndcg_at, recall_at
from .runner import experiment_dir, read_results

SCHEMA = "sid-trajectory/1"
_TEXT_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def prompt_sha256(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
    # Must stay identical to sid_gateway.instrumentation.prompt_sha256.
    raw = json.dumps({"messages": messages, "tools": tools or []}, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def train_allowed(corpus_id: str) -> bool:
    corpora = yaml.safe_load((REPO_ROOT / "configs" / "corpora.yaml").read_text())["corpora"]
    return not corpora[corpus_id].get("eval_only", False)


def parsed_calls(raw: dict[str, Any] | None) -> list[dict[str, Any]]:
    if raw is None:
        return []
    out: list[dict[str, Any]] = []
    for tc in raw.get("tool_calls") or []:
        try:
            out.append({"id": tc.get("id"), "name": tc.get("name"), "arguments": json.loads(tc.get("arguments") or "{}")})
        except ValueError:
            out.append({"id": tc.get("id"), "name": tc.get("name"), "arguments": None, "error": "arguments are not valid JSON"})
    if out:
        return out
    for block in _TEXT_CALL.findall(raw.get("content") or ""):
        try:
            obj = json.loads(block)
            out.append({"id": None, "name": obj["name"], "arguments": obj.get("arguments", {})})
        except (ValueError, KeyError, TypeError):
            out.append({"id": None, "name": None, "arguments": None, "error": "tool call is not valid JSON"})
    return out


def load_trace(ref: str | None) -> dict[str, Any] | None:
    if not ref:
        return None
    path = Path(ref) if Path(ref).is_absolute() else REPO_ROOT / ref
    try:
        trace: dict[str, Any] = json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, EOFError, ValueError):
        return None
    return trace


def _transcripts(trace: dict[str, Any]) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """(call records, per-round transcripts) for a team-agent trace or a plain session trace."""
    if trace.get("kind") == "team_agent":
        extra = trace.get("extra") or {}
        result = extra.get("result")
        rounds = result.get("all_round_messages") if result else [extra.get("messages") or []]
        return trace.get("calls") or [], rounds or []
    result = trace.get("result") or {}
    return (trace.get("ledger") or {}).get("model") or [], result.get("all_round_messages") or []


def export_calls(trace: dict[str, Any]) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], dict[str, Any]]:
    records, rounds = _transcripts(trace)
    tool_sets = (trace.get("ledger") or {}).get("tool_sets") or {}
    calls = []
    for i, rec in enumerate(records):
        rnd, n = int(rec.get("round") or 1), int(rec.get("n_messages") or 0)
        transcript = rounds[rnd - 1] if 0 < rnd <= len(rounds) else None
        tools = tool_sets.get(rec.get("tools_sha256") or "")
        ok = (
            transcript is not None
            and n <= len(transcript)
            and tools is not None
            and prompt_sha256(transcript[:n], tools) == rec.get("prompt_sha256")
        )
        calls.append(
            {
                "index": i,
                "round": rnd,
                "n_messages": n,
                "t": rec.get("t"),
                "ms": rec.get("ms"),
                "prompt_sha256": rec.get("prompt_sha256"),
                "tools_sha256": rec.get("tools_sha256"),
                "prefix_ok": ok,
                "failed": bool(rec.get("failed", rec.get("raw") is None)),
                "output": rec.get("raw"),
                "parsed_calls": parsed_calls(rec.get("raw")),
                "usage": {"prompt_tokens": rec.get("prompt_tokens", 0), "completion_tokens": rec.get("completion_tokens", 0)},
            }
        )
    used = {c["tools_sha256"] for c in calls}
    return calls, rounds, {k: v for k, v in tool_sets.items() if k in used}


def _scores(ranking: list[str], qrels: dict[str, int]) -> dict[str, float]:
    return {"recall@10": recall_at(ranking, qrels, 10), "ndcg@10": ndcg_at(ranking, qrels, 10)}


def _agents(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Agent views (id, lineage fields, query, result) for a team row or a B/C/D row."""
    team = row.get("team")
    results = {r["task_id"]: r for r in row.get("results", [])}
    if team:
        return [a | {"result": a.get("result") or results.get(a["agent_id"])} for a in team.get("agents", [])]
    queries = {t["task_id"]: t.get("query", "") for t in row.get("tasks", [])}
    return [{"agent_id": r["task_id"], "parent": None, "depth": 0, "attempt": r.get("attempt", 1), "spawned": False,
             "state": "done", "query": queries.get(r["task_id"], ""), "result": r} for r in row.get("results", [])]  # fmt: skip


def _lineage(agent_id: str, parents: dict[str, str | None]) -> list[str]:
    chain = [agent_id]
    while (parent := parents.get(chain[-1])) is not None and parent not in chain:
        chain.append(parent)
    return chain[::-1]


def row_records(
    row: dict[str, Any], qrels: dict[str, int], context: dict[str, Any], served_model: dict[str, Any] | None
) -> list[dict[str, Any]]:
    agents = _agents(row)
    fused = [f["doc_id"] for f in row.get("fused", [])]
    team_reward = _scores(fused, qrels)
    ranked = {a["agent_id"]: [c["doc_id"] for c in (a.get("result") or {}).get("ranked", [])] for a in agents}
    owners: dict[str, set[str]] = {}
    for agent_id, docs in ranked.items():
        for d in docs:
            owners.setdefault(d, set()).add(agent_id)
    parents = {a["agent_id"]: a.get("parent") for a in agents}
    team = row.get("team") or {}
    sent: dict[str, list[str]] = {}
    received: dict[str, list[dict[str, Any]]] = {}
    for m in team.get("messages", []):
        sent.setdefault(m["sender"], []).append(m["msg_id"])
    for d in team.get("deliveries", []):
        received.setdefault(d["recipient"], []).append({"msg_id": d["msg_id"], "turn": d["turn"], "mode": d["mode"]})

    out = []
    for a in agents:
        agent_id, result = a["agent_id"], a.get("result") or {}
        trace = load_trace(result.get("trace_ref"))
        calls, rounds, tool_sets = export_calls(trace) if trace else ([], [], {})
        unique = [d for d in fused[:10] if owners.get(d) == {agent_id}]
        out.append(
            context
            | {
                "query_id": row["query_id"],
                "run_id": row["run_id"],
                "agent": {k: a.get(k) for k in ("agent_id", "parent", "depth", "attempt", "spawned", "label", "state",
                                                "stop_reason", "abstained", "turns")},  # fmt: skip
                "lineage": _lineage(agent_id, parents),
                "query": a.get("query", ""),
                "model": {
                    "served_model": served_model,
                    "agent_profile": team.get("agent_profile") or result.get("profile"),
                    "agent_profile_hash": team.get("agent_profile_hash") or result.get("profile_hash"),
                },
                "trace_ref": result.get("trace_ref"),
                "trace_sha256": result.get("trace_sha256"),
                "trace_missing": trace is None,
                "rounds": rounds,
                "tool_sets": tool_sets,
                "calls": calls,
                "prefix_ok": bool(calls) and all(c["prefix_ok"] for c in calls if not c["failed"]),
                "messages_sent": sent.get(agent_id, []),
                "messages_received": received.get(agent_id, []),
                "final": {
                    "ranked": ranked[agent_id],
                    "report": a.get("report", ""),
                    "termination_reason": result.get("termination_reason"),
                    "status": result.get("status"),
                },
                "reward": {
                    "team": team_reward,
                    "agent": _scores(ranked[agent_id], qrels),
                    "unique_top10": len(unique),
                    "unique_relevant_top10": sum(qrels.get(d, 0) > 0 for d in unique),
                },
            }
        )
    return out


def export_trajectories(spec: str, out: Path | None = None, for_training: bool = False) -> tuple[Path, dict[str, Any]]:
    experiment_id, _, variant = spec.partition(":")
    if not variant:
        raise SystemExit(f"{spec}: expected experiment:variant")
    if variant == "A":
        raise SystemExit("variant A is a backend ranking with no agents")
    vdir = experiment_dir(experiment_id) / variant
    exp = json.loads((experiment_dir(experiment_id) / "experiment.json").read_text())
    ds = load_dataset(exp["dataset"])
    allowed = train_allowed(ds.corpus_id)
    if for_training and not allowed:
        raise SystemExit(f"{ds.name} ({ds.corpus_id}) is eval_only in configs/corpora.yaml; refusing --for-training")
    manifest_path = vdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    served = (manifest.get("gateway") or {}).get("served_model")
    context = {
        "schema": SCHEMA,
        "experiment_id": experiment_id,
        "variant": variant,
        "dataset": ds.name,
        "corpus_id": ds.corpus_id,
        "train_allowed": allowed,
    }
    path = out or vdir / "trajectories.jsonl"
    stats = {"rows": 0, "agents": 0, "calls": 0, "prefix_ok": 0, "prefix_checked": 0, "missing_traces": 0}
    with path.open("w", encoding="utf-8") as f:
        for qid, row in sorted(read_results(vdir / "results.jsonl").items()):
            if row.get("exception") or qid not in ds.qrels:
                continue
            stats["rows"] += 1
            for rec in row_records(row, ds.qrels[qid], context, served):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                checked = [c for c in rec["calls"] if not c["failed"]]
                stats["agents"] += 1
                stats["calls"] += len(rec["calls"])
                stats["prefix_checked"] += len(checked)
                stats["prefix_ok"] += sum(c["prefix_ok"] for c in checked)
                stats["missing_traces"] += rec["trace_missing"]
    return path, stats
