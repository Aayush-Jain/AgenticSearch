"""Collaboration and spawning metrics for team rows (``RunOutput.team``).

Message traffic: messages sent, deliveries, undeliverable sends, delivery lag in recipient turns
and seconds. Search behaviour: unique documents per agent and per team, pairwise overlap of the
agents' retrieved sets, and the share of queries another agent also ran. Message usefulness:
uptake (the recipient later searched terms it had not used before the message), documents a
recipient ranked that messages had named, and messages naming a relevant document. Spawning:
spawns, refusals, depth, documents in the fused top 10 found only by spawned agents (all and
relevant), admission violations (must be 0) and cancellation latency.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from statistics import mean
from typing import Any

from .metrics import recall_at

_WORD = re.compile(r"[a-z][a-z0-9'-]{3,}")
_STOP = frozenset(
    "about above after again also among another because been before being below between both could does doing "
    "down during each from further have having here into itself just more most much must only other over same "
    "should some such than that their them then there these they this those through under until very what when "
    "where which while whom will with would your found ranking final searched saved reported covered still open "
    "chunk chunks none".split()
)


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def _norm(query: str) -> str:
    return " ".join(str(query).lower().split())


def _mean(vals: list[float]) -> float | None:
    return mean(vals) if vals else None


def _refusal_kind(reason: str) -> str:
    for key, kind in (("full", "cap"), ("at a time", "live"), ("depth", "depth"), ("helpers", "children"),
                      ("duplicates", "duplicate"), ("turns", "min_turns"), ("deadline", "deadline"), ("off", "disabled"),
                      ("required", "empty")):  # fmt: skip
        if key in reason:
            return kind
    return "other"


def team_metrics(row: dict[str, Any], qrels: dict[str, int]) -> dict[str, Any]:
    team = row["team"]
    relevant = {d for d, r in qrels.items() if r > 0}
    agents = team.get("agents", [])
    messages = {m["msg_id"]: m for m in team.get("messages", [])}
    deliveries = team.get("deliveries", [])
    events = team.get("events", [])
    results = {r["task_id"]: r for r in row.get("results", [])}

    posted = {e["data"].get("msg_id"): e["data"].get("recipient_turns", {}) for e in events if e["kind"] == "message"}
    intended = {(m["msg_id"], r) for m in messages.values() for r in m["recipients"]}
    delivered = {(d["msg_id"], d["recipient"]) for d in deliveries}
    undeliverable = sum(len(e["data"].get("to", [])) for e in events if e["kind"] == "message_undeliverable")
    lag_turns = [
        max(d["turn"] - posted[d["msg_id"]][d["recipient"]] - 1, 0)
        for d in deliveries
        if d["recipient"] in posted.get(d["msg_id"], {})
    ]
    lag_s = [d["delivered_at"] - messages[d["msg_id"]]["created_at"] for d in deliveries if d["msg_id"] in messages]

    retrieved = {a: set(r.get("retrieved_docids", [])) for a, r in results.items()}
    union = set().union(*retrieved.values()) if retrieved else set()
    overlaps = [len(x & y) / len(x | y) for x, y in itertools.combinations(retrieved.values(), 2) if x | y]

    queries: dict[str, list[tuple[int, str]]] = {}
    for e in events:
        if e["kind"] == "agent_done" and e.get("agent"):
            queries[e["agent"]] = [(int(t), str(q)) for t, q in e["data"].get("queries", [])]
    query_sets = {a: {_norm(q) for _, q in qs} for a, qs in queries.items()}
    total_queries = sum(len(qs) for qs in queries.values())
    dup_queries = sum(
        1 for a, qs in queries.items() for _, q in qs if any(_norm(q) in s for b, s in query_sets.items() if b != a)
    )

    uptakes = 0
    for d in deliveries:
        msg = messages.get(d["msg_id"])
        if msg is None:
            continue
        own = queries.get(d["recipient"], [])
        before = set().union(*(_terms(q) for t, q in own if t < d["turn"])) if own else set()
        new = _terms(msg["body"]) - before
        if new and any(_terms(q) & new for t, q in own if t >= d["turn"]):
            uptakes += 1
    named_to: dict[str, set[str]] = {}
    for d in deliveries:
        if d["msg_id"] in messages:
            named_to.setdefault(d["recipient"], set()).update(messages[d["msg_id"]].get("doc_ids", []))
    ranked_from_messages = sum(
        len({c["doc_id"] for c in results[a]["ranked"]} & docs) for a, docs in named_to.items() if a in results
    )
    delivered_ids = {m for m, _ in delivered}
    useful = [m for m in delivered_ids if m in messages and set(messages[m].get("doc_ids", [])) & relevant]

    spawned = {a["agent_id"] for a in agents if a.get("spawned")}
    top10 = row.get("fused", [])[:10]
    child_only = [f["doc_id"] for f in top10 if f.get("sources") and set(f["sources"]) <= spawned]
    refusals = [e["data"].get("reason", "") for e in events if e["kind"] == "spawn_refused"]

    done_at = {e["agent"]: e["t"] for e in events if e["kind"] == "agent_done"}
    cancel_lat: list[float] = []
    for e in events:
        if e["kind"] == "agent_cancel" and e.get("agent") in done_at:
            cancel_lat.append(max(done_at[e["agent"]] - e["t"], 0.0) * 1000)
        elif e["kind"] == "team_cancel":
            later = [t for t in done_at.values() if t >= e["t"]]
            if later:
                cancel_lat.append((max(later) - e["t"]) * 1000)

    return {
        "team_status": team.get("status"),
        "team_stop": team.get("stop_reason"),
        "team_restarts": team.get("restarts", 0),
        "messages_sent": len(messages),
        "messages_by_kind": dict(Counter(m["kind"] for m in messages.values())),
        "deliveries": len(deliveries),
        "delivered_rate": len(delivered & intended) / len(intended) if intended else None,
        "undeliverable": undeliverable + len(intended - delivered),
        "delivery_lag_turns": _mean(lag_turns),
        "delivery_lag_s": _mean(lag_s),
        "unique_docs_per_agent": _mean([len(s) for s in retrieved.values()]),
        "team_unique_docs": len(union),
        "pairwise_overlap": _mean(overlaps),
        "dup_query_rate": dup_queries / total_queries if total_queries else None,
        "uptake_rate": uptakes / len(deliveries) if deliveries else None,
        "ranked_from_messages": ranked_from_messages,
        "useful_messages": len(useful),
        "useful_message_rate": len(useful) / len(delivered_ids) if delivered_ids else None,
        "spawned_agents": len(spawned),
        "spawns": sum(e["kind"] == "spawn" for e in events),
        "spawn_refusals": len(refusals),
        "refusal_kinds": dict(Counter(_refusal_kind(r) for r in refusals)),
        "max_depth": max((a.get("depth", 0) for a in agents), default=0),
        "child_unique_top10": len(child_only),
        "child_unique_relevant_top10": len(set(child_only) & relevant),
        "admission_violations": len(team.get("admission_violations", [])),
        "abstentions": sum(bool(a.get("abstained")) for a in agents),
        "cancel_latency_ms": max(cancel_lat) if cancel_lat else None,
        **_lead_recall(agents, results, qrels),
    }


def _lead_recall(agents: list[dict[str, Any]], results: dict[str, dict[str, Any]], qrels: dict[str, int]) -> dict[str, Any]:
    """The root's own final answer alone: the documents it cites, in order, no padding."""
    roots = [a["agent_id"] for a in agents if not a.get("spawned")]
    root = results.get(roots[0]) if len(roots) == 1 else None
    if root is None or "cited_ids" not in root:
        return {}
    doc_of = {c["chunk_id"]: c["doc_id"] for c in root.get("ranked", [])}
    cited = [doc_of.get(i, i) for i in root["cited_ids"]]
    return {"recall@10_lead": recall_at(cited, qrels, 10), "lead_cited": len(dict.fromkeys(cited))}


MEAN_KEYS = (
    "messages_sent", "deliveries", "delivered_rate", "undeliverable", "delivery_lag_turns", "delivery_lag_s",
    "unique_docs_per_agent", "team_unique_docs", "pairwise_overlap", "dup_query_rate", "uptake_rate",
    "ranked_from_messages", "useful_messages", "useful_message_rate", "spawned_agents", "spawns", "spawn_refusals",
    "max_depth", "child_unique_top10", "child_unique_relevant_top10", "abstentions", "cancel_latency_ms",
    "recall@10_lead", "lead_cited",
)  # fmt: skip


def aggregate_team(rows: list[dict[str, Any]]) -> dict[str, Any]:
    teams = [r for r in rows if "messages_sent" in r]
    if not teams:
        return {}
    out: dict[str, Any] = {"team_rows": len(teams)}
    for key in MEAN_KEYS:
        vals = [r[key] for r in teams if r.get(key) is not None]
        out[f"mean_{key}"] = mean(vals) if vals else None
    kinds: Counter[str] = Counter()
    refusals: Counter[str] = Counter()
    for r in teams:
        kinds.update(r["messages_by_kind"])
        refusals.update(r["refusal_kinds"])
    out |= {
        "messages_by_kind": dict(kinds),
        "refusal_kinds": dict(refusals),
        "admission_violations": sum(r["admission_violations"] for r in teams),
        "team_status": dict(Counter(r["team_status"] for r in teams)),
        "team_stop": dict(Counter(r["team_stop"] for r in teams)),
        "team_restarts": sum(r["team_restarts"] for r in teams),
    }
    return out
