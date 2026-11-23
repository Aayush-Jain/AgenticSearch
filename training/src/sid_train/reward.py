"""Team reward: every agent of an episode gets the quality of the team's fused ranking.

reward = Recall@k(fused, gold) - malformed_weight * (malformed calls and outputs / all calls)

No token or time cost: the caps (turns, context, tokens per turn) bound runaway episodes.
nDCG@k is logged, not rewarded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sid_eval.metrics import ndcg_at, recall_at

# Tool results the gateway's generic loop returns for a call it could not run.
MALFORMED_PREFIXES = ("Error: tool call is not valid JSON", "Error: arguments are not valid JSON", "Error: unknown tool",
                      "Error: unknown ids", 'Error: a tool call needs a JSON object')  # fmt: skip
MALFORMED_TERMINATIONS = ("no_tool_calls", "truncated")  # llm_error is infrastructure: the episode is dropped
MALFORMED_EVENTS = ("plan_fallback", "assess_invalid", "deep_assess_fallback")


@dataclass(frozen=True)
class Reward:
    reward: float
    recall: float
    ndcg: float
    malformed: int
    calls: int

    def metrics(self) -> dict[str, float]:
        return {"recall": self.recall, "ndcg": self.ndcg, "malformed": self.malformed, "calls": self.calls}


def malformed_counts(traces: dict[str, dict[str, Any]], output: dict[str, Any]) -> tuple[int, int]:
    """(malformed, total) over every agent's model calls and the coordinator's calls."""
    bad = total = 0
    for trace in traces.values():
        calls = trace.get("calls") or []
        total += len(calls)
        for m in (trace.get("extra") or {}).get("messages") or []:
            if m.get("role") == "tool" and str(m.get("content") or "").startswith(MALFORMED_PREFIXES):
                bad += 1
        termination = (trace.get("result") or {}).get("termination_reason") or ""
        if termination.split("+")[0] in MALFORMED_TERMINATIONS:
            bad += 1
    coordinator = (output.get("coordinator_usage") or {}).get("calls") or []
    total += len(coordinator)
    bad += sum(1 for c in coordinator if not c.get("ok", True))
    bad += sum(1 for e in output.get("events") or [] if e.get("kind") in MALFORMED_EVENTS)
    return bad, total


def team_reward(
    output: dict[str, Any], traces: dict[str, dict[str, Any]], qrels: dict[str, int], k: int = 10, malformed_weight: float = 0.1
) -> Reward:
    fused = [f["doc_id"] for f in output.get("fused") or []]
    recall = recall_at(fused, qrels, k)
    ndcg = ndcg_at(fused, qrels, k)
    bad, total = malformed_counts(traces, output)
    penalty = malformed_weight * min(1.0, bad / total) if total else 0.0
    return Reward(recall - penalty, recall, ndcg, bad, total)
