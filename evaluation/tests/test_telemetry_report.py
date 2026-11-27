"""sid-eval telemetry over synthetic gateway telemetry files."""

from __future__ import annotations

import json
from pathlib import Path

from sid_eval.telemetry import build_telemetry_report

EP = "127.0.0.1:8000"


def _write(directory: Path, stream: str, records: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{stream}-2026-11-21.jsonl").open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.write('{"torn": ')  # a killed writer's partial line is skipped


def _call(ts: float, owner: str, prompt: int, completion: int, inflight: int, finish: str = "tool_calls") -> dict:
    return {
        "ts": ts, "t_start": ts, "owner": owner, "attempt": 1, "profile": "tsearch-team", "model": "t-tech/T-Search",
        "endpoint": EP, "max_tokens": 16384, "inflight_peak": inflight, "finish_reason": finish, "reasoning_chars": 400,
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        "timings": {"prompt_n": 2000, "prompt_ms": 2000.0, "cache_n": 6000, "predicted_n": 500, "predicted_ms": 10000.0,
                    "draft_n": 100, "draft_n_accepted": 60},
    }  # fmt: skip


def _sample(ts: float, decoded: int, waiters: int) -> dict:
    slot = {"id": 0, "n_ctx": 65536, "is_processing": True, "id_task": 7, "n_decoded": decoded, "n_prompt_tokens_processed": 0}
    return {
        "ts": ts,
        "servers": {EP: {"slots": [slot, {"id": 1, "n_ctx": 65536, "is_processing": False}]}},
        "gateway": {"slots_busy": 1, "slot_waiters": waiters},
        "processes": [{"name": "llama-server", "port": 8000, "alias": "t-tech/T-Search", "rss_bytes": 38 << 30}],
        "memory": {"total_bytes": 64 << 30, "free_level_pct": 40 + waiters, "swap": {"used": 1 << 30},
                   "pages": {"wired_down": 30 << 30, "occupied_by_compressor": 2 << 30}},
    }  # fmt: skip


def test_report_sizes_context_budget_speed_slots_and_memory(tmp_path):
    d = tmp_path / "telemetry"
    _write(d, "gateway", [{"ts": 900, "event": "start", "settings": {"llm_base_url": f"http://{EP}/v1", "slots": 2},
                           "llm": {"n_ctx_per_slot": 65536}, "serving_env": {"TSEARCH_SLOTS": "2", "TSEARCH_MTP": "on"}}])  # fmt: skip
    _write(
        d,
        "llm_calls",
        [
            _call(1000, "t/w0", 9500, 500, 1),
            _call(1010, "t/w0", 29000, 1000, 2),
            _call(1020, "t/w1", 34000, 16000, 2, finish="length"),
        ],
    )
    _write(d, "agents", [{"ts": 1100, "profile": "tsearch-team", "termination": "finalized"},
                         {"ts": 1100, "profile": "tsearch-team", "termination": "context_limit"}])  # fmt: skip
    _write(d, "slot_leases", [{"ts": 1100, "owner": "t/w0", "wait_ms": 2000, "held_ms": 60000, "pool_size": 2},
                              {"ts": 1100, "owner": "t/w1", "abandoned": True, "wait_ms": 10, "pool_size": 2}])  # fmt: skip
    _write(d, "samples", [_sample(1000, 0, 0), _sample(1005, 250, 1), _sample(1010, 500, 0)])

    text = build_telemetry_report(d)
    assert "3 model calls, 2 finished agents, 2 slot leases, 3 samples, 1 gateway starts" in text
    assert "TSEARCH_SLOTS=2, TSEARCH_MTP=on" in text
    # peaks 30k and 50k on a 64k window; one call of three above 75%; fit = p99 * 1.1 rounded up to 4096
    assert "| t-tech/T-Search | tsearch-team | 3 | 2 | 65,536 | 40,000 | 48,000 | 49,800 | 50,000 | 76% | 33% | 33% | 0% | 57,344 |" in text
    assert "| tsearch-team | 2 | finalized 1, context_limit 1 |" in text
    assert "| 16384 | 33% |" in text.replace("16,384", "16384")
    # per call: 1000 tok/s prefill, 50 tok/s decode, 2 s prefill, 75% cached, 60% drafts accepted
    assert f"| {EP} | t-tech/T-Search | 2 | 2 | 1,000 | 50.0 | 2.0 | 2.0 | 2,000 | 2,000 | 75% | 60% |" in text
    assert f"| {EP} | 1 | 100% | 50.0 | 0 |" in text
    assert "time with a request queued for a slot: 33%" in text
    assert "| 1 | 100% | 2.0 | 2.0 | 2.0 | 60 | 60 | 60 | 1 |" in text
    assert "| llama-server | 8000 | t-tech/T-Search | 38.0 | 38.0 |" in text
    assert "| 64 | 40% | 40% | 1.0 | 30.0 | 2.0 |" in text


def test_quality_joins_agents_with_the_runs_scores_and_filters_by_experiment(tmp_path):
    d, runs = tmp_path / "telemetry", tmp_path / "runs"
    agents = [
        {"ts": 1, "run_id": "exp/E-C/q1", "termination": "context_limit+forced_report", "peak_context_tokens": 60000},
        {"ts": 2, "run_id": "exp/E-C/q1", "termination": "finalized", "peak_context_tokens": 20000},
        {"ts": 3, "run_id": "exp/E-C/q2", "termination": "finalized", "peak_context_tokens": 30000, "finish_reasons": ["length"]},
        {"ts": 4, "run_id": "other/B/q1", "termination": "finalized", "peak_context_tokens": 1000},
    ]  # fmt: skip
    _write(d, "agents", agents)
    (runs / "exp" / "E-C").mkdir(parents=True)
    (runs / "exp" / "E-C" / "per_query.jsonl").write_text(
        "\n".join(json.dumps({"query_id": q, "present": True, "recall@10": r, "elapsed_ms": 1e6}) for q, r in [("q1", 0.2), ("q2", 0.6)])
    )

    text = build_telemetry_report(d, experiment="exp", runs=runs)
    assert "0 model calls, 3 finished agents" in text
    assert "| exp:E-C | 2 | 50% | 0.200 | 0.600 | 50% | 45,000 | 1,000 |" in text
    assert "other:B" not in text and "No telemetry" in build_telemetry_report(d, experiment="none", runs=runs)


def test_report_without_telemetry(tmp_path):
    assert "No telemetry" in build_telemetry_report(tmp_path)
