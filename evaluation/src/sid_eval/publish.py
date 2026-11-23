"""Stage 1 report: serving measurements, benchmark results with CIs, cost, latency, limitations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .datasets import REPO_ROOT
from .report import build_report
from .runner import RUNS, experiment_dir

LIMITATIONS = [
    "Small samples: paired 95% CIs on 20 queries are wide; treat differences inside the CI as unresolved.",
    "T-Search runs as a Q5_K_M GGUF on llama.cpp (Metal), not the BF16 SGLang setup behind the published "
    "39.49 Recall@10; quantization and parser differences can move results.",
    "The harness samples at temperature 0.7 with unseeded requests, so every rollout is stochastic; one rollout "
    "per query per variant measures the variant plus sampling noise.",
    "C reuses B's rollout as its first worker and C-matched is derived from C's first k workers. Both are exact "
    "samples of independent raw-question rollouts, but C vs B is a nested comparison (the gain from adding agents).",
    "D variants feed T-Search the question plus a focus line (template d-query-v1), which shifts its input "
    "distribution; B and C use the raw question.",
    "The coordinator is Qwen3-4B-Instruct-2507 Q8_0 at temperature 0; a larger planner may plan differently.",
    "One T-Search slot: agents run one at a time, so wall time per query grows with agent count. Queue time is "
    "reported separately from model time.",
    "Wall times include queueing behind the other query in flight (concurrency 2 on one slot), and C's wall time "
    "excludes its reused w0. Compare cost through model time and tokens, which count every session C uses.",
    "BM25 only (Pyserini, prebuilt BrowseComp-Plus index); no dense retrieval in Stage 1.",
]


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _serving_section() -> list[str]:
    lines = [
        "## S0 serving (T-Search Q5_K_M, llama.cpp b12521, Apple M5 Pro 64 GB)",
        "",
        "~5.4K-token prompt, 512 generated tokens per session, temperature 0, one session pinned per slot.",
        "",
        "| MTP | Slots | Concurrent | Prefill tok/s (each) | Decode tok/s (each) | Decode total | End-to-end tok/s "
        "| Server footprint excl. weights |",
        "|---|---|---|---|---|---|---|---|",
    ]
    isolation = []
    for mtp in ("on", "off"):
        for cfg in _load(REPO_ROOT / f"serving/bench_slots_mtp_{mtp}.json") or []:
            for t in cfg["throughput"]:
                lines.append(
                    f"| {mtp} | {cfg['slots']} | {t['concurrent']} | {t['prefill_tok_s_each']} | "
                    f"{t['decode_tok_s_each']} | {t['decode_tok_s_total']} | {t['end_to_end_tok_s']} | "
                    f"{cfg['memory']['phys_footprint_gb']:.1f} GB |"
                )
            if "isolation" in cfg:
                iso = cfg["isolation"]
                isolation.append(
                    f"| {mtp} | {cfg['slots']} | {iso['alone_repeat_identical']} | {iso['alone_vs_concurrent_identical']} "
                    f"| {iso['first_divergence']} |"
                )
    lines += [
        "",
        "Weights are memory-mapped (≈25.4 GB resident); each 64K slot adds ≈2 GB of KV cache and recurrent state.",
        "",
        "Isolation test: the same temperature-0 request alone (twice) and alongside a second session on another slot.",
        "",
        "| MTP | Slots | Alone = alone | Alone = concurrent | First differing char |",
        "|---|---|---|---|---|",
        *isolation,
        "",
        "Solo runs are bit-identical. With a concurrent session, batched kernels change floating-point reduction "
        "order and greedy decoding eventually diverges. This is numeric, not state leakage (each slot has its own "
        "KV/recurrent state), but it fails the bitwise isolation check, and a second slot only adds ≈12% throughput, "
        "so Stage 1 runs with one slot: one agent on the model at a time.",
    ]
    return lines


def _experiment_section(title: str, experiment_id: str) -> list[str]:
    path = experiment_dir(experiment_id) / "report.md"
    if not (experiment_dir(experiment_id) / "experiment.json").exists():
        return [f"## {title}", "", f"`{experiment_id}` has not been run."]
    build_report(experiment_id)
    body = path.read_text().splitlines()
    return [f"## {title}", "", *[("#" + line if line.startswith("## ") else line) for line in body[1:]]]


def _cost_section(experiment_id: str) -> list[str]:
    summary = _load(experiment_dir(experiment_id) / "summary.json")
    if not summary:
        return []
    lines = [
        "### Cost per query (means over completed queries)",
        "",
        "| Variant | T-Search sessions | GPU time (model) | Logical prompt tok | Processed prompt tok | Completion tok "
        "| Coordinator tok | Recall@10 per 1M tok |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v, m in summary["metrics"].items():
        if "workers" not in m:
            continue
        lines.append(
            f"| {v} | {m['mean_n_agents']:.2f} | {m['mean_model_ms'] / 60000:.1f} min | "
            f"{m['mean_prompt_tokens']:.0f} | {m['mean_processed_prompt_tokens']:.0f} | "
            f"{m['mean_completion_tokens']:.0f} | {m['mean_coordinator_tokens']:.0f} | "
            f"{m['recall@10_per_1m_tokens']:.2f} |"
        )
    lines += [
        "",
        "C-matched is derived from C, so its cost is the share of C's sessions it uses. Processed prompt tokens are "
        "what llama-server actually prefilled after prefix-cache reuse.",
    ]
    return lines


def publish(heldout: str = "bcp-heldout", dev: str = "bcp-dev") -> Path:
    config = (REPO_ROOT / "configs/benchmark.yaml").read_text()
    lock = _load(REPO_ROOT / "serving/models.lock") or {}
    artifacts = "\n".join(f"- `{a['repo']}@{a['revision'][:10]}` {a['file']} sha256 `{a['sha256'][:16]}…`" for a in lock.get("artifacts", []))
    lines = [
        "# Stage 1: LangGraph + Qwen coordinator + T-Search on BrowseComp-Plus",
        "",
        "Everything runs locally: llama.cpp serves T-Search and the Qwen coordinator, one gateway wraps the "
        "unchanged `t-search-harness@997a0ba`, Pyserini BM25 serves the frozen BrowseComp-Plus corpus, and the "
        "LangGraph orchestrator runs ladder variants A–D. Primary metric: Recall@10 against evidence qrels "
        "(T-Search protocol).",
        "",
        "Artifacts:",
        artifacts,
        "",
        "Frozen benchmark configuration (`configs/benchmark.yaml`):",
        "",
        "```yaml",
        config.strip(),
        "```",
        "",
        *_experiment_section("Held-out results (headline)", heldout),
        "",
        *_cost_section(heldout),
        "",
        *_experiment_section("Dev results (pilot + functional check)", dev),
        "",
        *_serving_section(),
        "",
        "## Limitations",
        "",
        *[f"- {x}" for x in LIMITATIONS],
        "",
    ]
    out = RUNS / "stage1_report.md"
    out.write_text("\n".join(lines))
    return out
