"""Unit tests for the Looped Qwen3 experiment metrics, worker extension, data splits, and dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from sid_train.looped.config import LoopConfig
from sid_train.looped.metrics import (
    exact_match,
    paired_bootstrap_diff,
    retrieval_metrics,
    summarize_eval_rows,
    token_f1,
)
from sid_train.looped.vllm_worker_ext import LoopedWorkerExtension


def test_metrics_and_bootstrap_ci() -> None:
    assert exact_match("The University of Oxford!", ["University of Oxford"]) == 1.0
    assert exact_match("Cambridge", ["University of Oxford"]) == 0.0
    assert token_f1("Mary Shelley", ["Mary Wollstonecraft Shelley"]) > 0.7

    rm = retrieval_metrics(["d1", "d2", "d3"], {"d1": 1, "d3": 1}, k=10)
    assert rm["recall"] == 1.0
    assert rm["full_coverage"] == 1.0
    rm_partial = retrieval_metrics(["d1", "d2"], {"d1": 1, "d3": 1}, k=10)
    assert rm_partial["recall"] == 0.5
    assert rm_partial["full_coverage"] == 0.0

    diff = paired_bootstrap_diff({"q1": 1.0, "q2": 0.5, "q3": 1.0}, {"q1": 0.5, "q2": 0.5, "q3": 0.5}, resamples=500)
    assert diff["wins"] == 2 and diff["losses"] == 0 and diff["ties"] == 1
    assert diff["delta"] > 0.3

    summary = summarize_eval_rows(
        [
            {"qid": "q1", "hop": "2hop", "recall": 1.0, "full_coverage": 1.0, "ndcg": 1.0, "em": 1.0, "f1": 1.0, "search_calls": 2, "agents": 2, "forks": 1, "tokens": 5000, "malformed": 0, "calls": 3, "elapsed_s": 1.5},
            {"qid": "q2", "hop": "3hop", "recall": 0.5, "full_coverage": 0.0, "ndcg": 0.5, "em": 0.0, "f1": 0.5, "search_calls": 3, "agents": 3, "forks": 2, "tokens": 9000, "malformed": 0, "calls": 4, "elapsed_s": 2.5},
        ],
        resamples=200,
    )
    assert summary["overall"]["n"] == 2
    assert set(summary["by_hop"]) == {"2hop", "3hop"}


def test_worker_extension_pass_switching() -> None:
    @dataclass(frozen=True)
    class FakeSettings:
        num_passes: int = 3

    class FakeWorker(LoopedWorkerExtension):
        def __init__(self) -> None:
            inner = SimpleNamespace(loop_settings=FakeSettings(3))
            model = SimpleNamespace(model=inner, reload_loop_gate=lambda p: ["in_fc1.weight"])
            self.model_runner = SimpleNamespace(get_model=lambda: model)

    w = FakeWorker()
    assert w.get_loop_state() == {"active_passes": 3, "max_passes": 3}
    assert w.set_active_passes("1") == {"active_passes": 1, "max_passes": 3}
    assert w.set_active_passes("2") == {"active_passes": 2, "max_passes": 3}
    assert w.set_active_passes("3") == {"active_passes": 3, "max_passes": 3}
    assert w.reload_loop_gate("/tmp/g.safetensors")["loaded"] == 1


def test_musique_loop_manifest_if_prepared() -> None:
    manifest_p = Path(__file__).resolve().parents[2] / "data" / "eval" / "musique-loop" / "manifest.json"
    if not manifest_p.exists():
        return
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert m["audit"]["zero_overlap_verified"] is True
    assert m["splits"]["train_sft"]["count"] == 600
    assert m["splits"]["train_rl_cand"]["count"] == 2400
    assert m["splits"]["dev_select"]["count"] == 150
    assert m["splits"]["eval_reserved"]["count"] >= 2000
