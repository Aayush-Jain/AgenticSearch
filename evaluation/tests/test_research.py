from __future__ import annotations

import json
from pathlib import Path

import pytest

from sid_eval import research, runner

SECRET = ("SECRET-QUESTION-TEXT", "SECRET-ANSWER", "SECRET-DOC-TEXT", "SECRET-CLUE")


def pq(qid: str, recall: float, ndcg: float, present: bool = True, **extra: object) -> dict[str, object]:
    return {"query_id": qid, "present": present, "status": "ok" if present else None, "recall@10": recall,
            "ndcg@10": ndcg, "n_agents": 3, "elapsed_ms": 1000.0, "prompt_tokens": 100, "completion_tokens": 10,
            "termination": {"finalized": 3}, **extra}  # fmt: skip


def manifest(variant: str, legacy: bool = False) -> dict[str, object]:
    if legacy:
        return {"schema_version": 1, "variant": variant, "variant_config": {"variant": variant, "max_agents": 3}}
    return {
        "schema_version": 2,
        "variant": variant,
        "created_at": "2026-11-21T10:00:00+00:00",
        "variant_config": {"variant": variant, "profile": "reference", "max_agents": 3, "deadline_s": 5400.0},
        "gateway": {
            "served_model": {"role": "tsearch", "repo": "t-tech/T-Search-GGUF", "file": "T-Search-Q5_K_M.gguf"},
            "harness": {"commit": "997a0ba1685d"},
            "profiles": {"reference": {"hash": "h", "config": {"temperature": 0.7, "nested": {"x": 1}}}},
            "slots": 3,
        },
        "search": {"corpus_id": "toy-v1", "backend": "bm25", "doc_count": 10},
        "coordinator": {"model": "qwen3-4b", "temperature": 0.0, "seed": 0, "prompts_hash": "p"},
        "code": {"source_sha256": "c0de"},
    }


def make_variant(exp_dir: Path, variant: str, rows: list[dict[str, object]], legacy: bool = False) -> None:
    vdir = exp_dir / variant
    vdir.mkdir(parents=True)
    (vdir / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (vdir / "manifest.json").write_text(json.dumps(manifest(variant, legacy)))
    (vdir / "metrics.json").write_text(json.dumps({"mean_n_agents": 3.0, "mean_prompt_tokens": 100.0, "status": {"ok": 2}}))
    results = [
        {
            "query_id": r["query_id"],
            "status": "ok",
            "question": SECRET[0],
            "answer": SECRET[1],
            "results": [{"ranked": [{"doc_id": "d1", "text": SECRET[2]}]}],
            "events": [{"kind": "assess_reading", "clues": [SECRET[3], "c2"], "docs": ["d1"], "chunks": 4,
                        "read_failed": 0, "unsupported": [SECRET[3]], "names": [SECRET[3]]}],  # fmt: skip
            "finished_at": 1_795_000_000.0 + i * 600,
        }
        for i, r in enumerate(rows)
        if r["present"]
    ]
    (vdir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setenv("SID_RESEARCH_DIR", str(tmp_path / "research"))
    monkeypatch.setattr(research, "_description", lambda v: (f"desc {v}", "planned"))
    for exp in ("exp", "base"):
        (tmp_path / "runs" / exp).mkdir(parents=True)
        (tmp_path / "runs" / exp / "experiment.json").write_text(
            json.dumps({"experiment_id": exp, "dataset": "toy", "slice": "dev", "slice_sha256": "abc"})
        )
    make_variant(tmp_path / "runs" / "exp", "D1", [pq("q1", 0.0, 0.0), pq("q2", 0.5, 0.4), pq("q3", 0.0, 0.0, present=False)])
    make_variant(tmp_path / "runs" / "exp", "D2-deep", [pq("q1", 1.0, 0.9), pq("q2", 0.5, 0.5), pq("q3", 0.0, 0.0, present=False)])
    make_variant(tmp_path / "runs" / "base", "B", [pq("q1", 0.0, 0.0), pq("q2", 1.0, 1.0), pq("q3", 1.0, 1.0)], legacy=True)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "exp.log").write_text("x ERROR y\n[stage1] batch exited with 1; retrying once after a service check\n")
    return tmp_path


def write_design(root: Path, exp: str, body: str) -> None:
    (root / "research" / "experiments").mkdir(parents=True, exist_ok=True)
    (root / "research" / "experiments" / f"{exp}.yaml").write_text(body)


def test_record_joins_design_runs_and_comparisons(tree: Path) -> None:
    write_design(
        tree,
        "exp",
        "title: toy\nhypotheses: [H2]\nphases:\n  - {name: one, variants: [D1, D2-deep]}\n  - {name: two, variants: [B]}\n"
        "comparisons: ['D2-deep vs D1', 'D2-deep vs base:B', 'D1 vs missing']\n",
    )
    rec = research.build_record("exp")
    assert rec.status == "partial" and not rec.design_missing and rec.dataset.n == 3
    d2 = next(r for r in rec.results if r.variant == "D2-deep")
    assert (d2.n_present, d2.n_queries, d2.complete, d2.recall10) == (2, 3, False, 0.75)
    assert d2.deep_reading == {"queries": 2, "mean_clues": 2.0, "mean_chunks_read": 4.0, "mean_docs_read": 1.0,
                               "read_failures": 0, "mean_unsupported_share": 0.5}  # fmt: skip
    pairs = [(c.a, c.b, c.metric, c.n) for c in rec.comparisons]
    assert pairs == [("D2-deep", "D1", "recall@10", 2), ("D2-deep", "D1", "ndcg@10", 2),
                     ("D2-deep", "base:B", "recall@10", 2), ("D2-deep", "base:B", "ndcg@10", 2)]  # fmt: skip
    assert rec.comparisons[0].diff == pytest.approx(0.5)
    setup = rec.setup[0]
    assert setup.served_model and setup.served_model.quantization == "Q5_K_M"
    assert setup.harness == {"commit": "997a0ba1685d", "profile": "reference", "profile_hash": "h", "config": {"temperature": 0.7}}
    assert rec.operations.log_counts == {"errors": 1, "batch_failures": 0, "batch_retries": 1, "service_restarts": 0}
    assert rec.operations.wall_hours == pytest.approx(600 / 3600, abs=0.01)
    assert research.ExperimentRecord.model_validate_json(rec.model_dump_json()) == rec


def test_missing_design_legacy_manifest_and_launcher_status(tree: Path) -> None:
    rec = research.build_record("base")
    assert rec.design_missing and rec.status == "done" and rec.setup[0].served_model is None
    assert rec.setup[0].description == "desc B" and any("design missing" in n for n in rec.provenance.notes)
    (tree / "runs" / "exp" / "launcher.json").write_text(json.dumps({"state": "running", "variants": "D1"}))
    assert research.build_record("exp").status == "running"
    write_design(tree, "exp", "legacy: true\nstatus: stopped\n")
    rec = research.build_record("exp")
    assert rec.status == "stopped" and rec.legacy


def test_outputs_never_contain_query_answer_or_document_text(tree: Path) -> None:
    write_design(tree, "exp", "comparisons: ['D2-deep vs D1']\n")
    write_design(tree, "later", "title: not started\n")
    with pytest.raises(FileNotFoundError):
        research.build_record("later")
    research.write_record("exp")
    research.build_paper()
    out = tree / "research"
    texts = [p.read_text() for p in out.rglob("*") if p.is_file()]
    assert texts and not any(s in t for s in SECRET for t in texts)
    for name in ("records/exp.json", "records/exp.md", "index.md", "paper/generated/exp_results.csv",
                 "paper/generated/exp_comparisons.tex", "paper/build/paper.md"):  # fmt: skip
        assert (out / name).exists(), name
    index = (out / "index.md").read_text()
    assert "[exp](records/exp.md)" in index and "| [later](experiments/later.yaml) | planned |" in index


def test_touch_appends_only_on_change_and_schema_exports(tree: Path) -> None:
    assert research.touch("exp") is not None
    ledger = tree / "research" / "ledger.jsonl"
    first = ledger.read_text().splitlines()
    assert len(first) == 1 and json.loads(first[0])["done"] == {"D1": 2, "D2-deep": 2}
    assert research.touch("exp") is None and len(ledger.read_text().splitlines()) == 1
    (tree / "runs" / "exp" / "launcher.json").write_text(json.dumps({"state": "done"}))
    assert research.touch("exp")["state"] == "done"
    eval_schema, rl_schema = (json.loads(p.read_text()) for p in research.export_schema())
    assert eval_schema["title"] == "ExperimentRecord" and "per_query" in eval_schema["properties"]
    assert rl_schema["title"] == "RLRunRecord" and "evals" in rl_schema["properties"]


def test_shared_design_covers_globbed_experiments(tree: Path) -> None:
    exp = tree / "runs" / "track-b-r3-swarm-s1"
    exp.mkdir(parents=True)
    (exp / "experiment.json").write_text(json.dumps({"experiment_id": exp.name, "dataset": "toy", "slice": "dev"}))
    make_variant(exp, "TB-swarm", [pq("q1", 1.0, 1.0), pq("q2", 0.5, 0.5)])
    write_design(tree, "track-b-r3", "title: R3\nexperiments: ['track-b-r3-*']\n"
                 "comparisons: ['track-b-r3-swarm-s1:TB-swarm vs exp:D1', 'exp:D2-deep vs exp:D1']\n")  # fmt: skip
    assert research.design_name("track-b-r3-swarm-s1") == "track-b-r3" and research.design_name("exp") is None
    assert "track-b-r3-swarm-s1" in research.designed_experiments() and "track-b-r3" not in research.designed_experiments()
    rec = research.build_record("track-b-r3-swarm-s1")
    assert rec.design and rec.design.title == "R3"
    assert {(c.a, c.b) for c in rec.comparisons} == {("track-b-r3-swarm-s1:TB-swarm", "exp:D1")}
    research.write_record("track-b-r3-swarm-s1")
    assert "experiments/track-b-r3.yaml" not in (tree / "research" / "index.md").read_text()
    assert research.matching_experiments("track-b-*") == ["track-b-r3-swarm-s1"]


TRACKB = """
dev_dataset: opendev
rl: {ckpt_eval_slice: ckpt100}
arms:
  r0: {kind: baseline, variant: TB-swarm, sweep: [0.7], references: {TB-single: 1}}
  r1: {kind: warmstart, model: tb-r2a, train_variant: TB-swarm}
  r2a: {kind: rl, model: tb-r2a, variant: TB-swarm}
  r2b: {kind: rl, model: tb-r2b, variant: TB-nomsg, fork_from: {model: tb-r2a, arm: r1}}
"""


def _rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"torn')


def test_rl_run_records_for_track_b_arms(tree: Path) -> None:
    (tree / "configs").mkdir()
    (tree / "configs" / "trackb.yaml").write_text(TRACKB)
    tb = tree / "runs" / "track-b"
    (tb / "r1").mkdir(parents=True)
    (tb / "r1" / "warmstart.json").write_text(json.dumps({
        "arm": "r1", "model": "tb-r2a", "step": 1, "start_step": 0, "kept": 3, "candidates": 8, "gpu_hours": 1.5,
        "kept_ids": [["q1", 0]], "finished": 1_795_000_000.0}))  # fmt: skip
    _rows(tb / "r2a" / "steps.jsonl", [{"step": s, "qids": ["q1"], "reward": 0.1 * s, "recall": 0.1 * s, "art": {"loss": 0.5, "x": "y"},
                                        "question": SECRET[0], "gpu_hours": s} for s in (2, 3)])  # fmt: skip
    _rows(tb / "r2a" / "evals.jsonl", [{"tag": f"step{s:04d}", "step": s, "recall": r, "ndcg": r, "n": 100, "slope_per_20": None}
                                       for s, r in ((1, 0.3), (3, 0.4))])  # fmt: skip
    (tb / "r2a" / "config.json").write_text(json.dumps({"hash": "cfg", "config": {"base_model": "Qwen/Qwen3-4B-Instruct-2507"}}))
    (tb / "r2a" / "status.json").write_text(json.dumps({"step": 3, "finished": True, "checkpoints": [1, 3], "updated": 1.0}))
    (tb / "r2a" / "clock.json").write_text(json.dumps({"seconds": 7200.0, "updated": 1.0}))
    (tb / "r2a" / "verified.json").write_text(json.dumps({"steps": {"1": "a", "3": "b"}, "mismatched": [], "updated": 1.0}))
    write_design(tree, "track-b-r2a", "title: R2a\narm: r2a\nhypotheses: [H1]\n")
    rec = research.build_any("track-b-r2a")
    assert isinstance(rec, research.RLRunRecord) and rec.status == "done" and rec.config_hash == "cfg"
    assert [s.step for s in rec.steps] == [2, 3] and rec.steps[0].art == {"loss": 0.5}
    assert [e.recall10 for e in rec.evals] == [0.3, 0.4] and rec.checkpoints and rec.checkpoints.verified_steps == [1, 3]
    assert rec.warm_start and (rec.warm_start.arm, rec.warm_start.step, rec.warm_start.forked) == ("r1", 1, False)
    assert (rec.operations.gpu_hours, rec.operations.gpu_hours_with_warm_start) == (2.0, 3.5)
    research.write_record("track-b-r2a")
    out = tree / "research" / "records" / "track-b-r2a.json"
    again = research._ANY_RECORD.validate_json(out.read_text())
    assert isinstance(again, research.RLRunRecord) and again.evals == rec.evals
    assert SECRET[0] not in out.read_text() and "kept_ids" not in out.read_text()
    assert "r2a TB-swarm: step 3 0.400, best 0.400 at 3" in (tree / "research" / "index.md").read_text()
    assert (tree / "research" / "paper" / "generated" / "track-b-r2a_evals.csv").exists()

    (tb / "r2b").mkdir()
    fork = research.build_any("track-b-r2b")
    assert fork.warm_start and fork.warm_start.forked and fork.status == "planned"
    _rows(tb / "r0" / "evals.jsonl", [{"tag": "sweep-t0.7", "step": 0, "recall": 0.2, "temperature": 0.7}])
    (tb / "r0" / "filtered_pool.json").write_text(json.dumps({"qids": ["q1"], "examined": 5, "kept": 1, "rule": {"min_rate": 0.1}}))
    assert research.build_any("track-b-r0").status == "partial"
    _rows(tb / "r0" / "evals.jsonl", [{"tag": t, "step": 0, "recall": 0.2} for t in ("sweep-t0.7", "ref-TB-single")])
    r0 = research.build_any("track-b-r0")
    assert r0.status == "done" and r0.baseline and (r0.baseline.pool_kept, r0.baseline.pool_examined) == (1, 5)
    with pytest.raises(FileNotFoundError):
        research.build_any("track-b-r9")


def test_quantization_and_comparison_parsing() -> None:
    assert research.quantization("Qwen3-4B-Instruct-2507-Q8_0.gguf") == "Q8_0"
    assert research.quantization("T-Search-Q5_K_M.gguf") == "Q5_K_M"
    assert research.quantization("model-bf16.gguf") == "BF16" and research.quantization(None) is None
    assert research.parse_comparison("C-matched:F vs bcp-dev:B") == ("C-matched:F", "bcp-dev:B")
    assert research._side("C-matched:F", "e") == ("e", "C-matched:F")
    assert research._side("bcp-dev:B", "e") == ("bcp-dev", "B")
    with pytest.raises(ValueError):
        research.parse_comparison("D1 versus D2")
