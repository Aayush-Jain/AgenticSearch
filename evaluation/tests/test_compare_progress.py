from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from test_scoring import CORPUS, DS, REGISTRY

from sid_eval import compare, progress, runner

DS2 = type(DS)("toy", CORPUS, {}, {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1}}, {})


def row(qid: str, docs: list[str]) -> dict[str, object]:
    ranked = [{"doc_id": d, "score": 1.0 / i} for i, d in enumerate(docs, 1)]
    return {"query_id": qid, "variant": "A", "status": "ok", "ranked": ranked, "elapsed_ms": 1.0}


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    monkeypatch.setattr(compare, "load_dataset", lambda name: DS2)
    monkeypatch.setattr(compare, "registry_ids", lambda corpus: REGISTRY)
    for exp, variant, rows in [
        ("base", "B", [row("q1", ["d9"]), row("q2", ["d2"])]),
        ("new", "D1", [row("q1", ["d1"]), row("q2", ["d2"]), row("q3", ["d3"])]),
        ("new", "D2", [row("q1", ["d1"]), {"query_id": "q2", "status": "failed", "exception": "CoordinatorUnavailable()"}]),
    ]:
        (tmp_path / exp).mkdir(exist_ok=True)
        (tmp_path / exp / "experiment.json").write_text(json.dumps({"dataset": "toy", "slice": "dev"}))
        (tmp_path / exp / variant).mkdir()
        for r in rows:
            runner._append(tmp_path / exp / variant / "results.jsonl", r)
    return tmp_path


def test_compare_uses_common_queries_and_skips_rows_awaiting_retry(runs: Path) -> None:
    text = compare.build_compare(["base:B", "new:D1"])
    assert "2 common queries" in text and "| q1 | 0.00 / 0.00 | 1.00 / 1.00 |" in text
    assert "| new:D1 | recall@10 | +0.500 |" in text
    assert "1 common queries" in compare.build_compare(["base:B", "new:D2"])
    with pytest.raises(SystemExit):
        compare.build_compare(["base:B"])


def test_progress_counts_retries_and_measures_seconds_per_query(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(progress, "load_slice", lambda dataset, name: (["q1", "q2", "q3"], "h"))
    monkeypatch.setattr(progress, "REPO_ROOT", runs)
    text = progress.write_progress("new", health=False)
    assert "| D1 | 3/3 | 0 | 0 |" in text and "| D2 | 1/3 | 1 | 0 |" in text
    assert (runs / "new" / "progress.md").read_text() == text
    now = time.time()
    rows = [{"finished_at": now + 10 * i} for i in range(4)] + [{"finished_at": now + 500}]
    assert progress.seconds_per_query(rows, "B") == (10.0, True)
    assert progress.seconds_per_query(rows[:2], "B") == (progress.FALLBACK_S["B"], False)
