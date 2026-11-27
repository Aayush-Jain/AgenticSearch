from __future__ import annotations

import json
from pathlib import Path

import pytest

from sid_eval import slices


@pytest.fixture
def toy_slices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slices, "SLICES_DIR", tmp_path)
    ids = [f"q{i}" for i in range(1, 11)]
    (tmp_path / "toy.json").write_text(json.dumps({"slices": {"dev": ids}, "sha256": "s"}))


def test_prefix_and_range_slices(toy_slices: None) -> None:
    assert slices.load_slice("toy", "dev")[0] == [f"q{i}" for i in range(1, 11)]
    assert slices.load_slice("toy", "dev:3")[0] == ["q1", "q2", "q3"]
    assert slices.load_slice("toy", "dev:6-10")[0] == ["q6", "q7", "q8", "q9", "q10"]
    assert slices.load_slice("toy", "dev:4-4")[0] == ["q4"]
    assert slices.load_slice("toy", "dev:1-3")[1] == slices.load_slice("toy", "dev:3")[1]


@pytest.mark.parametrize("bad", ["dev:0", "dev:11", "dev:5-3", "dev:0-2", "dev:6-11", "dev:a-b", "dev:-3"])
def test_bad_slices_are_rejected(toy_slices: None, bad: str) -> None:
    with pytest.raises(SystemExit):
        slices.load_slice("toy", bad)
