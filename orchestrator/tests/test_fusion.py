from __future__ import annotations

from conftest import chunk

from sid_orchestrator.fusion import rrf, stable_unique
from sid_orchestrator.graph import keep_latest_attempt


def test_handoff_fixture_xy_yz_fuses_to_yxz() -> None:
    fused = rrf({"a": [chunk("X", 1), chunk("Y", 2)], "b": [chunk("Y", 1), chunk("Z", 2)]})
    assert [f.doc_id for f in fused] == ["Y", "X", "Z"]
    assert fused[0].sources == ["a", "b"]
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-12


def test_ties_break_on_canonical_id_and_depth_truncates() -> None:
    fused = rrf({"a": [chunk("B", 1)], "b": [chunk("A", 1)], "c": [chunk(f"Q{i}", i) for i in range(1, 20)]}, depth=10)
    assert [f.doc_id for f in fused[:3]] == ["A", "B", "Q1"]
    assert len(fused) == 10 and [f.rank for f in fused] == list(range(1, 11))


def test_duplicates_within_a_list_count_once_at_first_rank() -> None:
    assert [c.doc_id for c in stable_unique([chunk("X", 2), chunk("Y", 1), chunk("X", 3)])] == ["Y", "X"]
    fused = rrf({"a": [chunk("X", 1), chunk("X", 2), chunk("Y", 3)]})
    assert [f.doc_id for f in fused] == ["X", "Y"]
    assert abs(fused[1].score - 1 / 62) < 1e-12


def test_single_list_preserves_order() -> None:
    docs = [chunk(f"d{i}", i) for i in range(1, 13)]
    assert [f.doc_id for f in rrf({"w0": docs})] == [f"d{i}" for i in range(1, 11)]


def test_keep_latest_attempt_reducer() -> None:
    a1, a2 = {"attempt": 1, "v": "old"}, {"attempt": 2, "v": "new"}
    assert keep_latest_attempt({"t": a1}, {"t": a2})["t"]["v"] == "new"
    assert keep_latest_attempt({"t": a2}, {"t": a1})["t"]["v"] == "new"
    assert keep_latest_attempt({"t": a1}, {"u": a1}) == {"t": a1, "u": a1}
