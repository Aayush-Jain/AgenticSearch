from __future__ import annotations

import ir_measures
import pytest
from ir_measures import R, nDCG

from sid_eval.datasets import bcp_decrypt
from sid_eval.metrics import dedup, ndcg_at, paired_bootstrap, recall_at

QRELS = {
    "q1": {"d1": 1, "d4": 1, "d9": 1},
    "q2": {"d2": 2, "d3": 1},
    "q3": {"d7": 1},
}
RUNS = {
    "q1": ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d10", "d11", "d9"],
    "q2": ["d3", "d5", "d2"],
    "q3": ["d1", "d2"],
}


def _ir_measures(measure) -> dict[str, float]:
    qrels = [ir_measures.Qrel(q, d, r) for q, docs in QRELS.items() for d, r in docs.items()]
    run = [ir_measures.ScoredDoc(q, d, float(100 - i)) for q, docs in RUNS.items() for i, d in enumerate(docs)]
    return {m.query_id: m.value for m in ir_measures.iter_calc([measure], qrels, run)}


@pytest.mark.parametrize("k", [3, 10])
def test_recall_and_ndcg_match_ir_measures(k: int) -> None:
    ref_r = _ir_measures(R @ k)
    ref_n = _ir_measures(nDCG @ k)
    for q in QRELS:
        assert recall_at(RUNS[q], QRELS[q], k) == pytest.approx(ref_r[q])
        assert ndcg_at(RUNS[q], QRELS[q], k) == pytest.approx(ref_n[q])


def test_protocol_truncates_before_dedup() -> None:
    # two chunks of d1 occupy the top-2; d2 at rank 3 is still inside the k=3 cut, d3 is not.
    chunk_docs = ["d1", "d1", "d2", "d3"]
    assert dedup(chunk_docs[:3]) == ["d1", "d2"]
    assert recall_at(chunk_docs, {"d2": 1, "d3": 1}, 3) == 0.5
    assert recall_at([], {"d2": 1}, 10) == 0.0


def test_paired_bootstrap() -> None:
    out = paired_bootstrap([1.0, 0.5, 0.5, 1.0], [0.5, 0.5, 0.0, 0.5], n_resamples=2000, seed=1)
    assert out["diff"] == pytest.approx(0.375) and out["ci_low"] > 0 and out["wins"] == 3 and out["losses"] == 0
    assert paired_bootstrap([0.3] * 5, [0.3] * 5)["ci_low"] == 0.0


def test_bcp_decrypt_roundtrip() -> None:
    import base64
    import hashlib

    key = hashlib.sha256(b"pw").digest()
    plain = "What year?".encode()
    cipher = base64.b64encode(bytes(a ^ b for a, b in zip(plain, key))).decode()
    assert bcp_decrypt(cipher, "pw") == "What year?"
