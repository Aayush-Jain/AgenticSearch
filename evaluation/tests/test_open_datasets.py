"""Track B open datasets: supporting-fact titles -> wiki18 passage ids -> gold passages, and the
ckpt100 prefix of opendev's dev500."""

from __future__ import annotations

import json

import pytest

from sid_eval import datasets, slices
from sid_eval.datasets import Dataset, OpenQuestion, gold_passages, load_titles, norm_title


def test_load_titles_normalises_and_caps(tmp_path, monkeypatch):
    path = tmp_path / "titles.tsv"
    path.write_text("Ab&amp;ba\t3-4,9-9\nAaron\t1-2\nAARON\t50-60\nUnwanted\t5-5\n", encoding="utf-8")
    assert norm_title(" Ab&amp;ba ") == "ab&ba"
    assert load_titles(path, {"ab&ba", "aaron"}) == {"ab&ba": [3, 4, 9], "aaron": [1, 2]}
    monkeypatch.setattr(datasets, "MAX_PASSAGES_PER_TITLE", 2)
    assert load_titles(path, {"ab&ba"}) == {"ab&ba": [3, 4]}


def _q(*supports: tuple[str, str]) -> OpenQuestion:
    return OpenQuestion("musique-x", "q", list(supports), "2hop", len(supports))


def test_gold_passages_take_the_best_overlap_per_supporting_fact():
    titles = {"aaron": [1, 2], "abba": [3]}
    texts = {"1": '"Aaron"\nAaron was born in Egypt long ago.', "2": '"Aaron"\nAaron spoke for Moses at the court of Pharaoh.',
             "3": '"Abba"\nAbba is a Swedish pop group formed in Stockholm.'}  # fmt: skip
    gold, why = gold_passages(_q(("Aaron", "He spoke for Moses at the court"), ("ABBA", "a Swedish pop group from Stockholm")), titles, texts)
    assert (gold, why) == (["2", "3"], None)
    assert gold_passages(_q(("Aaron", "He spoke for Moses"), ("Missing", "x y z")), titles, texts) == (None, "title_missing")
    assert gold_passages(_q(("Abba", "an entirely unrelated sentence here")), titles, texts) == (None, "low_overlap")
    assert gold_passages(_q(("Abba", "too short")), titles, texts) == (None, "no_support_text")
    same = gold_passages(_q(("Aaron", "spoke for Moses at court"), ("Aaron", "Moses at the court of Pharaoh")), titles, texts)
    assert same == (["2"], None)


def test_opendev_slices_put_ckpt100_at_the_head_of_dev500(tmp_path, monkeypatch):
    monkeypatch.setattr(slices, "SLICES_DIR", tmp_path)
    ids = [f"musique-{i}" for i in range(500)]
    ds = Dataset("opendev", "wiki18-v1", {q: "text" for q in ids}, {q: {"1": 1} for q in ids})
    body = json.loads(slices.freeze_slices(ds).read_text())
    assert body["sizes"] == {"dev500": 500, "ckpt100": 100}
    assert body["slices"]["ckpt100"] == body["slices"]["dev500"][:100]
    assert slices.load_slice("opendev", "ckpt100")[0] == slices.load_slice("opendev", "dev500:100")[0]
    with pytest.raises(SystemExit):
        slices.freeze_slices(ds)
