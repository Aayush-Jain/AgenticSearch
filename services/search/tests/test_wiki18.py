"""wiki18-v1 (DPR 100-word passages): stored-document decoding and the title -> passage-range map."""

from __future__ import annotations

import json

from sid_search.backend import decode_raw
from sid_search.cli import _tap_titles, passage_title, write_titles


def test_decode_raw_keeps_dpr_contents_and_joins_title_and_text():
    assert decode_raw(json.dumps({"id": "1", "contents": '"Aaron"\nAaron is a prophet.'})) == '"Aaron"\nAaron is a prophet.'
    assert decode_raw(json.dumps({"title": "Aaron", "text": "Aaron is a prophet."})) == '"Aaron"\nAaron is a prophet.'
    assert decode_raw(json.dumps({"text": "untitled"})) == "untitled"
    assert decode_raw("not json") == "not json" and decode_raw(None) is None


def test_titles_collect_consecutive_passage_ranges(tmp_path):
    docs = [("1", '"Aaron"\na'), ("2", '"Aaron"\nb'), ("3", '"Abba"\nc'), ("4", "no title"), ("7", '"Aaron"\nd'), ("x9", '"Abba"\ne')]
    titles: dict[str, list[list[int]]] = {}
    assert list(_tap_titles(iter(docs), titles)) == docs
    assert titles == {"Aaron": [[1, 2], [7, 7]], "Abba": [[3, 3]]}
    assert passage_title('"Tab\tTitle"\nx') == "Tab\tTitle" and passage_title('"open\nx') is None
    write_titles(tmp_path / "titles.tsv", titles | {"Tab\tTitle": [[9, 9]]})
    assert (tmp_path / "titles.tsv").read_text().splitlines() == ["Aaron\t1-2,7-7", "Abba\t3-3", "Tab Title\t9-9"]
