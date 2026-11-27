from __future__ import annotations

import itertools
import json
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sid_contracts import CorpusInfo
from sid_gateway.profiles import load_profiles
from sid_gateway.settings import REPO_ROOT, GatewaySettings

CORPUS = CorpusInfo(
    corpus_id="toy-v1",
    version="toy-v1",
    backend="fake",
    doc_count=1000,
    index_fingerprint="fake",
    registry_sha256=None,
    snippet_policy={"max_tokens": 512},
)

_ids = itertools.count()


def tool(name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(
        id=f"call_{next(_ids)}", type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args))
    )


def turn(*calls: SimpleNamespace, content: str = "") -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=list(calls) or None, reasoning_content="thinking")


class ScriptedLLM:
    """Implements the harness LLMClient protocol by replaying scripted assistant turns."""

    def __init__(self, turns: list[SimpleNamespace]) -> None:
        self.turns = list(turns)
        self.seen_tools: list[list[str]] = []

    def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[Any, Any]:
        self.seen_tools.append([t["function"]["name"] for t in tools])
        if not self.turns:
            return turn(content="no more script"), SimpleNamespace(prompt_tokens=10, completion_tokens=1)
        return self.turns.pop(0), SimpleNamespace(prompt_tokens=100, completion_tokens=20)


def doc_for(query: str, i: int) -> str:
    return f"d{zlib.crc32(query.encode()) % 10_000}_{i}"


class FakeSearch:
    """Deterministic backend: every distinct query yields fresh doc ids."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int) -> str:
        self.calls.append((query, top_k))
        return json.dumps(
            [{"docid": doc_for(query, i), "snippet": f"snippet {query} {i}", "score": 10.0 - i} for i in range(top_k)]
        )


@pytest.fixture
def settings(tmp_path: Path) -> GatewaySettings:
    return GatewaySettings(
        state_dir=tmp_path / "gateway",
        profiles_dir=REPO_ROOT / "configs" / "profiles",
        slots=2,
        max_queue=4,
        llm_base_url="http://127.0.0.1:9/v1",
        search_base_url="http://127.0.0.1:9",
    )


@pytest.fixture
def profiles(settings: GatewaySettings):  # type: ignore[no-untyped-def]
    return load_profiles(settings.profiles_dir)
