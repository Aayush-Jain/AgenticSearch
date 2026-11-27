"""Fakes for team tests: a corpus, per-agent scripted T-Search LLMs and generic chat models."""

from __future__ import annotations

import copy
import itertools
import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from conftest import CORPUS, FakeSearch, doc_for, tool, turn

from sid_contracts import AgentSpec, CollabConfig, ScheduleConfig, SpawnConfig, TeamJob, TeamTask
from sid_gateway.profiles import load_profiles
from sid_gateway.settings import REPO_ROOT
from sid_gateway.slots import SlotPool
from sid_gateway.team import TeamDeps, TeamRuntime, TeamStore, load_agent_profiles
from sid_gateway.team.corpus import parse_hits

QUESTION = "Which alpha satisfies beta?"
AGENT_PROFILES = load_agent_profiles(REPO_ROOT / "configs" / "agents", REPO_ROOT / "configs" / "prompts")
HARNESS_PROFILES = load_profiles(REPO_ROOT / "configs" / "profiles")


def doc_text(doc_id: str) -> str:
    words = " ".join(f"w{j}" for j in range(300))
    return f"---\ntitle: Title of {doc_id}\nurl: x\n---\n{doc_id} opening line. alpha beta gamma. {words}"


class FakeCorpus:
    def __init__(self) -> None:
        self.inner = FakeSearch()
        self.doc_calls: list[list[str]] = []

    def search_json(self, query: str, top_k: int) -> str:
        return self.inner.search(query, top_k)

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        return parse_hits(self.search_json(query, top_k))

    def docs(self, ids: list[str]) -> dict[str, str | None]:
        self.doc_calls.append(list(ids))
        return {i: doc_text(i) if re.fullmatch(r"d\d+_\d+", i) else None for i in ids}


def agent_name() -> str:
    return threading.current_thread().name.removeprefix("agent-")


def finalize(*chunks: str, reason: str = "this chunk states the key fact directly") -> SimpleNamespace:
    return tool(
        "finalize_ranking",
        ranking=[{"chunk_id": c, "reason": reason} for c in chunks],
        covered_concepts=["alpha", "beta"],
        unresolved_concepts=[],
    )


def search(q: str, k: int = 2) -> SimpleNamespace:
    return tool("search_corpus", query=q, top_k=k)


class RecordingLLM:
    """A harness LLMClient replaying turns; records every prompt; ``gates[i]`` runs before turn i returns."""

    def __init__(self, turns: list[Any], gates: dict[int, Callable[[], None]] | None = None) -> None:
        self.turns = list(turns)
        self.gates = gates or {}
        self.calls: list[dict[str, Any]] = []

    def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[Any, Any]:
        idx = len(self.calls)
        self.calls.append({"messages": copy.deepcopy(messages), "tools": [t["function"]["name"] for t in tools], "raw_tools": copy.deepcopy(tools)})
        if idx in self.gates:
            self.gates[idx]()
        if not self.turns:
            return turn(content="no more script"), SimpleNamespace(prompt_tokens=10, completion_tokens=1)
        item = self.turns.pop(0)
        if callable(item):
            item = item(messages)
        return item, SimpleNamespace(prompt_tokens=100 + 10 * idx, completion_tokens=20)


class Scripts:
    """llm_factory for TeamDeps: each agent thread gets the script registered under its agent id."""

    def __init__(self, scripts: dict[str, list[Any]], gates: dict[str, dict[int, Callable[[], None]]] | None = None) -> None:
        self.scripts = scripts
        self.gates = gates or {}
        self.llms: dict[str, list[RecordingLLM]] = {}
        self.lock = threading.Lock()

    def factory(self, hp: Any, slot_ref: Any, ledger: Any) -> RecordingLLM:
        name = agent_name()
        with self.lock:
            llm = RecordingLLM(self.scripts.get(name, []), self.gates.get(name))
            self.llms.setdefault(name, []).append(llm)
        return llm

    def llm(self, name: str) -> RecordingLLM:
        return self.llms[name][-1]


_cid = itertools.count()


def chat_tool(name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(id=f"c{next(_cid)}", type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def chat_turn(*calls: SimpleNamespace, content: str = "", finish: str = "tool_calls") -> tuple[Any, str]:
    return SimpleNamespace(content=content, tool_calls=list(calls) or None, reasoning_content=None), finish


class ScriptedChat:
    def __init__(self, turns: list[Any], usage: tuple[int, int] = (200, 30)) -> None:
        self.turns = list(turns)
        self.usage = usage
        self.calls: list[dict[str, Any]] = []

    def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int | None = None):
        self.calls.append(
            {"messages": copy.deepcopy(messages), "tools": [t["function"]["name"] for t in tools or []], "tools_arg": tools, "max_tokens": max_tokens}
        )
        if not self.turns:
            msg, finish = chat_turn(content="done", finish="stop")
        else:
            item = self.turns.pop(0)
            msg, finish = item(messages) if callable(item) else item
        return msg, SimpleNamespace(prompt_tokens=self.usage[0], completion_tokens=self.usage[1]), finish


class ChatScripts:
    def __init__(self, scripts: dict[str, list[Any]], usage: tuple[int, int] = (200, 30)) -> None:
        self.scripts = scripts
        self.usage = usage
        self.chats: dict[str, ScriptedChat] = {}

    def factory(self, profile: Any, slot_ref: Any, ledger: Any) -> ScriptedChat:
        name = agent_name()
        chat = ScriptedChat(self.scripts.get(name, []), self.usage)
        self.chats[name] = chat
        return chat


def team_task(
    agents: tuple[str, ...] = ("w0", "w1"),
    profile: str = "tsearch-team",
    collab: dict[str, Any] | None = None,
    spawn: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    queries: dict[str, str] | None = None,
    run_id: str = "run-t",
    deadline_s: float | None = None,
) -> TeamTask:
    spawn = {"max_agents": max(3, len(agents)), **(spawn or {})}
    return TeamTask(
        run_id=run_id,
        question=QUESTION,
        corpus_id=CORPUS.corpus_id,
        agent_profile=profile,
        agents=[AgentSpec(name=a, query=(queries or {}).get(a, QUESTION)) for a in agents],
        collab=CollabConfig(**(collab or {})),
        spawn=SpawnConfig(**spawn),
        schedule=ScheduleConfig(**(schedule or {})),
        deadline_s=deadline_s,
    )


def make_deps(
    tmp: Path,
    scripts: Scripts | None = None,
    chats: ChatScripts | None = None,
    slots: int = 3,
    relay: bool = False,
    corpus: FakeCorpus | None = None,
    store: TeamStore | None = None,
) -> TeamDeps:
    corpus = corpus or FakeCorpus()
    return TeamDeps(
        store=store or TeamStore(tmp / "teams.sqlite"),
        pool=SlotPool(slots),
        agent_profiles=AGENT_PROFILES,
        harness_profiles=HARNESS_PROFILES,
        corpora={CORPUS.corpus_id: CORPUS},
        corpus_factory=lambda cid: corpus,
        llm_factory=(scripts or Scripts({})).factory,
        chat_factory=(chats or ChatScripts({})).factory,
        trace_dir=tmp / "traces",
        relay=relay,
    )


def run_team(task: TeamTask, deps: TeamDeps):  # type: ignore[no-untyped-def]
    now = time.time()
    job = TeamJob(request_id=task.request_id, status="running", task=task, submitted_at=now, started_at=now)
    rt = TeamRuntime(job, deps)
    return rt, rt.run()


def wait_for(pred: Callable[[], Any], timeout: float = 10.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = pred()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


__all__ = ["doc_for", "tool", "turn"]
