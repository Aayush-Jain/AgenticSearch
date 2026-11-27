"""The teams used by the crash/recovery tests (shared by the test and its child process).

sid peer team: root searches, forks root.1, messages it and reports; root.1 searches until root's
message has arrived, then reports. Gates make every boundary reachable regardless of thread timing.

T-Search round team: w1 searches, saves (round transition, auto-shared to w0) and finalizes; w0
searches and finalizes.
"""

from __future__ import annotations

import re
from typing import Any

from conftest import doc_for, tool, turn
from team_fakes import ChatScripts, Scripts, chat_tool, chat_turn, finalize, search, team_task, wait_for

from sid_contracts import TeamTask
from sid_gateway.team import TeamStore

SIX = re.compile(r'id="(\d{6})(?:#[^"]*)?"')


def scenario_task() -> TeamTask:
    return team_task(
        agents=("root",),
        profile="searchswarm-sid",
        collab={"enabled": True, "sources": "model", "share_on": []},
        spawn={"enabled": True, "style": "peer", "context": "fresh"},
        run_id="run-crash",
    )


def round_task() -> TeamTask:
    return team_task(collab={"enabled": True, "delivery": "round_start", "share_on": ["save", "finalize"]}, run_id="run-crash-round")


def _first_id(messages) -> str:  # type: ignore[no-untyped-def]
    for m in messages:
        if m["role"] == "tool":
            found = SIX.findall(m["content"])
            if found:
                return found[0]
    raise AssertionError("no id in the transcript")


def chats(store: TeamStore) -> ChatScripts:
    team = scenario_task().request_id

    def message_exists() -> object:
        return store.messages(team)

    def after_message(item):  # type: ignore[no-untyped-def]
        def run(messages):  # type: ignore[no-untyped-def]
            wait_for(message_exists, 20)
            return item(messages) if callable(item) else item

        return run

    return ChatScripts(
        {
            "root": [
                chat_turn(chat_tool("search", queries=["alpha"])),
                chat_turn(chat_tool("fork", agents=[{"name": "b", "task": "check the beta dates"}])),
                chat_turn(chat_tool("message", to=["b"], text="alpha looks settled; focus on beta")),
                lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=[_first_id(msgs)])),
            ],
            "root.1": [
                chat_turn(chat_tool("search", queries=["beta"])),
                after_message(chat_turn(chat_tool("search", queries=["gamma"]))),
                lambda msgs: chat_turn(chat_tool("report_helpful_ids", ids=[_first_id(msgs)])),
            ],
        }
    )


def round_scripts() -> Scripts:
    save = tool(
        "save_and_advance",
        saved_chunks=[{"chunk_id": doc_for("q1", 0), "reason": "saved: names the alpha entity clearly"}],
        drop_from_saved=[],
        covered_concepts=["alpha"],
        unresolved_concepts=["beta"],
        round_summary="Searched six angles on alpha and found one solid supporting chunk for it.",
        next_round_goal="Find direct evidence for the beta constraint.",
    )
    return Scripts(
        {
            "w0": [turn(search("z1")), turn(finalize(doc_for("z1", 0)))],
            "w1": [turn(*[search(f"q{i}") for i in range(1, 6)]), turn(search("q6")), turn(save), turn(finalize(doc_for("q1", 0)))],
        }
    )


def scenario(boundary: str, store: TeamStore) -> tuple[TeamTask, dict[str, Any]]:
    """The team and its make_deps model scripts for a crash boundary."""
    if boundary == "round":
        return round_task(), {"scripts": round_scripts()}
    return scenario_task(), {"chats": chats(store)}
