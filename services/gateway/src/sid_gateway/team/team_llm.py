"""The team layer for the unchanged T-Search ``RetrieverAgent``, as an ``LLMClient``.

The harness calls ``call(messages, tools)`` with its live per-round message list. Around each call
this wrapper:

- appends the team addendum to the system message at every round start (a round is a new list);
- delivers mailbox messages (``tool_result``: appended to the latest tool/user message;
  ``next_turn``: as a separate user message; ``round_start``: into the round's first user message);
- offers the team tools next to the harness tools and executes the team calls itself. A turn with
  only team calls is answered here and the model is called again (at most
  ``max_team_turns_per_round`` such turns per round). A mixed turn is split: the team calls and
  their results go into the transcript as their own assistant turn, and the harness receives a
  message with only its own tool calls;
- generates auto-share messages from the agent's saves (at the round change), search hits and
  final ranking, and counts team-new documents for the stop rules.

The harness's state, tools, prompts and validation stay untouched; it only sees a model whose
turns contain its own tools.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

from retriever_agent.clients.llm import extract_reasoning, wrap_inline_reasoning

from sid_contracts.text import d_query

from ..instrumentation import prompt_sha256, raw_message
from ..session import doc_of
from .admission import SpawnRequest
from .auto_share import AutoShare
from .bus import AgentRecord
from .context import AgentContext, team_roles
from .profiles import render

SAVE, SEARCH, FINALIZE = "save_and_advance", "search_corpus", "finalize_ranking"


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _payload(content: Any) -> dict[str, Any]:
    head = str(content or "").split("\n\n", 1)[0]
    try:
        value = json.loads(head)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class TeamLLM:
    def __init__(self, inner: Any, ctx: AgentContext, chunk_separator: str | None) -> None:
        self.inner = inner
        self.ctx = ctx
        self.sep = chunk_separator
        profile, task = ctx.profile, ctx.task
        self.collab = task.collab
        self.roles = team_roles(ctx.rt)
        if "spawn" in self.roles and ctx.rec.depth + 1 > task.spawn.max_depth:
            self.roles.remove("spawn")
        self.tools = {profile.tools[r].name: (r, profile.tools[r]) for r in self.roles}
        self.schemas = [profile.tools[r].schema() for r in self.roles]
        self.max_team_turns = profile.turns.max_team_turns_per_round
        self.addendum = self._addendum()
        auto = self.collab.enabled and self.collab.sources in ("auto", "both")
        self.share_on = set(self.collab.share_on) if auto else set()
        templates = profile.texts.get("auto_share")
        self.share = AutoShare(templates if isinstance(templates, dict) else None, self.collab.share_top_n)
        self._round_list: list[dict[str, Any]] | None = None
        self.round_idx = 0
        self._scan_pos = 0
        self.team_turns = 0
        self.team_tool_calls: dict[str, int] = {}

    def _addendum(self) -> str:
        p, task = self.ctx.profile, self.ctx.task
        if not (self.collab.enabled or task.spawn.enabled):
            return ""  # independent agents: the prompt stays exactly the harness's own
        parts = [render(p.text("team.base"), agent_id=self.ctx.rec.agent_id, max_agents=task.spawn.max_agents)]
        if self.collab.enabled:
            parts.append(p.text("team.messages"))
        if self.roles:
            lines = "\n".join(f"- {p.tools[r].name}: {' '.join(p.tools[r].description.split())}" for r in self.roles)
            parts.append(render(p.text("team.tools"), tool_lines=lines))
        if task.spawn.enabled and "spawn" in self.roles:
            key = "team.tree" if task.spawn.style == "tree" else "team.peer"
            parts.append(render(p.text(key), spawn=p.tools["spawn"].name))
        return "\n\n".join(x for x in parts if x.strip())

    # -- harness LLMClient protocol

    def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[Any | None, Any | None]:
        if messages is not self._round_list:
            self._new_round(messages)
        while True:
            self._scan(messages)
            offered = self.schemas if self.team_turns < self.max_team_turns else []
            call_tools = tools + offered
            if self.ctx.before_call() is not None:
                return self.inner.call(messages, call_tools)  # returns (None, None): stop before the call
            if self.collab.delivery != "round_start":
                text, msgs = self.ctx.inbox()
                if text:
                    self._insert(messages, text)
                    self.ctx.delivered(msgs, self.collab.delivery)
            n_messages, sha = len(messages), prompt_sha256(messages, call_tools)
            started, t0 = time.time(), time.perf_counter()
            message, usage = self.inner.call(messages, call_tools)
            pt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
            ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
            self.ctx.after_call(
                pt,
                ct,
                {
                    "t": started,
                    "ms": (time.perf_counter() - t0) * 1000,
                    "round": self.round_idx,
                    "n_messages": n_messages,
                    "prompt_sha256": sha,
                    "tools": [t["function"]["name"] for t in call_tools],
                    "tools_sha256": self.ctx.ledger.tool_set(call_tools),
                    "raw": raw_message(message) if message is not None else None,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                },
            )
            if message is None:
                return None, None
            calls = list(message.tool_calls or [])
            team = [tc for tc in calls if offered and tc.function.name in self.tools]
            if not team:
                return message, usage
            harness = [tc for tc in calls if tc not in team]
            content = wrap_inline_reasoning(extract_reasoning(message), message.content or "")
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {"id": tc.id, "type": tc.type, "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in team
                    ],
                }
            )
            for tc in team:
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": self._run_team_tool(tc)})
            self._scan_pos = len(messages)
            if harness:
                return SimpleNamespace(content="", tool_calls=harness, reasoning_content=None), usage
            self.team_turns += 1

    # -- rounds, delivery, scanning

    def _new_round(self, messages: list[dict[str, Any]]) -> None:
        prev = self._round_list
        if prev is not None:
            self._scan(prev)
            if "save" in self.share_on:
                self._share_save(prev)
        self._round_list = messages
        self.round_idx += 1
        self._scan_pos = 0
        self.team_turns = 0
        if self.addendum and messages and messages[0].get("role") == "system":
            messages[0]["content"] = f"{messages[0]['content']}\n\n{self.addendum}"
        if self.collab.enabled and self.collab.delivery == "round_start" and len(messages) > 1:
            text, msgs = self.ctx.inbox()
            if text:
                messages[1]["content"] = f"{messages[1]['content']}\n\n{text}"
                self.ctx.delivered(msgs, "round_start")

    def _insert(self, messages: list[dict[str, Any]], text: str) -> None:
        last = messages[-1] if messages else None
        if self.collab.delivery == "tool_result" and last is not None and last.get("role") in ("tool", "user"):
            last["content"] = f"{last.get('content') or ''}\n\n{text}"
        else:
            messages.append({"role": "user", "content": text})

    def _scan(self, messages: list[dict[str, Any]]) -> None:
        """Reads the tool results added to the current round's list since the last scan."""
        calls: dict[str, dict[str, Any]] = {}
        for msg in messages[: self._scan_pos]:
            for tc in msg.get("tool_calls") or []:
                calls[tc.get("id")] = tc.get("function") or {}
        for msg in messages[self._scan_pos :]:
            for tc in msg.get("tool_calls") or []:
                calls[tc.get("id")] = tc.get("function") or {}
            if msg.get("role") != "tool":
                continue
            fn = calls.get(msg.get("tool_call_id")) or {}
            if fn.get("name") != SEARCH:
                continue
            hits = [str(r.get("chunk_id")) for r in _payload(msg.get("content")).get("results", []) if isinstance(r, dict)]
            if not hits:
                continue
            self.ctx.observe([doc_of(h, self.sep) for h in hits])
            if "search" in self.share_on:
                query = str(_args(fn.get("arguments")).get("query", ""))
                self.ctx.share("auto", self.share.search(query, hits))
        self._scan_pos = len(messages)

    def _share_save(self, prev: list[dict[str, Any]]) -> None:
        for msg in reversed(prev):
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != SAVE:
                    continue
                args = _args(fn.get("arguments"))
                saved = [
                    (str(s.get("chunk_id")), str(s.get("reason") or ""))
                    for s in args.get("saved_chunks") or []
                    if isinstance(s, dict) and s.get("chunk_id")
                ]
                unresolved = [str(u) for u in args.get("unresolved_concepts") or []]
                self.ctx.share("auto", self.share.save(self.round_idx, saved, unresolved, str(args.get("next_round_goal", ""))))
                return

    def finish(self, result: Any, reasons: dict[str, str]) -> None:
        """After ``retrieve()`` returns: count the last turn's documents and share the final ranking."""
        if result is None:
            return
        if self._round_list is not None:
            self._scan(self._round_list)
        if "finalize" in self.share_on and result.termination_reason == "finalized" and result.documents:
            coverage = result.final_coverage_declaration or {}
            ranked = [(d.chunk_id, reasons.get(d.chunk_id, "")) for d in result.documents]
            self.ctx.share(
                "report",
                self.share.finalize(ranked, coverage.get("covered_concepts", []), coverage.get("unresolved_concepts", [])),
            )

    # -- team tools

    def _run_team_tool(self, tc: Any) -> str:
        role, tool = self.tools[tc.function.name]
        self.team_tool_calls[role] = self.team_tool_calls.get(role, 0) + 1
        raw = tc.function.arguments
        try:
            args = json.loads(raw or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
        except (TypeError, ValueError) as exc:
            return f"error: invalid arguments ({exc})"
        self.ctx.bus.event("team_tool", self.ctx.rec.agent_id, tool=role, round=self.round_idx)
        if role == "message":
            return self.ctx.tool_message(tool.arg(args, "to"), tool.arg(args, "text"))
        if role == "wait":
            return self.ctx.tool_wait(tool.arg(args, "timeout"))
        if role == "list":
            return self.ctx.tool_list()
        items = tool.arg(args, "list") or []
        label_key, task_key = tool.args.get("label", "label"), tool.args.get("task", "task")
        requests = [
            SpawnRequest(label=str(it.get(label_key) or ""), task=str(it.get(task_key) or ""))
            for it in (items if isinstance(items, list) else [])
            if isinstance(it, dict)
        ]
        return self.ctx.tool_spawn(requests, self._start_of, self._tree_report)

    def _start_of(self, req: SpawnRequest, child_id: str) -> tuple[str, dict[str, Any]]:
        query = d_query(self.ctx.task.question, req.task)
        return query, {"context": "fresh", "query": query}

    @staticmethod
    def _tree_report(kids: list[AgentRecord]) -> str:
        blocks = []
        for kid in kids:
            ranked = kid.result.ranked[:10] if kid.result is not None else []
            head = f"{kid.agent_id} ({kid.label}), focus: {kid.focus}"
            if not ranked:
                blocks.append(f"{head}\n  found nothing to rank")
                continue
            lines = [f"  {r.chunk_id}: {r.reason or '(no reason given)'}" for r in ranked]
            blocks.append(head + "\n" + "\n".join(lines))
        return "Helpers finished:\n" + "\n\n".join(blocks)
