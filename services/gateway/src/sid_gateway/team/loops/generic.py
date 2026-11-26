"""The generic agent loop: everything model-specific comes from the agent profile.

Tool names, schemas and argument mapping, prompts, tool-call format (OpenAI ``tool_calls`` with a
text fallback, or Hermes text blocks with results returned as one ``<tool_response>`` user
message), sampling, turn rules (turns-remaining notes, last-turn message, truncated turn ends the
agent), report format (a report tool, or a final ``<answer>``/``<report>`` block whose ids are
extracted), force prompts, context limits and the document view (``native`` or windowed cache) are all
profile settings. Spawned children start fresh (a brief) or forked (a copy of the parent's
transcript and seen ledger).
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx
from openai import OpenAI

from sid_contracts import RankedChunk, WorkerResult, canonical_id

from ...instrumentation import CallLedger, RecordingTransport, prompt_sha256
from ...session import doc_of
from ..admission import SpawnRequest
from ..bus import CANCEL_STATUS, AgentRecord
from ..context import team_roles
from ..docview import TEXT, AgentDocs
from ..profiles import AgentProfile, ToolDef, render
from .toolcalls import Call, hermes_tools_block, parse_text_calls, strip_calls

if TYPE_CHECKING:
    from ..context import AgentContext

log = logging.getLogger(__name__)

DEFAULT_NUDGE = "Every turn must call a tool. Continue, or finish with {{report}}."
DEFAULT_TEXT_NUDGE = "Continue: call a tool, or give your final answer inside <{{report}}></{{report}}>."
MAX_EMPTY_TURNS = 3
CUT_NOTE = "\n[... output cut here: your context window is full]"
MIN_FORCED_TOKENS = 1024


class OpenAIChat:
    """OpenAI-compatible chat client for one agent (slot-pinned when it talks to the gateway's server)."""

    def __init__(
        self, profile: AgentProfile, base_url: str, transport: httpx.BaseTransport, timeout_s: float
    ) -> None:
        self.profile = profile
        self._http = httpx.Client(transport=transport, timeout=httpx.Timeout(timeout_s, connect=10.0))
        self._client = OpenAI(
            base_url=base_url, api_key=profile.endpoint.api_key, http_client=self._http, max_retries=2, timeout=timeout_s
        )
        self.last_choice: dict[str, Any] | None = None

    def call(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int | None = None
    ) -> tuple[Any | None, Any | None, str | None]:
        s = self.profile.sampling
        kwargs: dict[str, Any] = {"model": self.profile.endpoint.model, "messages": messages}
        for key in ("temperature", "top_p", "presence_penalty", "stop", "reasoning_effort"):
            value = getattr(s, key)
            if value is not None:
                kwargs[key] = value
        if max_tokens or s.max_tokens:
            kwargs["max_tokens"] = max_tokens or s.max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if s.extra:
            kwargs["extra_body"] = dict(s.extra)
        if s.logprobs:
            kwargs["logprobs"] = True
        self.last_choice = None
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - the loop ends the agent on a failed call
            log.warning("model call failed: %r", exc)
            return None, None, "error"
        choice = resp.choices[0]
        if s.logprobs:
            # Track B training: the full choice (sampled token ids as logprobs) goes into the trace
            # so sid-train can rebuild the exact trajectory; see training/src/sid_train/trajectory.py.
            self.last_choice = choice.model_dump(mode="json", exclude_none=True)
        return choice.message, resp.usage, choice.finish_reason

    def close(self) -> None:
        self._http.close()


def default_chat_factory(settings: Any, pool: httpx.BaseTransport | None) -> Callable[..., Any]:
    def make(profile: AgentProfile, slot_ref: Callable[[], int | None], ledger: CallLedger) -> OpenAIChat:
        assert pool is not None
        pinned = profile.endpoint.base_url is None
        base_url = profile.endpoint.base_url or settings.llm_base_url
        hints = getattr(settings, "llm_backend", "llamacpp") == "llamacpp"
        transport = RecordingTransport(pool, slot_ref if pinned else None, ledger, llamacpp_hints=hints)
        return OpenAIChat(profile, base_url, transport, settings.llm_timeout_s)

    return make


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


class GenericLoop:
    def __init__(self, ctx: AgentContext) -> None:
        self.ctx = ctx
        rt = ctx.rt
        self.rt = rt
        self.p = rt.profile
        self.task = rt.task
        self.rec = ctx.rec
        self.child = self.rec.spawned
        self.hermes = self.p.tool_format == "hermes"
        self.docs = AgentDocs(rt.team_docs, self.p, seen=self.rec.start.get("seen"))
        sep = rt.corpus_info.chunk_separator
        ctx.mentioned = lambda text: list(dict.fromkeys(doc_of(i, sep) for i in self.docs.ids_in_text(text)))  # type: ignore[method-assign]
        roles = ["search", "read"] + team_roles(rt)
        if "spawn" in roles and self.rec.depth + 1 > self.task.spawn.max_depth:
            roles.remove("spawn")
        if self.p.report.mode == "tool":
            roles.append("report")
        if not self.child and self.p.root_tools is not None:
            roles = [r for r in roles if r in self.p.root_tools]
        self.roles = [r for r in roles if r in self.p.tools]
        self.tools: dict[str, tuple[str, ToolDef]] = {self.p.tools[r].name: (r, self.p.tools[r]) for r in self.roles}
        self.schemas = [self.p.tools[r].schema() for r in self.roles]
        turns = self.p.turns
        budget = (turns.child_max_turns or turns.max_turns) if self.child else turns.max_turns
        if self.rec.start.get("context") == "forked" and not turns.child_max_turns:
            budget = max(turns.max_turns - int(self.rec.start.get("parent_turns", 0)), 5)
        if self.task.spawn.agent_max_turns:
            budget = min(budget, self.task.spawn.agent_max_turns)
        self.max_turns = budget
        limit = self.p.child_context_limit_tokens if self.child else self.p.context_limit_tokens
        self.context_limit = limit or self.p.context_limit_tokens
        self.tag = (self.p.report.child_tag or self.p.report.tag) if self.child else self.p.report.tag
        self.force_prompt = (self.p.report.child_force_prompt or self.p.report.force_prompt) if self.child else self.p.report.force_prompt
        self.client = rt.deps.chat_factory(self.p, lambda: ctx.slot, ctx.ledger)
        self.messages: list[dict[str, Any]] = self._initial_messages()
        self.turns_used = 0
        self.report_ids: list[str] | None = None
        self.final_text: str | None = None
        self.cited: list[str] | None = None
        self.kid_results: list[WorkerResult] = []
        self.invalid_reports = 0
        self.termination = ""
        self.counts: dict[str, int] = {}
        self.search_calls = 0
        self.search_turns = 0
        self.last_tokens = 0
        self.chars_since_usage = sum(len(m.get("content") or "") for m in self.messages)

    # -- prompts

    def _vars(self) -> dict[str, Any]:
        names = {r: t.name for r, t in self.p.tools.items()}
        return {
            "objective": self.p.objective,
            "max_agents": self.task.spawn.max_agents,
            "agent_id": self.rec.agent_id,
            "question": self.task.question,
            **{r: names.get(r, r) for r in ("search", "read", "spawn", "message", "wait", "list", "report")},
        }

    def _system(self) -> str:
        key = "child_system" if self.child and self.p.text("child_system") else "system"
        text = render(self.p.text(key), **self._vars()).rstrip()
        if self.p.current_date:
            text += f"\n\nCurrent date: {self.p.current_date}"
        if self.hermes:
            text += "\n\n" + hermes_tools_block(self.schemas)
        return text

    def _initial_messages(self) -> list[dict[str, Any]]:
        start = self.rec.start
        if start.get("context") == "forked" and start.get("messages"):
            messages = copy.deepcopy(start["messages"])
            messages.append({"role": "user", "content": start.get("brief") or self.rec.query})
            return messages
        user = self.rec.query
        if not self.child and self.p.text("user"):
            user = render(self.p.text("user"), **{**self._vars(), "question": self.rec.query})
        if self.p.turns.first_turn:
            user += render(self.p.turns.first_turn, max=self.max_turns)
        return [{"role": "system", "content": self._system()}, {"role": "user", "content": user}]

    def _append_note(self, text: str) -> None:
        last = self.messages[-1]
        content = str(last.get("content") or "")
        close = "\n</tool_response>"
        if self.p.turns.notes_in_tool_response and self.hermes and last.get("role") == "user" and content.endswith(close):
            last["content"] = content[: -len(close)] + text + close
        elif last.get("role") in ("tool", "user"):
            last["content"] = f"{content}\n\n{text}"
        else:
            self.messages.append({"role": "user", "content": text})
        self.chars_since_usage += len(text)

    # -- model calls

    def _estimate(self) -> int:
        return self.last_tokens + self.chars_since_usage // 3

    def _call(self, tools: list[dict[str, Any]] | None, max_tokens: int | None = None) -> tuple[Any, str | None]:
        n, sha = len(self.messages), prompt_sha256(self.messages, tools)
        started, t0 = time.time(), time.perf_counter()
        message, usage, finish = self.client.call(self.messages, tools, max_tokens)
        ms = (time.perf_counter() - t0) * 1000
        pt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        raw = None
        if message is not None:
            raw = {
                "content": getattr(message, "content", None),
                "reasoning": getattr(message, "reasoning_content", None),
                "tool_calls": [
                    {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                    for tc in (getattr(message, "tool_calls", None) or [])
                ],
                "finish_reason": finish,
            }
            choice = getattr(self.client, "last_choice", None)
            if choice is not None:
                raw["choice"] = choice
        tools_sha = self.ctx.ledger.tool_set(tools)
        self.ctx.ledger.model_calls.append(
            {
                "t": started,
                "ms": ms,
                "failed": message is None,
                "n_messages": n,
                "prompt_sha256": sha,
                "tools": [t["function"]["name"] for t in tools or []],
                "tools_sha256": tools_sha,
                "prompt_tokens": pt,
                "completion_tokens": ct,
            }
        )
        self.ctx.after_call(
            pt,
            ct,
            {"t": started, "ms": ms, "round": 1, "n_messages": n, "prompt_sha256": sha, "tools_sha256": tools_sha, "raw": raw,
             "prompt_tokens": pt, "completion_tokens": ct},  # fmt: skip
        )
        if usage is not None:
            self.last_tokens, self.chars_since_usage = pt + ct, 0
        return message, finish

    def _calls_of(self, message: Any) -> tuple[str, list[Call]]:
        content = getattr(message, "content", None) or ""
        prefix = f"{self.rec.agent_id}-{self.turns_used}-"
        if self.hermes:
            if "<tool_response>" in content:
                content = content[: content.find("<tool_response>")]
            return content, parse_text_calls(content, prefix)
        calls = []
        for tc in getattr(message, "tool_calls", None) or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                calls.append(Call(tc.id, tc.function.name, args if isinstance(args, dict) else {}, tc.function.arguments))
            except (TypeError, ValueError):
                calls.append(Call(tc.id, tc.function.name, {}, tc.function.arguments, "arguments are not valid JSON"))
        if not calls and "<tool_call>" in content:
            calls = parse_text_calls(content, prefix)
            content = strip_calls(content)
        return content, calls

    def _assistant(self, message: Any, content: str, calls: list[Call]) -> None:
        if self.hermes:
            reasoning = getattr(message, "reasoning_content", None)
            text = f"<think>\n{reasoning}\n</think>\n\n{content}" if reasoning and content else content
            self.messages.append({"role": "assistant", "content": text.strip()})
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                # Training rollouts keep the model's own argument text, so the next prompt holds the
                # tokens that are trained on, not a re-serialisation of them.
                verbatim = self.p.sampling.logprobs
                entry["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {
                        "name": c.name,
                        "arguments": c.raw if verbatim and c.raw and not c.error else json.dumps(c.args, ensure_ascii=False),
                    }}
                    for c in calls
                ]  # fmt: skip
            self.messages.append(entry)
        self.chars_since_usage += len(content)

    def _results(self, calls: list[Call], results: list[str]) -> None:
        if self.hermes and self.p.hermes_single_response:
            self.messages.append({"role": "user", "content": "<tool_response>\n" + "\n\n".join(results) + "\n</tool_response>"})
        elif self.hermes:
            combined = "\n".join("<tool_response>\n" + r + "\n</tool_response>" for r in results)
            self.messages.append({"role": "user", "content": combined})
        else:
            for c, r in zip(calls, results, strict=True):
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": r})
        self.chars_since_usage += sum(len(r) for r in results)

    # -- the loop

    def run(self) -> None:
        empty = 0
        while True:
            if self.turns_used >= self.max_turns:
                self.termination = "max_turns"
                break
            if self.context_limit and self._estimate() > self.context_limit - (self.p.sampling.max_tokens or 0):
                self.termination = "context_limit"
                break
            reason = self.ctx.before_call()
            if reason is not None:
                self.ctx.control.stop_reason = reason
                self.termination = "stopped"
                break
            remaining = self.max_turns - self.turns_used
            tools: list[dict[str, Any]] | None = None if self.hermes else self.schemas
            if self.p.report.mode == "tool" and remaining == 1 and self.p.turns.last_turn:
                self._append_note(render(self.p.turns.last_turn, report=self.p.tools["report"].name))
                tools = None if self.hermes else [self.p.tools["report"].schema()]
            elif self.p.turns.turns_remaining and self.turns_used > 0:
                self._append_note(
                    render(self.p.turns.turns_remaining, remaining=remaining, max=self.max_turns, next=self.turns_used + 1)
                )
            text, msgs = self.ctx.inbox()
            if text:
                if self.task.collab.delivery == "next_turn":
                    self.messages.append({"role": "user", "content": text})
                else:
                    self._append_note(text)
                self.ctx.delivered(msgs, self.task.collab.delivery)
            message, finish = self._call(tools)
            self.turns_used += 1
            if message is None:
                self.termination = "llm_error"
                break
            content, calls = self._calls_of(message)
            if finish == "length" and self.p.turns.truncated_turn_ends:
                self._assistant(message, content, [])
                self.termination = "truncated"
                break
            self._assistant(message, content, calls)
            if self.p.report.mode == "text" and self._final_from(content):
                self.termination = "answer"
                break
            if self.p.report.mode == "plain" and not calls and self._final_from(content):
                self.termination = "answer"
                break
            if not calls:
                empty += 1
                if empty >= MAX_EMPTY_TURNS:
                    self.termination = "no_tool_calls"
                    break
                nudge = self.p.turns.nudge or (DEFAULT_NUDGE if self.p.report.mode == "tool" else DEFAULT_TEXT_NUDGE)
                report = self.p.tools["report"].name if self.p.report.mode == "tool" and "report" in self.p.tools else self.tag
                text = render(nudge, report=report)
                self.messages.append({"role": "user", "content": text})
                self.chars_since_usage += len(text)
                continue
            empty = 0
            results = self._execute(calls)
            self._results(calls, results)
            if self.report_ids is not None:
                self.termination = "reported" if self.report_ids else "abstained"
                break
        if self.p.report.mode != "tool" and self.final_text is None:
            self._force_final()
        elif self.p.report.mode == "tool" and self.report_ids is None and self.termination == "context_limit":
            self._force_report()

    def _final_from(self, content: str) -> bool:
        if self.p.report.mode == "plain":
            text = strip_calls(content.split("</think>")[-1])
            if text:
                self.final_text = text
            return bool(text)
        m = re.search(rf"<{self.tag}>(.*?)</{self.tag}>", content, re.DOTALL)
        if m:
            self.final_text = m.group(1).strip()
            if self.tag == self.p.report.tag:
                expl = re.search(r"<explanation>(.*?)</explanation>", content, re.DOTALL)
                if expl:
                    self.final_text = expl.group(1).strip() + "\n\n" + self.final_text
            return True
        return False

    def _make_room(self, prompt: str) -> tuple[bool, int | None]:
        """Cuts the newest tool output (not yet part of any prompt) so a call with ``prompt`` added fits.

        Returns whether the call fits and its output limit: None keeps the profile's, a smaller
        number is what is left of the context (at least MIN_FORCED_TOKENS)."""
        full = self.p.sampling.max_tokens or 0
        need = len(prompt) // 3 + 64
        window = max(self.p.context_limit_tokens or 0, self.context_limit or 0)
        over = (self._estimate() + need + full - window) * 3
        trailing = []
        for m in reversed(self.messages):
            if m.get("role") == "assistant":
                break
            if m.get("role") == "tool" or (self.hermes and str(m.get("content") or "").startswith("<tool_response>")):
                trailing.append(m)
        total = sum(len(m.get("content") or "") for m in trailing)
        if over > 0 and total:
            note = CUT_NOTE + ("\n</tool_response>" if self.hermes else "")
            keep = max(0.0, 1 - (over + len(note) * len(trailing)) / total)
            for m in trailing:
                text = m.get("content") or ""
                cut = text[: int(len(text) * keep)] + note
                self.chars_since_usage += len(cut) - len(text)
                m["content"] = cut
        room = window - self._estimate() - need
        if full and room >= full:
            return True, None
        return room >= MIN_FORCED_TOKENS, room

    def _force_report(self) -> None:
        """Context-limit stop in tool mode: one more call that can only report."""
        report = self.p.tools["report"]
        prompt = render(self.force_prompt or "", report=report.name)
        if not prompt or self.ctx.stopped():
            return
        fits, max_tokens = self._make_room(prompt)
        if not fits:
            return
        self._append_note(prompt)
        message, _ = self._call(None if self.hermes else [report.schema()], max_tokens)
        self.turns_used += 1
        if message is None:
            return
        content, calls = self._calls_of(message)
        self._assistant(message, content, calls)
        if not calls:
            return
        self.invalid_reports = max(self.invalid_reports, 1)
        results = [
            self._execute([c])[0] if c.name == report.name else f"ignored: only {report.name} is available now."
            for c in calls
        ]
        self._results(calls, results)
        if self.report_ids is not None:
            self.termination = f"{self.termination}+forced_report"

    def _force_final(self) -> None:
        if not self.force_prompt or self.ctx.stopped() or self.termination in ("llm_error", "truncated"):
            return
        fits, max_tokens = self._make_room(self.force_prompt)
        if not fits:
            return
        if self.messages[-1].get("role") == "user" and self.hermes:
            self.messages.append({"role": "assistant", "content": "<think>Let me provide my final answer based on all information gathered.</think>"})
        self.messages.append({"role": "user", "content": self.force_prompt})
        message, _ = self._call(None if self.hermes else [], max_tokens)
        self.turns_used += 1
        if message is None:
            return
        content = getattr(message, "content", None) or ""
        self._assistant(message, content, [])
        if self._final_from(content):
            self.termination = f"{self.termination}+forced_answer"

    # -- tools

    def _execute(self, calls: list[Call]) -> list[str]:
        results = []
        searched = False
        for c in calls:
            if c.error:
                results.append(f"Error: {c.error}.")
                continue
            if self.report_ids is not None:
                results.append("ignored: you already reported, so this call did not run.")
                continue
            if c.name not in self.tools:
                results.append(f"Error: unknown tool {c.name!r}. Available: {', '.join(self.tools)}.")
                continue
            role, tool = self.tools[c.name]
            self.counts[role] = self.counts.get(role, 0) + 1
            try:
                out = self._run_tool(role, tool, c.args)
            except Exception as exc:  # noqa: BLE001 - surface tool failures to the model
                log.exception("tool %s failed for %s", c.name, self.ctx.owner)
                out = f"Error: {c.name} failed ({exc.__class__.__name__}: {str(exc)[:200]})"
            searched = searched or role == "search"
            results.append(out)
        if searched:
            self.search_turns += 1
        return results

    def _items(self, tool: ToolDef, args: dict[str, Any], key: str) -> list[Any]:
        items = _list(tool.arg(args, key))
        return items[: tool.max_items] if tool.max_items else items

    def _run_tool(self, role: str, tool: ToolDef, args: dict[str, Any]) -> str:
        ctx = self.ctx
        if role == "search":
            q_key, k_key = tool.args.get("query_item", "query"), tool.args.get("limit_item", "count")
            pairs = [(it.get(q_key), it.get(k_key)) if isinstance(it, dict) else (it, None) for it in self._items(tool, args, "queries")]
            pairs = [(str(q).strip(), k if isinstance(k, int) else None) for q, k in pairs if q is not None and str(q).strip()]
            queries = [q for q, _ in pairs]
            if not queries:
                return "Error: give at least one query."
            t0 = time.perf_counter()
            text, ids = self.docs.search(queries, tool.arg(args, "limit"), tool.arg(args, "snippet_size"), [k for _, k in pairs])
            ms = (time.perf_counter() - t0) * 1000 / len(queries)
            for q in queries:
                ctx.ledger.search_calls.append({"query": q, "top_k": tool.arg(args, "limit"), "ms": ms, "error": None})
            self.search_calls += len(queries)
            ctx.observe([doc_of(i, self.rt.corpus_info.chunk_separator) for i in ids])
            if "search" in self.task.collab.share_on and ids:
                top = list(dict.fromkeys(ids))[: self.task.collab.share_top_n]
                sep = self.rt.corpus_info.chunk_separator
                ctx.share("auto", f'searched "{queries[0]}": ' + ", ".join(self.docs.to_model_id(i) for i in top), [doc_of(i, sep) for i in top])
            return text
        if role == "read":
            i_key, g_key = tool.args.get("id_item", "url"), tool.args.get("goal_item", "goal")
            pairs = [(it.get(i_key), it.get(g_key)) if isinstance(it, dict) else (it, None) for it in self._items(tool, args, "ids")]
            pairs = [(str(r).strip(), g) for r, g in pairs if r is not None and str(r).strip()]
            refs = [r for r, _ in pairs]
            if not refs:
                return "Error: give at least one id."
            text, ids = self.docs.read(refs, tool.arg(args, "goal"), [g for _, g in pairs])
            ctx.observe([doc_of(i, self.rt.corpus_info.chunk_separator) for i in ids])
            return text
        if role == "message":
            return ctx.tool_message(tool.arg(args, "to"), tool.arg(args, "text"))
        if role == "wait":
            return ctx.tool_wait(tool.arg(args, "timeout"))
        if role == "list":
            return ctx.tool_list()
        if role == "spawn":
            label_key, task_key = tool.args.get("label", "label"), tool.args.get("task", "task")
            requests = [
                SpawnRequest(label=str(it.get(label_key) or ""), task=str(it.get(task_key) or ""))
                for it in self._items(tool, args, "list")
                if isinstance(it, dict)
            ]
            return ctx.tool_spawn(requests, self._start_of, self._tree_report)
        if role == "report":
            valid, invalid = self.docs.resolve(_list(tool.arg(args, "ids")))
            if invalid and self.invalid_reports == 0:
                self.invalid_reports += 1
                return (
                    f"Error: unknown ids {', '.join(invalid[:10])}. Report only ids from your results; "
                    f"call {tool.name} again (an empty list means nothing useful was found)."
                )
            self.report_ids = valid[: self.p.report.max_ids]
            return f"Reported {len(self.report_ids)} document(s)."
        return f"Error: {role} is not available."

    def _start_of(self, req: SpawnRequest, child_id: str) -> tuple[str, dict[str, Any]]:
        values = {**self._vars(), "agent_id": child_id, "parent": self.rec.agent_id, "task": req.task}
        if self.task.spawn.context == "forked":
            brief = render(self.p.text("fork_brief", "You are {{agent_id}}, forked from {{parent}}. Your task: {{task}}"), **values)
            snapshot = self.messages[:-1] if self.messages and self.messages[-1].get("role") == "assistant" else self.messages
            return brief, {
                "context": "forked",
                "label": req.label,
                "messages": copy.deepcopy(snapshot),
                "brief": brief,
                "seen": self.docs.seen_snapshot(),
                "parent_turns": self.turns_used,
            }
        template = self.p.text("fresh_brief")
        brief = render(template, **values) if template else req.task
        return brief, {"context": "fresh", "label": req.label, "brief": brief}

    def _tree_report(self, kids: list[AgentRecord]) -> str:
        spawn = self.p.tools["spawn"]
        template = spawn.result_template or "{{label}}: {{report}}"
        parts = []
        for n, kid in enumerate(kids, start=1):
            if kid.result is not None:
                self.kid_results.append(kid.result)
            label = kid.start.get("label") or kid.label or kid.agent_id
            values = {"index": n, "label": label, "task": kid.focus or ""}
            if not kid.report and spawn.failed_template:
                parts.append(render(spawn.failed_template, **values))
                continue
            report = kid.report
            if not report and kid.result is not None:
                report = "reported ids: " + ", ".join(self.docs.to_model_id(r.chunk_id) for r in kid.result.ranked) if kid.result.ranked else "found nothing"
            parts.append(render(template, **values, report=report or "found nothing"))
        return spawn.result_joiner.join(parts)

    # -- result

    def ranked_ids(self) -> list[str]:
        pad = list(self.p.report.pad)
        if self.p.report.mode == "tool":
            if self.report_ids is not None:
                return self.report_ids
            return self.docs.pad([], pad, self.p.report.max_ids) if pad else []
        cited = self.cited = self.docs.ids_in_text(self.final_text or "")
        if not pad:
            return cited[: self.p.report.max_ids]
        children = {
            "child_cited": [r.cited_ids or [] for r in self.kid_results],
            "child_read": [r.read_ids for r in self.kid_results],
            "child_seen": [[c.chunk_id for c in r.ranked] + r.retrieved_docids for r in self.kid_results],
        }
        return self.docs.pad(cited, pad, self.p.report.max_ids, children)

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close:
            close()


def run(ctx: AgentContext) -> tuple[WorkerResult, dict[str, Any]]:
    rt = ctx.rt
    t0 = time.perf_counter()
    loop = GenericLoop(ctx)
    error = None
    try:
        loop.run()
    except Exception as exc:  # noqa: BLE001 - the agent ends with an error result
        log.exception("agent %s crashed", ctx.owner)
        error = repr(exc)
    finally:
        loop.close()
    ids = loop.ranked_ids()
    sep = rt.corpus_info.chunk_separator
    ranked = [
        RankedChunk(
            rank=n,
            chunk_id=data_id,
            canonical_id=canonical_id(rt.task.corpus_id, data_id),
            doc_id=doc_of(data_id, sep),
            backend_score=1.0 / n,
            text=rt.team_docs.docs.get(data_id, {}).get(TEXT, "")[:2000],
        )
        for n, data_id in enumerate(ids, start=1)
    ]
    reason = ctx.control.stop_reason
    status = "ok"
    termination = loop.termination
    if error is not None:
        status = "error"
    elif reason in CANCEL_STATUS:
        status = CANCEL_STATUS[reason]
    elif reason:
        termination = f"stopped:{reason}"
    ctx.rec.report = loop.final_text or ""
    ctx.rec.abstained = loop.report_ids == [] or (loop.p.report.mode != "tool" and loop.final_text is not None and not ids)
    if "finalize" in rt.task.collab.share_on and ids:
        top = ids[: rt.task.collab.share_top_n]
        ctx.share("report", "reported: " + ", ".join(loop.docs.to_model_id(i) for i in top), [doc_of(i, sep) for i in top])
    wr = WorkerResult(
        run_id=rt.task.run_id,
        task_id=ctx.rec.agent_id,
        attempt=ctx.rec.attempt,
        corpus_id=rt.task.corpus_id,
        corpus_version=rt.corpus_info.version,
        profile=rt.profile.name,
        profile_hash=rt.profile.hash,
        status=status,  # type: ignore[arg-type]
        error=error or (reason if status in ("cancelled", "deadline_exceeded") else None),
        finalized=loop.termination in ("reported", "answer") or loop.termination.endswith(("forced_answer", "forced_report")),
        termination_reason=termination,
        ranked=ranked,
        rounds_completed=1,
        tool_calls=dict(loop.counts),
        total_search_calls=loop.search_calls,
        total_search_turns=loop.search_turns,
        retrieved_docids=sorted(loop.docs.seen_order),
        cited_ids=loop.cited,
        read_ids=list(loop.docs.read_order),
        usage=ctx.ledger.usage(),
        slot_id=ctx.slot_history[0] if ctx.slot_history else None,
        queue_ms=rt.queue_ms(ctx),
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )
    extra = {
        "messages": loop.messages,
        "final_text": loop.final_text,
        "report_ids": loop.report_ids,
        "model_ids": [loop.docs.to_model_id(i) for i in ids],
        "max_turns": loop.max_turns,
        "error": error,
    }
    return wr, extra
