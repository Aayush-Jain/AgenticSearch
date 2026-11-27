"""Qwen coordinator: plans T-Search assignments (D1/D2) and decides on one follow-up (D2).

Output is constrained by a JSON schema that llama-server compiles to a grammar; the schema's
``maxItems`` is the agent cap, so the model cannot exceed it. Pydantic and the graph re-check it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from sid_contracts import AssessDecision, Assignment, Plan, stable_hash
from sid_contracts.text import (  # noqa: F401  (re-exported for graph.py and callers)
    D_QUERY_TEMPLATE,
    D_QUERY_TEMPLATE_ID,
    d_query,
    is_duplicate,
    jaccard,
    signature,
)

from .retry import request_with_retry

PROMPT_VERSION = "coord-v2"

PLAN_SYSTEM = """You are the planning coordinator of a document-retrieval system. You never answer questions and never guess answers.

For each question you decide how many independent search agents to launch and what each one should focus on. Every agent receives the full original question plus its own focus, then runs several rounds of keyword (BM25) searches over a fixed document collection and returns a ranked list of supporting documents. The lists of all agents are fused into one ranking.

Guidelines:
- Use 1 agent when the question has a single clear search target.
- Use more agents when the question combines several independent constraints, entities or clues that are best searched separately. Never exceed the budget you are given.
- Each focus is one short instruction naming a distinct clue or sub-question to search for, using wording from the question. Foci must not overlap.
- Do not include candidate answers, names or facts that are not in the question.
- Keep each rationale to one sentence."""

PLAN_USER = """Question:
{question}

Agent budget: between 1 and {cap} agents.
Reply with JSON: rationale, num_agents, assignments (exactly num_agents items, each with focus and rationale)."""

ASSESS_SYSTEM = """You are the coordinator of a document-retrieval system reviewing the first wave of search agents. You never answer questions and never guess answers.

You see the question, the foci already searched, the clues the agents reported as unresolved, and the top documents found so far. Decide whether one more search agent with a new focus is likely to find missing supporting documents. Stop when the documents already cover every clue of the question, or when no specific clue is still missing. A follow-up focus must target a clue that is still missing and must differ from the foci already used. Keep the rationale to one sentence."""

ASSESS_USER = """Question:
{question}

Foci already used:
{foci}

Unresolved clues reported by agents:
{unresolved}

Top documents so far:
{evidence}

Agents remaining: {remaining}.
Reply with JSON: rationale, stop, followup (null when stop is true; an object with focus and rationale when stop is false)."""

CLUES_SYSTEM = """You prepare a question for document review. You never answer questions and never guess answers.

Split the question into its separate clues: each clue is one condition a supporting document must establish (an entity, date, place, number, relation or event). Write each clue as a short self-contained statement using the question's own wording, and keep every detail of the question in some clue. Do not add facts that are not in the question."""

CLUES_USER = """Question:
{question}

Reply with JSON: clues (between 1 and {max_clues} items)."""

READ_SYSTEM = """You check one passage of a document against numbered clues from a question. You never answer the question and never use outside knowledge.

For each clue that this passage itself clearly supports, give the clue number and a short exact quote from the passage (at most 40 words) that supports it. A clue is supported only if the passage states it, not if it merely mentions a related topic. Also list up to 3 names of the people, places, works or organisations that the supported clues are about, exactly as written in the passage. Returning no clues is a valid answer."""

READ_USER = """Question:
{question}

Clues:
{clues}

Passage from document {doc_id}{title}:
{passage}

Reply with JSON: supported (clue number and quote for each supported clue), names."""

DEEP_ASSESS_SYSTEM = """You are the coordinator of a document-retrieval system reviewing the first wave of search agents. You never answer questions and never guess answers.

You read the top documents found so far in full and checked them against the question's clues. You see which clues the documents support (with quotes) and which are still unsupported, plus what each agent reported: its focus, the concepts it covered and those it left unresolved. Decide whether one more search agent with a new focus is likely to find missing supporting documents.

Stop when every clue is supported by a document. Otherwise give one follow-up focus aimed at the most important unsupported clue. The focus may name the people, places or works the documents point to (for example, to confirm a clue about them), must differ from the foci already used, and must not state facts that no document or agent reported. Keep the rationale to one sentence."""

DEEP_ASSESS_USER = """Question:
{question}

Clues checked against the top {n_docs} documents:
{coverage}

Names the supporting passages are about:
{names}

Agents so far:
{agents}

Agents remaining: {remaining}.
Reply with JSON: rationale, stop, followup (null when stop is true; an object with focus and rationale when stop is false)."""

MAX_CLUES = 10

_ASSIGNMENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["focus", "rationale"],
    "properties": {
        "focus": {"type": "string", "minLength": 3, "maxLength": 300},
        "rationale": {"type": "string", "maxLength": 300},
    },
}


def plan_schema(cap: int) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["rationale", "num_agents", "assignments"],
        "properties": {
            "rationale": {"type": "string", "maxLength": 400},
            "num_agents": {"type": "integer", "minimum": 1, "maximum": cap},
            "assignments": {"type": "array", "minItems": 1, "maxItems": cap, "items": _ASSIGNMENT_SCHEMA},
        },
    }


def assess_schema() -> dict[str, Any]:
    """Either stop with no follow-up, or continue with one; "continue without a follow-up" is unrepresentable."""

    def branch(stop: bool, followup: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["rationale", "stop", "followup"],
            "properties": {
                "rationale": {"type": "string", "maxLength": 400},
                "stop": {"const": stop},
                "followup": followup,
            },
        }

    return {"anyOf": [branch(True, {"type": "null"}), branch(False, _ASSIGNMENT_SCHEMA)]}


def clues_schema(max_clues: int = MAX_CLUES) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["clues"],
        "properties": {
            "clues": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_clues,
                "items": {"type": "string", "minLength": 3, "maxLength": 300},
            }
        },
    }


def read_schema(n_clues: int) -> dict[str, Any]:
    support = {
        "type": "object",
        "additionalProperties": False,
        "required": ["clue", "quote"],
        "properties": {
            "clue": {"type": "integer", "minimum": 1, "maximum": n_clues},
            "quote": {"type": "string", "maxLength": 400},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["supported", "names"],
        "properties": {
            "supported": {"type": "array", "maxItems": n_clues, "items": support},
            "names": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 120}},
        },
    }


# --------------------------------------------------------------------------- task signatures


def dedup_assignments(assignments: list[Assignment], threshold: float) -> tuple[list[Assignment], list[Assignment]]:
    kept: list[Assignment] = []
    dropped: list[Assignment] = []
    for a in assignments:
        (dropped if is_duplicate(a.focus, [k.focus for k in kept], threshold) else kept).append(a)
    return kept, dropped


PROMPTS_HASH = stable_hash(
    {
        "version": PROMPT_VERSION,
        "plan": [PLAN_SYSTEM, PLAN_USER, plan_schema(cap=1)],
        "assess": [ASSESS_SYSTEM, ASSESS_USER, assess_schema()],
        "d_query": [D_QUERY_TEMPLATE_ID, D_QUERY_TEMPLATE],
    }
)
DEEP_PROMPTS_HASH = stable_hash(
    {
        "base": PROMPTS_HASH,
        "clues": [CLUES_SYSTEM, CLUES_USER, clues_schema()],
        "read": [READ_SYSTEM, READ_USER, read_schema(1)],
        "assess": [DEEP_ASSESS_SYSTEM, DEEP_ASSESS_USER],
    }
)


def prompts_hash(deep_assess: bool) -> str:
    """The prompts a variant's coordinator uses; D1/D2 keep the hash their manifests recorded."""
    return DEEP_PROMPTS_HASH if deep_assess else PROMPTS_HASH


# --------------------------------------------------------------------------- client


class CoordinatorUnavailable(RuntimeError):
    """The coordinator server stayed unreachable; the run fails as infrastructure, never as a fallback."""


@dataclass
class CoordinatorCall:
    kind: str
    ok: bool
    parsed: dict[str, Any] | None = None
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {"kind": self.kind, "ok": self.ok, "error": self.error, **self.usage}


class Coordinator(Protocol):
    identity: dict[str, Any]

    async def plan(self, question: str, cap: int) -> tuple[Plan | None, CoordinatorCall]: ...

    async def assess(
        self, question: str, foci: list[str], unresolved: list[str], evidence: list[tuple[str, str]], remaining: int
    ) -> tuple[AssessDecision | None, CoordinatorCall]: ...


class DeepCoordinator(Coordinator, Protocol):
    """The calls of the reading assessor (variants with ``deep_assess``)."""

    async def clues(self, question: str) -> tuple[list[str] | None, CoordinatorCall]: ...

    async def read(
        self, question: str, clues: list[str], doc_id: str, title: str, passage: str
    ) -> tuple[dict[str, Any] | None, CoordinatorCall]: ...

    async def assess_deep(
        self, question: str, n_docs: int, coverage: str, names: str, agents: str, remaining: int
    ) -> tuple[AssessDecision | None, CoordinatorCall]: ...


class QwenCoordinator:
    """Raw OpenAI-compatible chat calls to the coordinator llama-server (no SDK, no proxy)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001/v1",
        model: str = "qwen3-4b-instruct-2507",
        temperature: float = 0.0,
        seed: int | None = 0,
        max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 300.0,
        max_unavailable_s: float = 600.0,
        record: bool = False,
        llamacpp_hints: bool = True,
    ) -> None:
        """``record`` (Track B training, one instance per episode): keep every call's messages and raw
        choice (with logprobs) in ``self.records``, so the coordinator's own tokens can be trained.
        ``seed=None`` sends no seed: GRPO's attempts at one question must sample different plans.
        ``llamacpp_hints=False`` drops ``cache_prompt`` for vLLM."""
        self._base = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._seed = seed
        self._max_tokens = max_tokens
        self._max_unavailable_s = max_unavailable_s
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0))
        self._record = record
        self._hints = llamacpp_hints
        self.records: list[dict[str, Any]] = []
        self.identity = {
            "base_url": self._base,
            "model": model,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "prompt_version": PROMPT_VERSION,
            "prompts_hash": PROMPTS_HASH,
            "d_query_template": D_QUERY_TEMPLATE_ID,
        }

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _chat(self, kind: str, system: str, user: str, schema: dict[str, Any]) -> CoordinatorCall:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": kind, "strict": True, "schema": schema}},
        }
        if self._seed is not None:
            body["seed"] = self._seed
        if self._hints:
            body["cache_prompt"] = True
        if self._record:
            body["logprobs"] = True
        t0 = time.perf_counter()
        r = await request_with_retry(
            lambda: self._client.post(f"{self._base}/chat/completions", json=body),
            "coordinator",
            CoordinatorUnavailable,
            self._max_unavailable_s,
        )
        try:
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPStatusError, ValueError) as exc:
            return CoordinatorCall(kind, False, error=f"http: {exc!r}", usage={"ms": (time.perf_counter() - t0) * 1000})
        usage = {
            "ms": (time.perf_counter() - t0) * 1000,
            "prompt_tokens": data.get("usage", {}).get("prompt_tokens", 0),
            "completion_tokens": data.get("usage", {}).get("completion_tokens", 0),
            "finish_reason": data["choices"][0].get("finish_reason"),
        }
        content = data["choices"][0]["message"].get("content") or ""
        try:
            call = CoordinatorCall(kind, True, parsed=json.loads(content), usage=usage)
        except ValueError as exc:
            call = CoordinatorCall(kind, False, error=f"json: {exc}", usage=usage | {"raw": content[:2000]})
        if self._record:
            self.records.append({"kind": kind, "ok": call.ok, "messages": messages, "choice": data["choices"][0]})
        return call

    async def plan(self, question: str, cap: int) -> tuple[Plan | None, CoordinatorCall]:
        call = await self._chat("plan", PLAN_SYSTEM, PLAN_USER.format(question=question, cap=cap), plan_schema(cap))
        if not call.ok:
            return None, call
        try:
            return Plan.model_validate(call.parsed), call
        except ValidationError as exc:
            call.ok, call.error = False, f"schema: {exc.errors()[:3]}"
            return None, call

    async def assess(
        self, question: str, foci: list[str], unresolved: list[str], evidence: list[tuple[str, str]], remaining: int
    ) -> tuple[AssessDecision | None, CoordinatorCall]:
        user = ASSESS_USER.format(
            question=question,
            foci="\n".join(f"- {f}" for f in foci) or "- (the original question)",
            unresolved="\n".join(f"- {u}" for u in unresolved) or "- (none reported)",
            evidence="\n\n".join(f"[{i}] {doc_id}: {text}" for i, (doc_id, text) in enumerate(evidence, 1)) or "(none)",
            remaining=remaining,
        )
        return self._decision(await self._chat("assess", ASSESS_SYSTEM, user, assess_schema()))

    @staticmethod
    def _decision(call: CoordinatorCall) -> tuple[AssessDecision | None, CoordinatorCall]:
        if not call.ok:
            return None, call
        try:
            return AssessDecision.model_validate(call.parsed), call
        except ValidationError as exc:
            call.ok, call.error = False, f"schema: {exc.errors()[:3]}"
            return None, call

    async def clues(self, question: str) -> tuple[list[str] | None, CoordinatorCall]:
        user = CLUES_USER.format(question=question, max_clues=MAX_CLUES)
        call = await self._chat("clues", CLUES_SYSTEM, user, clues_schema())
        if not call.ok:
            return None, call
        clues = [c.strip() for c in (call.parsed or {}).get("clues", []) if isinstance(c, str) and c.strip()]
        if not clues:
            call.ok, call.error = False, "schema: no clues"
            return None, call
        return clues[:MAX_CLUES], call

    async def read(
        self, question: str, clues: list[str], doc_id: str, title: str, passage: str
    ) -> tuple[dict[str, Any] | None, CoordinatorCall]:
        user = READ_USER.format(
            question=question,
            clues="\n".join(f"{i}. {c}" for i, c in enumerate(clues, 1)),
            doc_id=doc_id,
            title=f" ({title})" if title else "",
            passage=passage,
        )
        call = await self._chat("read", READ_SYSTEM, user, read_schema(len(clues)))
        if not call.ok:
            return None, call
        parsed = call.parsed or {}
        supported = [
            {"clue": s["clue"], "quote": str(s.get("quote", ""))}
            for s in parsed.get("supported", [])
            if isinstance(s, dict) and isinstance(s.get("clue"), int) and 1 <= s["clue"] <= len(clues)
        ]
        names = [str(n) for n in parsed.get("names", []) if str(n).strip()][:3]
        return {"supported": supported, "names": names}, call

    async def assess_deep(
        self, question: str, n_docs: int, coverage: str, names: str, agents: str, remaining: int
    ) -> tuple[AssessDecision | None, CoordinatorCall]:
        user = DEEP_ASSESS_USER.format(
            question=question, n_docs=n_docs, coverage=coverage, names=names, agents=agents, remaining=remaining
        )
        return self._decision(await self._chat("assess", DEEP_ASSESS_SYSTEM, user, assess_schema()))
