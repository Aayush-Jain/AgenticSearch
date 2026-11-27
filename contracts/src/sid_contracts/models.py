from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# 2: team runs (TeamTask, TeamResult, RunOutput.team). Version-1 rows still validate: every field
# added since is optional.
SCHEMA_VERSION = 2


def canonical_id(corpus_id: str, native_id: str) -> str:
    return f"{corpus_id}:{native_id}"


def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- search-svc


class SearchRequest(_Model):
    query: str
    top_k: int = 5


class SearchHit(_Model):
    doc_id: str
    snippet: str
    score: float


class SearchResponse(_Model):
    """Wire shape expected by the upstream ``HttpSearchClient``."""

    result: list[SearchHit]


class RankRequest(_Model):
    query: str
    top_k: int = Field(default=100, ge=1, le=1000)


class RankedDoc(_Model):
    doc_id: str
    score: float


class RankResponse(_Model):
    result: list[RankedDoc]


class DocsRequest(_Model):
    ids: list[str] = Field(max_length=200)
    max_tokens: int = Field(default=512, ge=16, le=32768)


class DocText(_Model):
    doc_id: str
    found: bool
    text: str = ""


class DocsResponse(_Model):
    docs: list[DocText]


class CorpusInfo(_Model):
    corpus_id: str
    version: str
    backend: str
    doc_count: int
    index_fingerprint: str
    registry_sha256: str | None
    snippet_policy: dict[str, Any]
    chunk_separator: str | None = None


# --------------------------------------------------------------------------- workers


GatewayStatus = Literal["ok", "deadline_exceeded", "cancelled", "error"]
JobStatus = Literal["queued", "running", "done"]


class RankedChunk(_Model):
    rank: int = Field(ge=1)
    chunk_id: str
    canonical_id: str
    doc_id: str
    backend_score: float = 0.0
    retrieval_query: str = ""
    reason: str = Field(default="", description="T-Search's own reason for keeping this chunk.")
    text: str = ""


class Usage(_Model):
    model_calls: int = 0
    failed_model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    processed_prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    draft_tokens: int = 0
    draft_tokens_accepted: int = 0
    model_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    search_calls: int = 0
    search_errors: int = 0
    search_ms: float = 0.0

    @classmethod
    def total(cls, items: Iterable[Usage]) -> Usage:
        out = cls()
        for item in items:
            for name in cls.model_fields:
                setattr(out, name, getattr(out, name) + getattr(item, name))
        return out


class WorkerTask(_Model):
    schema_version: int = SCHEMA_VERSION
    run_id: str
    task_id: str
    attempt: int = Field(default=1, ge=1)
    query: str = Field(min_length=1, description="Exact text passed to RetrieverAgent.retrieve().")
    focus: str | None = None
    corpus_id: str
    profile: str = "reference"
    deadline_s: float | None = Field(default=None, gt=0)

    @property
    def request_id(self) -> str:
        return f"{self.run_id}/{self.task_id}/a{self.attempt}"


class WorkerResult(_Model):
    schema_version: int = SCHEMA_VERSION
    run_id: str
    task_id: str
    attempt: int
    corpus_id: str
    corpus_version: str = ""
    profile: str
    profile_hash: str = ""
    status: GatewayStatus
    finalized: bool = False
    termination_reason: str = ""
    ranked: list[RankedChunk] = Field(default_factory=list)
    rounds_completed: int = 0
    tool_calls: dict[str, int] = Field(default_factory=dict)
    total_search_calls: int = 0
    total_search_turns: int = 0
    finalize_reject_count: int = 0
    save_and_advance_count: int = 0
    search_duplicate_count: int = 0
    retrieved_docids: list[str] = Field(default_factory=list)
    cited_ids: list[str] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Chunk ids a text-answering agent's final answer cites, in order of first mention; None for agents that report a ranking.",
    )  # fmt: skip
    read_ids: list[str] = Field(default_factory=list, exclude_if=lambda v: not v, description="Chunk ids the agent opened, in order.")
    covered_concepts: list[str] = Field(default_factory=list)
    unresolved_concepts: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    slot_id: int | None = None
    queue_ms: float = 0.0
    elapsed_ms: float = 0.0
    trace_ref: str | None = None
    trace_sha256: str | None = None
    error: str | None = None


class RetrievalJob(_Model):
    request_id: str
    status: JobStatus
    task: WorkerTask
    queue_position: int | None = None
    slot_id: int | None = None
    submitted_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: WorkerResult | None = None


# --------------------------------------------------------------------------- coordinator


class Assignment(_Model):
    focus: str = Field(min_length=3, max_length=600)
    rationale: str = Field(default="", max_length=800)


class Plan(_Model):
    num_agents: int = Field(ge=1)
    rationale: str = ""
    assignments: list[Assignment] = Field(min_length=1)


class AssessDecision(_Model):
    stop: bool
    rationale: str = ""
    followup: Assignment | None = None


# --------------------------------------------------------------------------- teams (M4 mailbox, M5 spawning)


DeliveryMode = Literal["next_turn", "tool_result", "round_start"]
MessageSources = Literal["auto", "model", "both"]
ShareEvent = Literal["save", "finalize", "search"]
SpawnStyle = Literal["peer", "tree"]
SpawnContext = Literal["fresh", "forked"]
ScheduleMode = Literal["free", "turn_lockstep", "sim_latency"]
MessageKind = Literal["model", "auto", "report", "system"]


class CollabConfig(_Model):
    """The mailbox. ``auto`` messages are generated from an agent's own saves, final rankings or
    search hits; ``model`` messages are written by the agent with its message tool."""

    enabled: bool = False
    delivery: DeliveryMode = "tool_result"
    sources: MessageSources = "auto"
    share_on: list[ShareEvent] = Field(default_factory=lambda: ["save", "finalize"])
    max_message_chars: int = Field(default=1500, ge=100, le=20000)
    max_batch: int = Field(default=4, ge=1, le=50, description="Messages per delivery; the rest wait for the next.")
    share_top_n: int = Field(default=5, ge=1, le=20, description="Documents listed per auto-share message.")


class SpawnConfig(_Model):
    """Agent-initiated spawning plus the team stop rules (which also apply with spawning off)."""

    enabled: bool = False
    style: SpawnStyle = "peer"
    context: SpawnContext = "fresh"
    max_agents: int = Field(default=3, ge=1, le=128, description="Team cap over the whole task, root and finished agents included.")
    max_live: int = Field(
        default=0, ge=0, le=64, exclude_if=lambda v: v == 0,
        description="Agents not yet finished at any one time, root included; 0 = max_agents.",
    )  # fmt: skip
    max_depth: int = Field(default=2, ge=0, le=8)
    max_children: int = Field(default=2, ge=0, le=128, description="Children per parent.")
    focus_dedup: bool = Field(default=True, exclude_if=lambda v: v, description="Refuse a task that duplicates an existing agent's focus.")
    focus_dedup_jaccard: float = Field(default=0.8, gt=0, le=1)
    min_turns_before_spawn: int = Field(default=0, ge=0)
    min_deadline_left_s: float = Field(default=60.0, ge=0, description="No spawns when less time is left.")
    agent_no_progress_turns: int = Field(default=0, ge=0, description="0 = off.")
    team_no_progress_turns: int = Field(default=0, ge=0, description="0 = off.")
    agent_max_turns: int = Field(default=0, ge=0, description="0 = the loop's own limit.")
    wait_timeout_s: float = Field(default=120.0, gt=0)
    team_max_model_calls: int = Field(default=0, ge=0, description="0 = unlimited.")
    team_max_tokens: int = Field(default=0, ge=0, description="Prompt + completion tokens; 0 = unlimited.")


class LatencyProfile(_Model):
    """Modelled cost of one agent step for ``sim_latency`` scheduling."""

    prefill_tok_s: float = Field(default=1000.0, gt=0)
    decode_tok_s: float = Field(default=30.0, gt=0)
    search_ms: float = Field(default=150.0, ge=0)


class ScheduleConfig(_Model):
    mode: ScheduleMode = "free"
    max_turn_lead: int = Field(default=1, ge=0, description="turn_lockstep: turns ahead of the slowest live agent.")
    max_lead_s: float = Field(default=2.0, ge=0, description="sim_latency: simulated seconds ahead.")
    latency: LatencyProfile = Field(default_factory=LatencyProfile)


class AgentSpec(_Model):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    query: str = Field(min_length=1, description="Exact first user input of the agent.")
    focus: str | None = None


class TeamTask(_Model):
    schema_version: int = SCHEMA_VERSION
    run_id: str
    team_id: str = "team"
    attempt: int = Field(default=1, ge=1)
    question: str = Field(min_length=1)
    corpus_id: str
    agent_profile: str
    agents: list[AgentSpec] = Field(min_length=1, description="Initial agents; spawned agents come on top.")
    collab: CollabConfig = Field(default_factory=CollabConfig)
    spawn: SpawnConfig = Field(default_factory=SpawnConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    deadline_s: float | None = Field(default=None, gt=0)

    @property
    def request_id(self) -> str:
        return f"{self.run_id}/{self.team_id}/a{self.attempt}"

    @model_validator(mode="after")
    def _check(self) -> TeamTask:
        names = [a.name for a in self.agents]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate agent names {names}")
        if len(self.agents) > self.spawn.max_agents:
            raise ValueError(f"{len(self.agents)} initial agents exceed spawn.max_agents={self.spawn.max_agents}")
        return self


AgentState = Literal["pending", "running", "waiting", "done"]


class TeamAgent(_Model):
    agent_id: str
    label: str = ""
    parent: str | None = None
    depth: int = 0
    attempt: int = 1
    query: str
    focus: str | None = None
    spawned: bool = False
    state: AgentState = "pending"
    abstained: bool = False
    stop_reason: str | None = None
    turns: int = 0
    report: str = Field(default="", description="Final answer or report text of a text-mode agent.")
    result: WorkerResult | None = None


class TeamMessage(_Model):
    msg_id: str
    seq: int = Field(description="Team-wide commit order.")
    sender: str
    sender_attempt: int
    sender_turn: int
    recipients: list[str]
    kind: MessageKind
    body: str
    doc_ids: list[str] = Field(default_factory=list, description="Corpus document ids the message mentions.")
    created_at: float
    sim_t: float | None = None


class TeamDelivery(_Model):
    msg_id: str
    recipient: str
    recipient_attempt: int
    turn: int = Field(description="The recipient model call whose prompt first carried the message.")
    mode: str
    delivered_at: float
    sim_t: float | None = None


class TeamEvent(_Model):
    seq: int
    t: float
    kind: str
    agent: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class TeamResult(_Model):
    schema_version: int = SCHEMA_VERSION
    run_id: str
    team_id: str
    attempt: int
    status: GatewayStatus
    stop_reason: str = ""
    agent_profile: str
    agent_profile_hash: str = ""
    agents: list[TeamAgent] = Field(default_factory=list)
    messages: list[TeamMessage] = Field(default_factory=list)
    deliveries: list[TeamDelivery] = Field(default_factory=list)
    events: list[TeamEvent] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    restarts: int = 0
    elapsed_ms: float = 0.0
    admission_violations: list[str] = Field(default_factory=list, description="Cap/depth/children audit; always empty.")
    error: str | None = None


class TeamJob(_Model):
    request_id: str
    status: JobStatus
    task: TeamTask
    submitted_at: float
    started_at: float | None = None
    finished_at: float | None = None
    restarts: int = 0
    result: TeamResult | None = None


# --------------------------------------------------------------------------- runs


RunStatus = Literal["ok", "partial", "failed"]


class FusedItem(_Model):
    rank: int = Field(ge=1)
    canonical_id: str
    chunk_id: str
    doc_id: str
    score: float
    sources: list[str]
    text: str = ""


class RunOutput(_Model):
    schema_version: int = SCHEMA_VERSION
    run_id: str
    query_id: str | None = None
    question: str
    corpus_id: str
    variant: str
    max_agents: int
    status: RunStatus
    plan: Plan | None = None
    plan_source: str = ""
    assessment: AssessDecision | None = None
    tasks: list[WorkerTask]
    results: list[WorkerResult]
    fused: list[FusedItem]
    usage: Usage
    coordinator_usage: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    team: TeamResult | None = Field(
        default=None, description="Team runs: lineage, messages and events; per-agent results are in ``results``."
    )


class RunManifest(_Model):
    schema_version: int = SCHEMA_VERSION
    experiment_id: str
    created_at: str
    variant: str
    variant_config: dict[str, Any]
    dataset: dict[str, Any]
    gateway: dict[str, Any] = Field(default_factory=dict)
    search: dict[str, Any] = Field(default_factory=dict)
    coordinator: dict[str, Any] = Field(default_factory=dict)
    orchestrator: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    code: dict[str, Any] = Field(default_factory=dict)
