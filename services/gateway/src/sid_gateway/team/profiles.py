"""Agent profiles (configs/agents/*.yaml): which loop drives a team agent, its endpoint, prompts,
sampling, tool names and schemas, turn rules and report format. Swapping the model of a team
variant is a profile change; no code knows a particular model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sid_contracts import stable_hash

_COMMENT = re.compile(r"^\s*<!--.*?-->\s*$")
_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")

ToolRole = Literal["search", "read", "spawn", "message", "wait", "list", "report"]
TEAM_ROLES: tuple[ToolRole, ...] = ("spawn", "message", "wait", "list")
PadKind = Literal["read", "seen", "child_cited", "child_read", "child_seen"]


def strip_comments(text: str) -> str:
    lines = text.splitlines()
    while lines and (_COMMENT.match(lines[0]) or not lines[0].strip()):
        lines.pop(0)
    return "\n".join(lines).strip()


def render(template: str, **values: Any) -> str:
    """Fills ``{{name}}`` placeholders; unknown placeholders are left as written."""
    return _VAR.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolDef(_Strict):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    args: dict[str, str] = Field(
        default_factory=dict,
        description="Loop argument -> model-facing argument name. List items that are objects name their fields "
        "with the item keys: query_item/limit_item (search), id_item/goal_item (read), task/label (spawn).",
    )
    examples: list[str] = Field(default_factory=list)
    max_items: int | None = Field(default=None, ge=1, description="List items one call may use; the rest are dropped.")
    result_template: str | None = None
    failed_template: str | None = Field(default=None, description="spawn: a child that ended without a report.")
    result_joiner: str = "\n\n"

    def arg(self, raw: dict[str, Any], key: str, default: Any = None) -> Any:
        return raw.get(self.args.get(key, key), default)

    def schema(self) -> dict[str, Any]:
        desc = self.description
        if self.examples:
            desc += "\nExample arguments: " + " | ".join(self.examples)
        return {"type": "function", "function": {"name": self.name, "description": desc, "parameters": self.parameters}}


class Endpoint(_Strict):
    base_url: str | None = Field(default=None, description="None: the gateway's slot-pinned llama-server.")
    model: str
    api_key: str = "none"


class Sampling(_Strict):
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    reasoning_effort: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict, description="Passed through as extra request fields.")
    logprobs: bool = Field(
        default=False, description="Request logprobs and keep the raw choice in the trace (Track B training rollouts)."
    )


class Turns(_Strict):
    max_turns: int = Field(default=40, ge=1)
    child_max_turns: int | None = Field(default=None, ge=1)
    first_turn: str | None = Field(default=None, description="Appended to a fresh agent's first user message ({{max}}).")
    turns_remaining: str | None = Field(default=None, description="Note before every later call ({{remaining}}, {{max}}, {{next}}).")
    notes_in_tool_response: bool = Field(
        default=False, description="hermes: notes go inside the trailing </tool_response>, as part of the tool output."
    )
    last_turn: str | None = None
    truncated_turn_ends: bool = True
    nudge: str | None = None
    max_team_turns_per_round: int = Field(default=6, ge=0)


class Report(_Strict):
    mode: Literal["tool", "text", "plain"] = Field(
        default="tool",
        description="tool: a report tool; text: a final <tag> block; plain: the first turn without tool calls is final.",
    )
    tag: str = "answer"
    child_tag: str | None = None
    max_ids: int = Field(default=20, ge=1)
    pad: list[PadKind] = Field(
        default_factory=list,
        description="Text modes: after the ids the final text cites, fill the ranking from these lists in order "
        "(child_*: the tree children's cited, opened and seen documents, taken round-robin across children).",
    )
    force_prompt: str | None = None
    child_force_prompt: str | None = None


class SearchView(_Strict):
    format: Literal["sid", "searchswarm", "wideseek"] = "sid"
    default_limit: int = Field(default=10, ge=1)
    max_limit: int = Field(default=30, ge=1)
    snippet_size: int = Field(default=50, ge=1)
    max_snippet_size: int = Field(default=400, ge=1)
    header: str = "Results for '{{query}}' ({{n}}):"
    joiner: str = "\n\n"
    read_header: str = "{{id}}:\n"
    read_max_chars: int = Field(default=10000, ge=100)
    url_prefix: str = Field(
        default="", description="native: shown before each corpus id (so ids look like URLs) and stripped from ids the model writes."
    )


class AgentProfile(_Strict):
    name: str
    description: str = ""
    loop: Literal["tsearch", "generic"]
    endpoint: Endpoint
    harness_profile: str | None = None
    doc_view: Literal["native", "sid"] = "native"
    tool_format: Literal["openai", "hermes"] = "openai"
    hermes_single_response: bool = Field(
        default=False, description="hermes: one <tool_response> block per turn, results joined by a blank line."
    )
    root_tools: list[ToolRole] | None = Field(default=None, description="Tools the root may use; None = all it qualifies for.")
    current_date: str | None = None
    objective: str = "recall@10"
    prompts: dict[str, Any] = Field(default_factory=dict)
    sampling: Sampling = Field(default_factory=Sampling)
    turns: Turns = Field(default_factory=Turns)
    report: Report = Field(default_factory=Report)
    search: SearchView = Field(default_factory=SearchView)
    context_limit_tokens: int | None = None
    child_context_limit_tokens: int | None = None
    tools: dict[ToolRole, ToolDef] = Field(default_factory=dict)
    texts: dict[str, Any] = Field(default_factory=dict, description="Loaded prompt files (filled by the loader).")
    hash: str = ""
    prompt_hashes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> AgentProfile:
        if self.loop == "tsearch":
            if not self.harness_profile:
                raise ValueError("tsearch profiles need harness_profile")
        else:
            for role in ("search", "read"):
                if role not in self.tools:
                    raise ValueError(f"generic profiles need a {role} tool")
            if self.report.mode == "tool" and "report" not in self.tools:
                raise ValueError("report.mode tool needs a report tool")
            if "system" not in self.prompts:
                raise ValueError("generic profiles need prompts.system")
        return self

    def text(self, key: str, default: str = "") -> str:
        value = self.texts.get(key, default)
        return value if isinstance(value, str) else default

    def describe(self) -> dict[str, Any]:
        return {
            "hash": self.hash,
            "loop": self.loop,
            "model": self.endpoint.model,
            "base_url": self.endpoint.base_url,
            "harness_profile": self.harness_profile,
            "doc_view": self.doc_view,
            "tool_format": self.tool_format,
            "prompt_sha256": self.prompt_hashes,
        }


def _load_prompt(prompts_dir: Path, rel: str) -> tuple[Any, str]:
    path = prompts_dir / rel
    raw = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if path.suffix in (".yaml", ".yml"):
        data = yaml.safe_load(raw) or {}
        return {k: str(v) for k, v in data.items()}, digest
    return strip_comments(raw), digest


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: str) -> str:
    """``${VAR}`` / ``${VAR:-default}``: Track B points one profile at whichever policy a run serves."""

    def sub(m: re.Match[str]) -> str:
        if m.group(1) in os.environ:
            return os.environ[m.group(1)]
        if m.group(2) is None:
            raise ValueError(f"environment variable {m.group(1)} is not set and has no default")
        return m.group(2)

    return _ENV.sub(sub, value)


def load_agent_profile(path: Path, prompts_dir: Path) -> AgentProfile:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for section in ("endpoint", "sampling"):
        values = data.get(section)
        if isinstance(values, dict):
            data[section] = {k: expand_env(v) if isinstance(v, str) else v for k, v in values.items()}
    texts: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for key, value in (data.get("prompts") or {}).items():
        if isinstance(value, dict):
            for part, rel in value.items():
                texts[f"{key}.{part}"], hashes[str(rel)] = _load_prompt(prompts_dir, str(rel))
        else:
            texts[key], hashes[str(value)] = _load_prompt(prompts_dir, str(value))
    profile = AgentProfile(name=path.stem, **data, texts=texts, prompt_hashes=hashes)
    profile.hash = stable_hash({"profile": data, "prompts": hashes})
    return profile


def load_agent_profiles(agents_dir: Path, prompts_dir: Path) -> dict[str, AgentProfile]:
    if not agents_dir.is_dir():
        return {}
    return {p.stem: load_agent_profile(p, prompts_dir) for p in sorted(agents_dir.glob("*.yaml"))}


def team_prompts_sha256(prompts_dir: Path) -> dict[str, str]:
    team_dir = prompts_dir / "team"
    if not team_dir.is_dir():
        return {}
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(team_dir.iterdir()) if p.is_file()
    }


def tool_by_name(profile: AgentProfile) -> dict[str, tuple[ToolRole, ToolDef]]:
    return {tool.name: (role, tool) for role, tool in profile.tools.items()}


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
