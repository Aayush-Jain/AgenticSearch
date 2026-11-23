"""Named-variant registry (``configs/variants.yaml``): experiments are chosen by config, not code."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sid_contracts import CollabConfig, ScheduleConfig, SpawnConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "variants.yaml"
MATCHED_PREFIX = "C-matched:"

Kind = Literal["bm25", "single", "replicate", "matched", "planned", "team"]


class TeamSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: Literal["replicate", "plan", "root"] = Field(
        description="replicate: n raw-question agents; plan: the D1 planner's foci; root: one agent."
    )
    agent_profile: str
    n_agents: int | None = Field(default=None, ge=1, description="replicate start; defaults to the team cap.")
    collab: CollabConfig = Field(default_factory=CollabConfig)
    spawn: SpawnConfig = Field(default_factory=SpawnConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    fusion: Literal["all", "root"] = Field(
        default="all", description="all: RRF over every non-empty report; root: the root's ranking only."
    )


class DeepAssess(BaseModel):
    """The follow-up assessor reads the top fused documents in full instead of their first characters:
    it splits the question into clues, checks each document chunk against them, and decides on the
    follow-up from the clue coverage and the agents' own notes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    docs: int = Field(default=5, ge=1, description="Top fused documents read.")
    doc_tokens: int = Field(default=16384, ge=512, description="Text fetched per document (search-svc tokens).")
    chunk_words: int = Field(default=1000, ge=100)
    max_chunks: int = Field(
        default=8, ge=1, description="Chunks read per document; a longer one keeps those sharing most words with the question."
    )
    parallel: int = Field(default=2, ge=1, description="Concurrent coordinator calls (its llama-server slots).")


class VariantDef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: Kind
    description: str = ""
    reuse_b: bool = False
    followup: bool = False
    followup_extra: int = Field(
        default=0, ge=0, description="Follow-up agents beyond max_agents; 0 holds one of max_agents back (D2)."
    )
    deep_assess: DeepAssess | None = None
    reuse_wave: str | None = Field(
        default=None, description="Take the plan and first-wave workers from this variant's row for the same query."
    )
    match: str | None = None
    team: TeamSettings | None = None
    worker_profile: str | None = Field(
        default=None,
        description="Run each worker as a one-agent gateway team with this agent profile instead of a T-Search "
        "session (Track B's all-4B coordinator pipeline, TB-coord).",
    )

    @model_validator(mode="after")
    def _check(self) -> VariantDef:
        if (self.kind == "team") != (self.team is not None):
            raise ValueError(f"variant {self.name}: `team:` settings are required for kind team, and only there")
        if self.worker_profile is not None and self.kind in ("bm25", "team", "matched"):
            raise ValueError(f"variant {self.name}: worker_profile is for worker variants (single, replicate, planned)")
        if (self.kind == "matched") != (self.match is not None):
            raise ValueError(f"variant {self.name}: `match:` is required for kind matched, and only there")
        if (self.followup_extra or self.deep_assess) and not self.followup:
            raise ValueError(f"variant {self.name}: followup_extra and deep_assess need followup: true")
        return self


def registry_path() -> Path:
    return Path(os.environ.get("SID_VARIANTS", DEFAULT_REGISTRY))


@lru_cache(maxsize=4)
def _load(path: str, mtime_ns: int) -> dict[str, VariantDef]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    out = {name: VariantDef.model_validate({"name": name, **(body or {})}) for name, body in raw["variants"].items()}
    for v in out.values():
        if v.match is not None and v.match not in out:
            raise ValueError(f"variant {v.name} matches unknown variant {v.match}")
        if v.reuse_wave is not None and (v.reuse_wave not in out or out[v.reuse_wave].kind != v.kind):
            raise ValueError(f"variant {v.name} reuses the wave of {v.reuse_wave!r}, which is not a {v.kind} variant")
    return out


def load_registry() -> dict[str, VariantDef]:
    path = registry_path()
    return _load(str(path), path.stat().st_mtime_ns)


def resolve(name: str) -> VariantDef:
    registry = load_registry()
    if name in registry:
        return registry[name]
    if name.startswith(MATCHED_PREFIX):
        target = name.removeprefix(MATCHED_PREFIX)
        base = registry.get(target)
        if base is None or base.kind in ("bm25", "matched"):
            raise ValueError(f"{name}: {target!r} is not a variant with per-query agents")
        return VariantDef(name=name, kind="matched", match=target, description=f"C restricted to {target}'s agent count")
    raise ValueError(f"unknown variant {name!r}; known: {sorted(registry)} and C-matched:<variant>")


def graph_variants() -> tuple[str, ...]:
    return tuple(name for name, v in load_registry().items() if v.kind != "bm25")


def all_variants() -> tuple[str, ...]:
    return tuple(load_registry())


# --------------------------------------------------------------------------- --set overrides

RUN_LEVEL_KEYS = frozenset({"rrf_k", "fused_k", "dedup_jaccard", "max_attempts", "assess_evidence_docs", "assess_evidence_chars"})


def parse_set(items: Iterable[str]) -> dict[str, Any]:
    """``key=value`` pairs; values are YAML (``3``, ``true``, ``[save, finalize]``)."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set expects key=value, got {item!r}")
        out[key.strip()] = yaml.safe_load(value)
    return out


def split_overrides(overrides: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    run = {k: v for k, v in overrides.items() if k in RUN_LEVEL_KEYS}
    team = {k: v for k, v in overrides.items() if k not in RUN_LEVEL_KEYS}
    return run, team


def apply_team_overrides(team: TeamSettings, overrides: Mapping[str, Any]) -> TeamSettings:
    data = team.model_dump(mode="json")
    for key, value in overrides.items():
        node = data
        *parents, leaf = key.split(".")
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise ValueError(f"--set {key}: {part!r} is not a settings group")
            node = node[part]
        if leaf not in node:
            raise ValueError(f"--set {key}: unknown key {leaf!r}; known here: {sorted(node)}")
        node[leaf] = value
    return TeamSettings.model_validate(data)
