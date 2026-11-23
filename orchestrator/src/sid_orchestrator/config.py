from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .variants import DeepAssess, TeamSettings, VariantDef, resolve

PLANNER_OF_KIND: dict[str, str] = {
    "single": "single",
    "replicate": "replicate",
    "matched": "replicate",
    "planned": "qwen_plan",
    "team": "team",
}


class RunConfig(BaseModel):
    """Everything that shapes one run. Serialized into state and the run manifest.

    ``variant`` is a name from the variant registry (``configs/variants.yaml``). ``team`` is set for
    team variants only and is left out of the serialized form otherwise, so non-team configs dump
    exactly as they did before teams existed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str
    corpus_id: str
    profile: str = "reference"
    max_agents: int = Field(default=3, ge=1, le=128, description="Cap on agents for this run, root included.")
    matched_agents: int | None = Field(default=None, ge=1, description="C-matched: agent count of the matched variant.")
    deadline_s: float | None = Field(default=None, gt=0)
    rrf_k: int = 60
    fused_k: int = Field(default=10, ge=1)
    max_attempts: int = Field(default=3, ge=1, description="Gateway-unavailability retries per task.")
    dedup_jaccard: float = Field(default=0.8, gt=0, le=1)
    assess_evidence_docs: int = Field(default=5, ge=1, description="Top fused documents shown to the assessor.")
    assess_evidence_chars: int = Field(default=1200, ge=1, description="Leading characters shown per document.")
    team: TeamSettings | None = Field(default=None, exclude_if=lambda v: v is None)
    deep_assess: DeepAssess | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="before")
    @classmethod
    def _variant_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("variant"), str):
            vdef = resolve(data["variant"])
            if data.get("team") is None and vdef.team is not None:
                data = {**data, "team": vdef.team}
            if data.get("deep_assess") is None and vdef.deep_assess is not None:
                data = {**data, "deep_assess": vdef.deep_assess}
        return data

    @model_validator(mode="after")
    def _check(self) -> RunConfig:
        vdef = self.definition
        if vdef.kind == "bm25":
            raise ValueError(f"variant {self.variant} has no run graph")
        if vdef.kind == "matched" and self.matched_agents is None:
            raise ValueError(f"{self.variant} needs matched_agents (from the paired {vdef.match} run)")
        if self.matched_agents is not None and self.matched_agents > self.max_agents:
            raise ValueError("matched_agents exceeds max_agents")
        if (vdef.kind == "team") != (self.team is not None):
            raise ValueError(f"variant {self.variant}: team settings belong to team variants only")
        if self.deep_assess is not None and not vdef.followup:
            raise ValueError(f"variant {self.variant}: deep_assess belongs to follow-up variants only")
        return self

    @property
    def definition(self) -> VariantDef:
        return resolve(self.variant)

    @property
    def kind(self) -> str:
        return self.definition.kind

    @property
    def planner(self) -> str:
        return PLANNER_OF_KIND[self.kind]

    @property
    def team_cap(self) -> int:
        """Team variants: agents per query, root and spawned agents included."""
        assert self.team is not None
        return min(self.team.spawn.max_agents, self.max_agents)

    @property
    def team_slots(self) -> int:
        """Slots one team can occupy at once: the agents alive together, less the root of a tree team,
        which gives its slot back while its children run."""
        assert self.team is not None
        spawn = self.team.spawn
        live = min(spawn.max_live or self.team_cap, self.team_cap)
        if spawn.enabled and spawn.style == "tree" and self.team.start == "root" and live > 1:
            return live - 1
        return live

    @property
    def initial_cap(self) -> int:
        """Agents the planner may start. A follow-up variant (D2) reserves one for the assessed wave."""
        if self.team is not None:
            return self.team_cap
        vdef = self.definition
        if vdef.followup and not vdef.followup_extra and self.max_agents >= 2:
            return self.max_agents - 1
        return self.max_agents

    @property
    def total_cap(self) -> int:
        """Agents per run, follow-ups included."""
        return self.max_agents + self.definition.followup_extra
