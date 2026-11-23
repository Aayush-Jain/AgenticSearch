from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from importlib import metadata, resources
from pathlib import Path
from typing import Any

from retriever_agent import AgentConfig
from sid_contracts import stable_hash

HARNESS_DIST = "t-search-harness"


@dataclass(frozen=True)
class Profile:
    name: str
    config: AgentConfig
    hash: str

    def describe(self) -> dict[str, Any]:
        return {"hash": self.hash, "config": self.config.model_dump()}


def load_profiles(profiles_dir: Path) -> dict[str, Profile]:
    leaked = sorted(k for k in os.environ if k.startswith("RETRIEVER_AGENT_"))
    if leaked:
        raise RuntimeError(f"RETRIEVER_AGENT_* env vars would silently alter profiles: {leaked}")
    profiles: dict[str, Profile] = {}
    for path in sorted(profiles_dir.glob("*.yaml")):
        cfg = AgentConfig.from_yaml(path)
        profiles[path.stem] = Profile(path.stem, cfg, stable_hash(cfg.model_dump()))
    if "reference" not in profiles:
        raise RuntimeError(f"no reference profile in {profiles_dir}")
    return profiles


def harness_identity() -> dict[str, Any]:
    """Installed harness revision plus hashes of the prompt and tool-schema files it ships."""
    dist = metadata.distribution(HARNESS_DIST)
    commit = None
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
    pkg = resources.files("retriever_agent")
    hashes = {}
    for rel in ("prompts.py", "tools/schemas.yaml", "context_builder.py", "agent.py"):
        hashes[rel] = hashlib.sha256(pkg.joinpath(rel).read_bytes()).hexdigest()
    return {"distribution": HARNESS_DIST, "version": dist.version, "commit": commit, "file_sha256": hashes}
