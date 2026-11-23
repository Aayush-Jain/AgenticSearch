"""Agent teams: the mailbox (M4) and agent-initiated spawning (M5) on top of the slot-leased gateway."""

from .manager import TeamManager
from .profiles import AgentProfile, load_agent_profiles, team_prompts_sha256
from .runtime import TeamDeps, TeamRuntime
from .store import TeamStore

__all__ = [
    "AgentProfile",
    "TeamDeps",
    "TeamManager",
    "TeamRuntime",
    "TeamStore",
    "load_agent_profiles",
    "team_prompts_sha256",
]
