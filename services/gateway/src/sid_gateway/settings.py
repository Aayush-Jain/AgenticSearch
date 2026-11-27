from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


class GatewaySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SID_GATEWAY_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8200
    llm_base_url: str = "http://127.0.0.1:8000/v1"
    search_base_url: str = "http://127.0.0.1:8100"
    slots: int = Field(default=3, ge=1, description="Must equal llama-server --parallel (tsearch_slots).")
    max_queue: int = Field(default=64, ge=1)
    max_teams: int = Field(default=16, ge=1, description="Teams in flight; their agents queue for slots.")
    team_relay: bool = Field(
        default=False,
        description="Allow teams on a single slot: agents run one at a time (wait is disabled). Off by default.",
    )
    llm_timeout_s: float = Field(
        default=1800.0, description="HTTP timeout per model call; above the longest possible generation."
    )
    search_timeout_s: float = 60.0
    verify_slots: bool = True
    llm_backend: Literal["llamacpp", "openai"] = Field(
        default="llamacpp",
        description=(
            "openai: a plain OpenAI-compatible server (vLLM on the Track B GPU box). No /props, slot pinning, "
            "cache_prompt or llama-server telemetry; `slots` is then only the gateway's concurrency limit."
        ),
    )
    llm_wait_s: float = Field(default=600.0, description="How long startup waits for the LLM server's /health.")
    profiles_dir: Path = REPO_ROOT / "configs" / "profiles"
    agents_dir: Path = REPO_ROOT / "configs" / "agents"
    prompts_dir: Path = REPO_ROOT / "configs" / "prompts"
    state_dir: Path = REPO_ROOT / "runs" / "gateway"
    models_lock: Path = REPO_ROOT / "serving" / "models.lock"
    telemetry_dir: Path | None = Field(default=None, description="Local JSONL telemetry; default <state_dir>/../telemetry.")
    telemetry_sample_s: float = Field(
        default=5.0, ge=0, description="Period of llama-server, memory and slot-pool samples; 0 turns sampling off."
    )
