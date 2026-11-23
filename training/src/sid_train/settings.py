"""configs/trackb.yaml and the on-disk layout of a Track B run (everything under runs/track-b/)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from sid_contracts import stable_hash

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / "configs" / "trackb.yaml"
TRACK_B = REPO_ROOT / "runs" / "track-b"
ART_DIR = TRACK_B / "art"


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # baseline | warmstart | rl
    body: dict[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        return self.body.get(key, default)

    @property
    def model(self) -> str | None:
        return self.body.get("model")

    @property
    def variant(self) -> str:
        return self.body.get("variant") or self.body["train_variant"]

    @property
    def max_agents(self) -> int:
        return int(self.body.get("max_agents", 4))


@dataclass(frozen=True)
class TrackB:
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: Path = CONFIG) -> TrackB:
        return cls(yaml.safe_load(path.read_text()))

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def arm(self, name: str) -> Arm:
        body = self.raw["arms"].get(name)
        if body is None:
            raise SystemExit(f"unknown arm {name!r}; configs/trackb.yaml has {sorted(self.raw['arms'])}")
        return Arm(name, body["kind"], body)

    @cached_property
    def hash(self) -> str:
        return stable_hash(self.raw)

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.raw['serving']['proxy_port']}/v1"


def arm_dir(arm: str) -> Path:
    return TRACK_B / arm


def freeze_config(cfg: TrackB, arm: str) -> None:
    """A run directory keeps the config it started with; resuming under a changed config is refused."""
    path = arm_dir(arm) / "config.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["hash"] != cfg.hash:
            raise SystemExit(f"{path}: configs/trackb.yaml changed since {arm} started; use a new arm name")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"hash": cfg.hash, "config": cfg.raw}, indent=2) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn final line after a crash
    return out
