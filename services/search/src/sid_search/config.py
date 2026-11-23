from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


class SearchSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SID_SEARCH_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8100
    config_path: Path = REPO_ROOT / "configs" / "corpora.yaml"
    cache_size: int = 8192


@dataclass(frozen=True)
class CorpusSpec:
    corpus_id: str
    version: str
    index_path: Path
    registry: Path
    contents_field: str = "contents"
    chunk_separator: str | None = None
    description: str = ""
    searchers: int = 1


@dataclass(frozen=True)
class ServiceConfig:
    tokenizer: Path
    max_snippet_tokens: int
    max_top_k: int
    max_rank_k: int
    corpora: dict[str, CorpusSpec]


def _abs(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: Path) -> ServiceConfig:
    raw: dict[str, Any] = yaml.safe_load(path.read_text())
    corpora = {
        cid: CorpusSpec(
            corpus_id=cid,
            version=spec["version"],
            index_path=_abs(spec["index_path"]),
            registry=_abs(spec["registry"]),
            contents_field=spec.get("contents_field", "contents"),
            chunk_separator=spec.get("chunk_separator"),
            description=spec.get("description", ""),
            searchers=int(spec.get("searchers", 1)),
        )
        for cid, spec in raw["corpora"].items()
    }
    return ServiceConfig(
        tokenizer=_abs(raw["snippet"]["tokenizer"]),
        max_snippet_tokens=int(raw["snippet"]["max_tokens"]),
        max_top_k=int(raw["limits"]["max_top_k"]),
        max_rank_k=int(raw["limits"]["max_rank_k"]),
        corpora=corpora,
    )
