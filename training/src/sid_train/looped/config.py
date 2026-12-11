"""Configuration and virtual KV-slot indexing for Looped Qwen3.

Pure Python (no torch/vLLM imports) so Track B unit tests stay runnable without GPU dependencies.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LOOP_CONFIG_FILENAME = "loop_config.json"
LOOP_GATE_FILENAME = "loop_gate.safetensors"


@dataclass(frozen=True)
class LoopConfig:
    """Configuration for looping a contiguous core slice of Qwen3 decoder layers.

    Layers ``0 .. core_start - 1`` form the prelude (run once).
    Layers ``core_start .. core_end`` (inclusive) form the shared core (run ``num_passes`` times).
    Layers ``core_end + 1 .. num_hidden_layers - 1`` form the coda (run once).
    """

    core_start: int = 8
    core_end: int = 27
    num_passes: int = 3
    gate_rank: int = 128
    in_gate_init_bias: float = 0.0
    out_gate_init_bias: float = -3.0
    gate_init_std: float = 1e-3
    init_seed: int = 20261130
    rms_norm_eps: float = 1e-6
    loop_gate_path: str | None = None

    def validate(self, num_hidden_layers: int) -> None:
        if num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}")
        if not (0 <= self.core_start <= self.core_end < num_hidden_layers):
            raise ValueError(
                f"Invalid core slice [{self.core_start}, {self.core_end}] for "
                f"num_hidden_layers={num_hidden_layers}"
            )
        if self.num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {self.num_passes}")
        if self.gate_rank < 1:
            raise ValueError(f"gate_rank must be >= 1, got {self.gate_rank}")
        if self.gate_init_std < 0.0:
            raise ValueError(f"gate_init_std must be >= 0, got {self.gate_init_std}")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps}")

    @property
    def num_core_layers(self) -> int:
        return self.core_end - self.core_start + 1

    def is_core_layer(self, layer_idx: int) -> bool:
        return self.core_start <= layer_idx <= self.core_end

    def virtual_layer_index(
        self,
        layer_idx: int,
        pass_idx: int,
        num_hidden_layers: int,
    ) -> int:
        """Map ``(physical_layer_idx, pass_idx)`` to a collision-free virtual KV cache index.

        - Pass 0 for every layer keeps its original physical index ``0 .. num_hidden_layers - 1``.
        - Pass ``p >= 1`` for core layers gets ``num_hidden_layers + (p - 1) * num_core_layers + (layer_idx - core_start)``.

        Both PyTorch ``DynamicCache`` and vLLM's ``Attention`` prefixes use this exact mapping.
        """
        self.validate(num_hidden_layers)
        if not (0 <= layer_idx < num_hidden_layers):
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {num_hidden_layers})")
        if pass_idx == 0:
            return layer_idx
        if not self.is_core_layer(layer_idx):
            raise ValueError(
                f"Non-core layer {layer_idx} cannot be executed on pass_idx={pass_idx}"
            )
        if not (0 <= pass_idx < self.num_passes):
            raise ValueError(f"pass_idx={pass_idx} out of range [0, {self.num_passes})")
        return num_hidden_layers + (pass_idx - 1) * self.num_core_layers + (layer_idx - self.core_start)

    def total_kv_layers(self, num_hidden_layers: int, num_passes: int | None = None) -> int:
        self.validate(num_hidden_layers)
        passes = self.num_passes if num_passes is None else num_passes
        if passes < 1 or passes > self.num_passes:
            raise ValueError(f"num_passes={passes} out of range [1, {self.num_passes}]")
        return num_hidden_layers + (passes - 1) * self.num_core_layers

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoopConfig:
        valid_fields = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_json(self, path: Path) -> Path:
        target = path / LOOP_CONFIG_FILENAME if path.is_dir() else path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: Path) -> LoopConfig:
        target = path / LOOP_CONFIG_FILENAME if path.is_dir() else path
        return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))

    def to_hf_overrides(self, *, num_passes: int | None = None, loop_gate_path: str | None = None) -> dict[str, Any]:
        """Build vLLM ``hf_overrides`` dict to serve a base Qwen3 checkpoint as ``LoopedQwen3ForCausalLM``."""
        d = self.to_dict()
        if num_passes is not None:
            d["num_passes"] = int(num_passes)
        if loop_gate_path is not None:
            d["loop_gate_path"] = str(loop_gate_path)
        return {
            "architectures": ["LoopedQwen3ForCausalLM"],
            "loop_config": d,
        }
