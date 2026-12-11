"""Unit tests for Looped Qwen3 configuration and virtual KV-cache indexing (no GPU / torch required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sid_train.looped.config import LoopConfig


def test_virtual_layer_indexing_qwen3_4b_default() -> None:
    cfg = LoopConfig(core_start=8, core_end=27, num_passes=3, gate_rank=128)
    cfg.validate(36)
    assert cfg.num_core_layers == 20
    assert cfg.total_kv_layers(36, num_passes=1) == 36
    assert cfg.total_kv_layers(36, num_passes=2) == 56
    assert cfg.total_kv_layers(36, num_passes=3) == 76

    seen: set[int] = set()
    for layer_idx in range(36):
        n_slots = 3 if cfg.is_core_layer(layer_idx) else 1
        for pass_idx in range(n_slots):
            vidx = cfg.virtual_layer_index(layer_idx, pass_idx, 36)
            assert vidx not in seen
            seen.add(vidx)
    assert seen == set(range(76))
    # Pass 0 keeps exact original indices for all 36 layers
    for i in range(36):
        assert cfg.virtual_layer_index(i, 0, 36) == i
    # Pass 1 -> 36..55, Pass 2 -> 56..75
    assert cfg.virtual_layer_index(8, 1, 36) == 36
    assert cfg.virtual_layer_index(27, 1, 36) == 55
    assert cfg.virtual_layer_index(8, 2, 36) == 56
    assert cfg.virtual_layer_index(27, 2, 36) == 75


def test_virtual_layer_indexing_edge_bounds_and_validation() -> None:
    cfg_no_prelude = LoopConfig(core_start=0, core_end=5, num_passes=2)
    cfg_no_prelude.validate(8)
    assert cfg_no_prelude.total_kv_layers(8) == 14

    cfg_no_coda = LoopConfig(core_start=2, core_end=7, num_passes=3)
    cfg_no_coda.validate(8)
    assert cfg_no_coda.total_kv_layers(8) == 20

    with pytest.raises(ValueError):
        LoopConfig(core_start=8, core_end=36, num_passes=3).validate(36)
    with pytest.raises(ValueError):
        LoopConfig(core_start=10, core_end=9, num_passes=3).validate(36)
    with pytest.raises(ValueError):
        LoopConfig(core_start=8, core_end=27, num_passes=0).validate(36)
    with pytest.raises(ValueError):
        LoopConfig(core_start=8, core_end=27, num_passes=3).virtual_layer_index(0, 1, 36)


def test_json_roundtrip_and_hf_overrides(tmp_path: Path) -> None:
    cfg = LoopConfig(core_start=8, core_end=27, num_passes=3, gate_rank=128)
    saved = cfg.save_json(tmp_path)
    assert saved.name == "loop_config.json"
    assert LoopConfig.load_json(tmp_path) == cfg

    ov = cfg.to_hf_overrides(num_passes=2, loop_gate_path="/tmp/loop_gate.safetensors")
    assert ov["architectures"] == ["LoopedQwen3ForCausalLM"]
    assert ov["loop_config"]["num_passes"] == 2
    assert ov["loop_config"]["loop_gate_path"] == "/tmp/loop_gate.safetensors"


def test_bundled_vllm_plugin_matches_vllm_pr_branch() -> None:
    root = Path(__file__).resolve().parents[2]
    pr_file = root / "tools" / "vllm" / "vllm" / "model_executor" / "models" / "qwen3_looped.py"
    bundled = root / "training" / "src" / "sid_train" / "looped" / "_qwen3_looped_vllm.py"
    assert bundled.is_file()
    if pr_file.is_file():
        assert bundled.read_text(encoding="utf-8") == pr_file.read_text(encoding="utf-8")

