"""vLLM plugin registration for ``LoopedQwen3ForCausalLM``.

Works seamlessly in two modes:
1. Against our PR branch of ``vllm`` (where ``vllm.model_executor.models.qwen3_looped`` is native).
2. Against a prebuilt upstream ``vllm`` wheel on Colab by dynamically registering the exact same
   pure-Python ``qwen3_looped`` module into ``vllm.model_executor.models.ModelRegistry``.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any


def _load_qwen3_looped_class(source_path: Path | None = None) -> type[Any]:
    # 1. Prefer native module when installed from our vLLM PR branch.
    try:
        mod = importlib.import_module("vllm.model_executor.models.qwen3_looped")
        return mod.LoopedQwen3ForCausalLM
    except ImportError:
        pass

    # 2. Fallback: load the exact PR file directly as a vLLM submodule on a stock vLLM wheel.
    candidates = [
        source_path,
        Path(__file__).resolve().parents[4]
        / "tools"
        / "vllm"
        / "vllm"
        / "model_executor"
        / "models"
        / "qwen3_looped.py",
        Path(__file__).resolve().parent / "_qwen3_looped_vllm.py",
    ]
    resolved = next((p for p in candidates if p is not None and p.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(
            "Could not find qwen3_looped.py. Install from the feat/looped-qwen3 vLLM branch "
            "or provide source_path."
        )

    module_name = "vllm.model_executor.models.qwen3_looped"
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to build module spec from {resolved}")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod.LoopedQwen3ForCausalLM


def register(source_path: Path | None = None) -> type[Any]:
    """Register ``LoopedQwen3ForCausalLM`` with vLLM's ``ModelRegistry`` (idempotent)."""
    from vllm import ModelRegistry

    cls = _load_qwen3_looped_class(source_path=source_path)
    if "LoopedQwen3ForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("LoopedQwen3ForCausalLM", cls)
    return cls
