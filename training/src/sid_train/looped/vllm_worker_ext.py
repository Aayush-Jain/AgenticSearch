"""vLLM Worker extension (``--worker-extension-cls``) for Looped Qwen3 RL rollouts.

Exposes two lightweight ``/collective_rpc`` methods on the vLLM worker without modifying
vLLM's core engine or ``tools/vllm``:
  - ``reload_loop_gate(path)``: hot-reload sidecar ``loop_gate.safetensors`` in-place.
  - ``set_active_passes(num_passes)``: switch active pass count (1 .. max_passes) in-place.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any


class LoopedWorkerExtension:
    """Mixin loaded by vLLM via ``--worker-extension-cls sid_train.looped.vllm_worker_ext.LoopedWorkerExtension``."""

    def _get_looped_model(self) -> Any:
        runner = getattr(self, "model_runner", None)
        if runner is None:
            raise RuntimeError("Worker has no model_runner")
        model = runner.get_model() if hasattr(runner, "get_model") else runner.model
        if not hasattr(model, "model") or not hasattr(model.model, "loop_settings"):
            raise RuntimeError(f"Loaded model {type(model).__name__} is not LoopedQwen3ForCausalLM")
        return model

    def reload_loop_gate(self, path: str) -> dict[str, Any]:
        model = self._get_looped_model()
        loaded = model.reload_loop_gate(path)
        return {"loaded": len(loaded), "path": path}

    def set_active_passes(self, num_passes: str) -> dict[str, Any]:
        model = self._get_looped_model()
        inner = model.model
        if not hasattr(inner, "_max_passes"):
            inner._max_passes = int(inner.loop_settings.num_passes)
        p = int(num_passes)
        if not (1 <= p <= inner._max_passes):
            raise ValueError(f"num_passes={p} out of allocated range [1, {inner._max_passes}]")
        inner.loop_settings = replace(inner.loop_settings, num_passes=p)
        return {"active_passes": p, "max_passes": inner._max_passes}

    def get_loop_state(self) -> dict[str, Any]:
        model = self._get_looped_model()
        inner = model.model
        max_p = getattr(inner, "_max_passes", int(inner.loop_settings.num_passes))
        return {"active_passes": int(inner.loop_settings.num_passes), "max_passes": int(max_p)}
