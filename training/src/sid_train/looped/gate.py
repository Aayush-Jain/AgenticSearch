"""Hybrid prelude+previous-pass gate for Looped Qwen3 (shared identically across passes t >= 2).

Submodule names deliberately avoid Qwen3 LoRA target names (q_proj, k_proj, v_proj, o_proj,
gate_proj, up_proj, down_proj) so PEFT / vLLM LoRA never injects adapters into the gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LOOP_GATE_FILENAME, LoopConfig


class LoopRMSNorm(nn.Module):
    """Exact fp32-variance RMSNorm matching both HuggingFace Qwen3RMSNorm and vLLM RMSNorm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.to(torch.float32)
        variance = x_f.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.to(torch.float32)).to(self.weight.dtype)


class LoopGate(nn.Module):
    """Bottlenecked hybrid input + output gate reused identically on every loop pass >= 2.

    - ``mix_input(h_pre, h_prev)``: convexly blends the saved prelude state ``h_pre`` with the
      previous loop state ``h_prev`` before re-entering ``core_start``.
    - ``mix_output(h_prev, h_cand)``: convexly blends ``h_prev`` with the new core pass output
      ``h_cand`` after ``core_end``, initialized weakly (``out_gate_init_bias = -3.0``).
    """

    def __init__(
        self,
        hidden_size: int,
        gate_rank: int = 128,
        rms_norm_eps: float = 1e-6,
        in_gate_init_bias: float = 0.0,
        out_gate_init_bias: float = -3.0,
        gate_init_std: float = 1e-3,
        init_seed: int = 20261130,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.gate_rank = int(gate_rank)
        self.in_gate_init_bias = float(in_gate_init_bias)
        self.out_gate_init_bias = float(out_gate_init_bias)
        self.gate_init_std = float(gate_init_std)
        self.init_seed = int(init_seed)

        self.in_norm_pre = LoopRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.in_norm_prev = LoopRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.in_fc1 = nn.Linear(2 * self.hidden_size, self.gate_rank, bias=True, dtype=torch.float32)
        self.in_fc2 = nn.Linear(self.gate_rank, self.hidden_size, bias=True, dtype=torch.float32)

        self.out_norm_prev = LoopRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.out_norm_cand = LoopRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.out_fc1 = nn.Linear(2 * self.hidden_size, self.gate_rank, bias=True, dtype=torch.float32)
        self.out_fc2 = nn.Linear(self.gate_rank, self.hidden_size, bias=True, dtype=torch.float32)

        self.reset_parameters()

    @classmethod
    def from_config(cls, hidden_size: int, cfg: LoopConfig) -> LoopGate:
        return cls(
            hidden_size=hidden_size,
            gate_rank=cfg.gate_rank,
            rms_norm_eps=cfg.rms_norm_eps,
            in_gate_init_bias=cfg.in_gate_init_bias,
            out_gate_init_bias=cfg.out_gate_init_bias,
            gate_init_std=cfg.gate_init_std,
            init_seed=cfg.init_seed,
        )

    def reset_parameters(self, seed: int | None = None) -> None:
        """Deterministic initialization using an isolated CPU generator."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.init_seed if seed is None else int(seed))
        with torch.no_grad():
            for norm in (
                self.in_norm_pre,
                self.in_norm_prev,
                self.out_norm_prev,
                self.out_norm_cand,
            ):
                norm.weight.fill_(1.0)

            fc1_std = (2.0 / (2 * self.hidden_size + self.gate_rank)) ** 0.5
            for fc1 in (self.in_fc1, self.out_fc1):
                w = torch.empty(fc1.weight.shape, dtype=torch.float32, device="cpu")
                w.normal_(mean=0.0, std=fc1_std, generator=gen)
                fc1.weight.copy_(w.to(dtype=fc1.weight.dtype, device=fc1.weight.device))
                fc1.bias.zero_()

            for fc2, bias_val in (
                (self.in_fc2, self.in_gate_init_bias),
                (self.out_fc2, self.out_gate_init_bias),
            ):
                if self.gate_init_std > 0.0:
                    w = torch.empty(fc2.weight.shape, dtype=torch.float32, device="cpu")
                    w.normal_(mean=0.0, std=self.gate_init_std, generator=gen)
                    fc2.weight.copy_(w.to(dtype=fc2.weight.dtype, device=fc2.weight.device))
                else:
                    fc2.weight.zero_()
                fc2.bias.fill_(bias_val)

    def compute_input_gate(self, h_pre: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        gate_dtype = self.in_fc1.weight.dtype
        x = torch.cat([self.in_norm_pre(h_pre), self.in_norm_prev(h_prev)], dim=-1).to(gate_dtype)
        return torch.sigmoid(self.in_fc2(F.silu(self.in_fc1(x))))

    def compute_output_gate(self, h_prev: torch.Tensor, h_cand: torch.Tensor) -> torch.Tensor:
        gate_dtype = self.out_fc1.weight.dtype
        x = torch.cat([self.out_norm_prev(h_prev), self.out_norm_cand(h_cand)], dim=-1).to(gate_dtype)
        return torch.sigmoid(self.out_fc2(F.silu(self.out_fc1(x))))

    def mix_input(self, h_pre: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = h_prev.dtype
        g_in = self.compute_input_gate(h_pre, h_prev)
        return ((1.0 - g_in) * h_pre.to(g_in.dtype) + g_in * h_prev.to(g_in.dtype)).to(orig_dtype)

    def mix_output(self, h_prev: torch.Tensor, h_cand: torch.Tensor) -> torch.Tensor:
        orig_dtype = h_prev.dtype
        g_out = self.compute_output_gate(h_prev, h_cand)
        return ((1.0 - g_out) * h_prev.to(g_out.dtype) + g_out * h_cand.to(g_out.dtype)).to(orig_dtype)


def save_loop_gate(gate: LoopGate, cfg: LoopConfig, directory: Path) -> tuple[Path, Path]:
    """Save sidecar ``loop_gate.safetensors`` and ``loop_config.json`` inside ``directory``."""
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    gate_path = directory / LOOP_GATE_FILENAME
    tensors = {k: v.detach().contiguous().cpu() for k, v in gate.state_dict().items()}
    save_file(tensors, str(gate_path))
    cfg_path = cfg.save_json(directory)
    return gate_path, cfg_path


def load_loop_gate_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load gate tensors from a ``loop_gate.safetensors`` file or checkpoint directory."""
    from safetensors.torch import load_file

    target = path / LOOP_GATE_FILENAME if path.is_dir() else path
    raw = load_file(str(target))
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        clean = k
        for prefix in ("model.loop_gate.", "base_model.model.model.loop_gate.", "loop_gate."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
                break
        out[clean] = v
    return out


def load_loop_gate(gate: LoopGate, path: Path) -> dict[str, Any]:
    """Load saved gate weights strictly into ``gate`` (preserving device and dtype)."""
    state = load_loop_gate_state_dict(path)
    device = next(gate.parameters()).device
    dtype = next(gate.parameters()).dtype
    casted = {k: v.to(device=device, dtype=dtype) for k, v in state.items()}
    missing, unexpected = gate.load_state_dict(casted, strict=True)
    return {"loaded": len(casted), "missing": missing, "unexpected": unexpected}
