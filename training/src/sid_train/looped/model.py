"""PyTorch reference wrapper for Looped Qwen3 (training + exact numerical oracle for vLLM).

Wraps an existing HuggingFace ``Qwen3ForCausalLM`` (or a PEFT ``PeftModel`` wrapping one)
without duplicating weights, reusing ``core_start..core_end`` across ``num_passes`` with
collision-free virtual KV cache slots and a shared ``LoopGate`` on passes >= 2.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .config import LoopConfig
from .gate import LoopGate


class _VirtualSlotCache:
    """Thin proxy around a HuggingFace ``DynamicCache`` that remaps ``layer_idx`` for a pass."""

    def __init__(self, base_cache: Any, slot_map: dict[int, int]) -> None:
        self._base = base_cache
        self._slot_map = slot_map

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        virtual_idx = self._slot_map[layer_idx]
        return self._base.update(key_states, value_states, virtual_idx, *args, **kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._base.get_seq_length(self._slot_map.get(layer_idx, layer_idx))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


@dataclass
class PassDiagnostics:
    pass_idx: int
    hidden_rms_mean: float
    hidden_rms_max: float
    finite: bool
    g_in_mean: float | None = None
    g_out_mean: float | None = None


@dataclass
class LoopedOutput:
    logits: torch.Tensor
    past_key_values: Any | None = None
    last_hidden_state: torch.Tensor | None = None
    diagnostics: list[PassDiagnostics] | None = None


def _unwrap_qwen3_causal_lm(model: nn.Module) -> nn.Module:
    """Return the underlying ``Qwen3ForCausalLM`` whether ``model`` is bare or PEFT-wrapped."""
    cur = model
    # PeftModel -> base_model (LoraModel) -> model (Qwen3ForCausalLM)
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        return cur.base_model.model
    return cur


class LoopedQwen3ForCausalLM(nn.Module):
    """Reference PyTorch Looped Qwen3 model with shared weights, hybrid gate, and virtual KV slots."""

    def __init__(
        self,
        base_model: nn.Module,
        loop_config: LoopConfig,
        loop_gate: LoopGate | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.inner = _unwrap_qwen3_causal_lm(base_model)
        self.config = self.inner.config
        self.loop_config = loop_config
        self.loop_config.validate(self.config.num_hidden_layers)

        ref_param = next(self.inner.parameters())
        if loop_gate is None:
            loop_gate = LoopGate.from_config(self.config.hidden_size, loop_config)
        # Keep LoopGate in float32 (matching PEFT LoRA adapters) so AdamW updates to
        # out_fc2.bias (e.g. -3.0, bf16 half-ULP=0.0078) and RMSNorm weights (1.0)
        # never underflow to zero in bfloat16.
        self.loop_gate = loop_gate.to(device=ref_param.device, dtype=torch.float32)
        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def freeze_base_keep_lora_and_gate(self) -> dict[str, int]:
        """Freeze base Qwen3 weights; enable gradients strictly for LoRA A/B and ``loop_gate``."""
        counts = {"frozen": 0, "lora": 0, "gate": 0}
        for name, param in self.base_model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
                counts["lora"] += 1
            else:
                param.requires_grad_(False)
                counts["frozen"] += 1
        for param in self.loop_gate.parameters():
            param.requires_grad_(True)
            counts["gate"] += 1
        return counts

    def _slot_map_for_pass(self, pass_idx: int) -> dict[int, int]:
        n_layers = self.config.num_hidden_layers
        cfg = self.loop_config
        if pass_idx == 0:
            return {i: i for i in range(n_layers)}
        return {
            i: cfg.virtual_layer_index(i, pass_idx, n_layers)
            for i in range(cfg.core_start, cfg.core_end + 1)
        }

    def _run_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Any | None,
        use_cache: bool,
        cache_position: torch.Tensor,
        use_cache_kwarg: bool,
    ) -> torch.Tensor:
        layer_kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": use_cache,
            "position_embeddings": position_embeddings,
        }
        if use_cache_kwarg:
            layer_kwargs["cache"] = past_key_values
        else:
            layer_kwargs["past_key_values"] = past_key_values
            layer_kwargs["cache_position"] = cache_position

        if self.gradient_checkpointing and self.training and not use_cache:
            gc_kwargs = dict(layer_kwargs)
            gc_kwargs["cache" if use_cache_kwarg else "past_key_values"] = None
            gc_kwargs["use_cache"] = False

            def _fn(h: torch.Tensor) -> torch.Tensor:
                return layer(h, **gc_kwargs)

            return torch_checkpoint(_fn, hidden_states, use_reentrant=False)
        return layer(hidden_states, **layer_kwargs)

    @staticmethod
    def _diag(
        pass_idx: int,
        hidden_states: torch.Tensor,
        g_in: torch.Tensor | None = None,
        g_out: torch.Tensor | None = None,
    ) -> PassDiagnostics:
        with torch.no_grad():
            h_f = hidden_states.detach().to(torch.float32)
            rms = h_f.pow(2).mean(dim=-1).sqrt()
            return PassDiagnostics(
                pass_idx=pass_idx,
                hidden_rms_mean=float(rms.mean().item()),
                hidden_rms_max=float(rms.max().item()),
                finite=bool(torch.isfinite(h_f).all().item()),
                g_in_mean=float(g_in.detach().to(torch.float32).mean().item()) if g_in is not None else None,
                g_out_mean=float(g_out.detach().to(torch.float32).mean().item()) if g_out is not None else None,
            )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        num_passes: int | None = None,
        return_diagnostics: bool = False,
        compute_logits: bool = True,
    ) -> LoopedOutput:
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        cfg = self.loop_config
        passes = cfg.num_passes if num_passes is None else int(num_passes)
        if passes < 1 or passes > cfg.num_passes:
            raise ValueError(f"num_passes={passes} out of range [1, {cfg.num_passes}]")

        qwen_model = self.inner.model
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = qwen_model.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            # config=None lets DynamicCache expand dynamically to 76+ virtual layer slots
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen = past_key_values.get_seq_length(0) if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
                dtype=torch.long,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        mask_params = inspect.signature(create_causal_mask).parameters
        mask_kwargs: dict[str, Any] = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        if "cache" in mask_params:
            mask_kwargs["cache"] = past_key_values
        else:
            mask_kwargs["past_key_values"] = past_key_values
        if "cache_position" in mask_params:
            mask_kwargs["cache_position"] = cache_position

        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(qwen_model, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = qwen_model.rotary_emb(hidden_states, position_ids)
        layers = qwen_model.layers
        n_layers = self.config.num_hidden_layers
        use_cache_kwarg = "cache" in inspect.signature(layers[0].forward).parameters

        def _attn_type(i: int, lyr: nn.Module) -> str:
            t = getattr(lyr, "attention_type", None)
            if t is not None:
                return str(t)
            layer_types = getattr(self.config, "layer_types", None)
            return str(layer_types[i]) if layer_types else "full_attention"

        pass0_cache = _VirtualSlotCache(past_key_values, self._slot_map_for_pass(0)) if past_key_values is not None else None

        # 1. Prelude: layers 0 .. core_start - 1 (run once)
        for idx in range(0, cfg.core_start):
            layer = layers[idx]
            hidden_states = self._run_layer(
                layer,
                hidden_states,
                causal_mask_mapping[_attn_type(idx, layer)],
                position_ids,
                position_embeddings,
                pass0_cache,
                use_cache,
                cache_position,
                use_cache_kwarg,
            )

        h_pre = hidden_states
        diagnostics: list[PassDiagnostics] | None = [] if return_diagnostics else None

        # 2. Core Pass 0: layers core_start .. core_end (no gate; identical to unlooped model)
        h_curr = h_pre
        for idx in range(cfg.core_start, cfg.core_end + 1):
            layer = layers[idx]
            h_curr = self._run_layer(
                layer,
                h_curr,
                causal_mask_mapping[_attn_type(idx, layer)],
                position_ids,
                position_embeddings,
                pass0_cache,
                use_cache,
                cache_position,
                use_cache_kwarg,
            )
        if diagnostics is not None:
            diagnostics.append(self._diag(0, h_curr))

        # 3. Core Passes 1 .. passes - 1: hybrid prelude+previous-pass input gate & output gate
        for p in range(1, passes):
            pass_cache = (
                _VirtualSlotCache(past_key_values, self._slot_map_for_pass(p))
                if past_key_values is not None
                else None
            )
            orig_dtype = h_curr.dtype
            g_in = self.loop_gate.compute_input_gate(h_pre, h_curr)
            x_in = ((1.0 - g_in) * h_pre.to(g_in.dtype) + g_in * h_curr.to(g_in.dtype)).to(orig_dtype)

            h_cand = x_in
            for idx in range(cfg.core_start, cfg.core_end + 1):
                layer = layers[idx]
                h_cand = self._run_layer(
                    layer,
                    h_cand,
                    causal_mask_mapping[_attn_type(idx, layer)],
                    position_ids,
                    position_embeddings,
                    pass_cache,
                    use_cache,
                    cache_position,
                    use_cache_kwarg,
                )

            g_out = self.loop_gate.compute_output_gate(h_curr, h_cand)
            h_curr = ((1.0 - g_out) * h_curr.to(g_out.dtype) + g_out * h_cand.to(g_out.dtype)).to(orig_dtype)
            if diagnostics is not None:
                diagnostics.append(self._diag(p, h_curr, g_in=g_in, g_out=g_out))

        # 4. Coda: layers core_end + 1 .. num_hidden_layers - 1 (run once)
        hidden_states = h_curr
        for idx in range(cfg.core_end + 1, n_layers):
            layer = layers[idx]
            hidden_states = self._run_layer(
                layer,
                hidden_states,
                causal_mask_mapping[_attn_type(idx, layer)],
                position_ids,
                position_embeddings,
                pass0_cache,
                use_cache,
                cache_position,
                use_cache_kwarg,
            )

        hidden_states = qwen_model.norm(hidden_states)
        logits = self.inner.lm_head(hidden_states) if compute_logits else None
        return LoopedOutput(
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            last_hidden_state=hidden_states,
            diagnostics=diagnostics,
        )

    @torch.no_grad()
    def generate_greedy_with_logprobs(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 16,
        num_passes: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Deterministic temperature=0.0 greedy decoding with per-step chosen token & logprob."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Expected input_ids of shape [1, seq_len], got {tuple(input_ids.shape)}")
        was_training = self.training
        self.eval()
        try:
            out = self.forward(input_ids=input_ids, use_cache=True, num_passes=num_passes)
            past = out.past_key_values
            next_logits = out.logits[:, -1, :].to(torch.float32)

            generated_ids: list[int] = []
            chosen_logprobs: list[float] = []
            for _ in range(max_new_tokens):
                log_probs = F.log_softmax(next_logits, dim=-1)
                tok = int(torch.argmax(log_probs, dim=-1).item())
                lp = float(log_probs[0, tok].item())
                generated_ids.append(tok)
                chosen_logprobs.append(lp)
                if eos_token_id is not None and tok == eos_token_id:
                    break
                step_in = torch.tensor([[tok]], device=input_ids.device, dtype=torch.long)
                out = self.forward(
                    input_ids=step_in,
                    past_key_values=past,
                    use_cache=True,
                    num_passes=num_passes,
                )
                past = out.past_key_values
                next_logits = out.logits[:, -1, :].to(torch.float32)

            return {
                "token_ids": generated_ids,
                "logprobs": chosen_logprobs,
            }
        finally:
            if was_training:
                self.train()
