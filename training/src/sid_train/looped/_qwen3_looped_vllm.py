# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Looped Qwen3 model compatible with HuggingFace weights.

Repeats a contiguous core slice ``[core_start, core_end]`` (inclusive) of Qwen3
decoder layers ``num_passes`` times with shared layer weights (and shared LoRA
adapters when enabled), per-pass virtual KV cache slots, and a shared bottleneck
hybrid gate (prelude + previous-pass input mixer, and previous-pass + candidate
output mixer) applied on passes >= 2.

When ``num_passes == 1``, the gate is bypassed and execution is mathematically
equivalent to ``Qwen3ForCausalLM``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.encoder_only_attention import (
    Attention,
    EncoderOnlyAttention,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.v1.attention.backend import AttentionType

from .interfaces import (
    LocalArgmaxMixin,
    SupportsLoRA,
    SupportsQuant,
)
from .qwen3 import Qwen3ForCausalLM, Qwen3MLP, Qwen3Model
from .utils import (
    AutoWeightsLoader,
    extract_layer_index,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class LoopedQwen3Settings:
    """Parsed ``loop_config`` settings from ``hf_config`` (or ``--hf-overrides``)."""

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
        """Collision-free virtual layer index for per-pass KV cache registration."""
        if pass_idx == 0:
            return layer_idx
        if not self.is_core_layer(layer_idx):
            raise ValueError(
                f"Layer {layer_idx} is outside core [{self.core_start}, {self.core_end}]"
            )
        if not (0 <= pass_idx < self.num_passes):
            raise ValueError(
                f"pass_idx={pass_idx} out of range [0, {self.num_passes})"
            )
        return (
            num_hidden_layers
            + (pass_idx - 1) * self.num_core_layers
            + (layer_idx - self.core_start)
        )

    @classmethod
    def from_hf_config(cls, config: Qwen3Config) -> LoopedQwen3Settings:
        raw: dict[str, Any] = dict(getattr(config, "loop_config", None) or {})
        n_layers = int(config.num_hidden_layers)
        default_start = min(8, max(0, n_layers // 4))
        default_end = min(27, max(default_start, n_layers - 1 - n_layers // 4))
        settings = cls(
            core_start=int(raw.get("core_start", default_start)),
            core_end=int(raw.get("core_end", default_end)),
            num_passes=int(raw.get("num_passes", 3)),
            gate_rank=int(raw.get("gate_rank", 128)),
            in_gate_init_bias=float(raw.get("in_gate_init_bias", 0.0)),
            out_gate_init_bias=float(raw.get("out_gate_init_bias", -3.0)),
            gate_init_std=float(raw.get("gate_init_std", 1e-3)),
            init_seed=int(raw.get("init_seed", 20261130)),
            rms_norm_eps=float(
                raw.get("rms_norm_eps", getattr(config, "rms_norm_eps", 1e-6))
            ),
            loop_gate_path=raw.get("loop_gate_path"),
        )
        if not (0 <= settings.core_start <= settings.core_end < n_layers):
            raise ValueError(
                f"Invalid loop core slice [{settings.core_start}, {settings.core_end}] "
                f"for num_hidden_layers={n_layers}"
            )
        if settings.num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {settings.num_passes}")
        if settings.gate_rank < 1:
            raise ValueError(f"gate_rank must be >= 1, got {settings.gate_rank}")
        return settings


class LoopedRMSNorm(nn.Module):
    """Exact fp32-variance RMSNorm matching HuggingFace Qwen3RMSNorm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.to(torch.float32)
        variance = x_f.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.to(torch.float32)).to(orig_dtype)


class LoopedQwen3Gate(nn.Module):
    """Shared hybrid input/output gate applied on core loop passes >= 2.

    Parameter names deliberately avoid Qwen3 LoRA targets (q_proj, k_proj, v_proj,
    o_proj, gate_proj, up_proj, down_proj) so LoRA adapters only target Qwen3 layers.
    """

    def __init__(self, hidden_size: int, settings: LoopedQwen3Settings) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.settings = settings

        self.in_norm_pre = LoopedRMSNorm(self.hidden_size, eps=settings.rms_norm_eps)
        self.in_norm_prev = LoopedRMSNorm(self.hidden_size, eps=settings.rms_norm_eps)
        self.in_fc1 = nn.Linear(2 * self.hidden_size, settings.gate_rank, bias=True)
        self.in_fc2 = nn.Linear(settings.gate_rank, self.hidden_size, bias=True)

        self.out_norm_prev = LoopedRMSNorm(self.hidden_size, eps=settings.rms_norm_eps)
        self.out_norm_cand = LoopedRMSNorm(self.hidden_size, eps=settings.rms_norm_eps)
        self.out_fc1 = nn.Linear(2 * self.hidden_size, settings.gate_rank, bias=True)
        self.out_fc2 = nn.Linear(settings.gate_rank, self.hidden_size, bias=True)

        self.reset_parameters()

    def reset_parameters(self, seed: int | None = None) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.settings.init_seed if seed is None else int(seed))
        with torch.no_grad():
            for norm in (
                self.in_norm_pre,
                self.in_norm_prev,
                self.out_norm_prev,
                self.out_norm_cand,
            ):
                norm.weight.fill_(1.0)

            fc1_std = (2.0 / (2 * self.hidden_size + self.settings.gate_rank)) ** 0.5
            for fc1 in (self.in_fc1, self.out_fc1):
                w = torch.empty(fc1.weight.shape, dtype=torch.float32, device="cpu")
                w.normal_(mean=0.0, std=fc1_std, generator=gen)
                fc1.weight.copy_(w.to(dtype=fc1.weight.dtype, device=fc1.weight.device))
                fc1.bias.zero_()

            for fc2, bias_val in (
                (self.in_fc2, self.settings.in_gate_init_bias),
                (self.out_fc2, self.settings.out_gate_init_bias),
            ):
                if self.settings.gate_init_std > 0.0:
                    w = torch.empty(fc2.weight.shape, dtype=torch.float32, device="cpu")
                    w.normal_(
                        mean=0.0, std=self.settings.gate_init_std, generator=gen
                    )
                    fc2.weight.copy_(
                        w.to(dtype=fc2.weight.dtype, device=fc2.weight.device)
                    )
                else:
                    fc2.weight.zero_()
                fc2.bias.fill_(bias_val)

    def mix_input(self, h_pre: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.in_norm_pre(h_pre), self.in_norm_prev(h_prev)], dim=-1)
        g_in = torch.sigmoid(self.in_fc2(F.silu(self.in_fc1(x))))
        return (1.0 - g_in) * h_pre + g_in * h_prev

    def mix_output(self, h_prev: torch.Tensor, h_cand: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.out_norm_prev(h_prev), self.out_norm_cand(h_cand)], dim=-1)
        g_out = torch.sigmoid(self.out_fc2(F.silu(self.out_fc1(x))))
        return (1.0 - g_out) * h_prev + g_out * h_cand

    def load_sidecar_state_dict(self, state: dict[str, torch.Tensor]) -> list[str]:
        cleaned: dict[str, torch.Tensor] = {}
        ref = next(self.parameters())
        for k, v in state.items():
            name = k
            for prefix in (
                "model.loop_gate.",
                "base_model.model.model.loop_gate.",
                "loop_gate.",
            ):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    break
            cleaned[name] = v.to(device=ref.device, dtype=ref.dtype)
        self.load_state_dict(cleaned, strict=True)
        return sorted(cleaned.keys())


class LoopedQwen3Attention(nn.Module):
    """Qwen3Attention with shared projections/norms and per-pass Attention KV slots."""

    def __init__(
        self,
        config: Qwen3Config,
        settings: LoopedQwen3Settings,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        per_layer_sliding_window: int | None = None,
        mrope_positions_factor: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            rope_parameters=rope_parameters,
            mrope_positions_factor=mrope_positions_factor,
        )

        attn_cls = (
            EncoderOnlyAttention
            if attn_type == AttentionType.ENCODER_ONLY
            else Attention
        )

        base_layer_idx = extract_layer_index(prefix)
        num_slots = (
            settings.num_passes if settings.is_core_layer(base_layer_idx) else 1
        )
        self.attn = nn.ModuleList()
        for pass_idx in range(num_slots):
            virtual_idx = settings.virtual_layer_index(
                base_layer_idx, pass_idx, int(config.num_hidden_layers)
            )
            unique_prefix = (
                prefix
                if virtual_idx == base_layer_idx
                else prefix.replace(
                    f"layers.{base_layer_idx}", f"layers.{virtual_idx}"
                )
            )
            self.attn.append(
                attn_cls(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    per_layer_sliding_window=per_layer_sliding_window,
                    prefix=f"{unique_prefix}.attn",
                    attn_type=attn_type,
                )
            )

        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.qk_norm:
            q_by_head = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim))
            q = q_by_head.view(q.shape)
            k_by_head = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim))
            k = k_by_head.view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn[pass_idx](q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class LoopedQwen3DecoderLayer(nn.Module):
    """Qwen3DecoderLayer that forwards ``pass_idx`` to select its KV cache slot."""

    def __init__(
        self,
        config: Qwen3Config,
        settings: LoopedQwen3Settings,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
        mrope_positions_factor: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)

        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        self.self_attn = LoopedQwen3Attention(
            config=config,
            settings=settings,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            qk_norm=getattr(config, "qk_norm", True),
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            per_layer_sliding_window=per_layer_sliding_window,
            mrope_positions_factor=mrope_positions_factor,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        pass_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            pass_idx=pass_idx,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class LoopedQwen3Model(nn.Module):
    hf_to_vllm_mapper = Qwen3Model.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config.get_text_config()
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.loop_settings = LoopedQwen3Settings.from_hf_config(config)

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: LoopedQwen3DecoderLayer(
                config=config,
                settings=self.loop_settings,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self.loop_gate = LoopedQwen3Gate(config.hidden_size, self.loop_settings)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual: torch.Tensor | None = None

        s = self.loop_settings
        n_layers = int(self.config.num_hidden_layers)

        # 1. Prelude: layers 0 .. core_start - 1 (run once)
        for idx in range(0, s.core_start):
            hidden_states, residual = self.layers[idx](
                positions, hidden_states, residual, pass_idx=0
            )
        h_pre = hidden_states + residual if residual is not None else hidden_states

        # 2. Core Pass 0: layers core_start .. core_end (no gate; matches base Qwen3)
        # Clone h_pre when looping because vLLM's fused_add_rms_norm mutates
        # ``residual`` in-place inside the first core layer.
        h_state = h_pre.clone() if s.num_passes > 1 else h_pre
        res: torch.Tensor | None = None
        for idx in range(s.core_start, s.core_end + 1):
            h_state, res = self.layers[idx](positions, h_state, res, pass_idx=0)
        h_curr = h_state + res if res is not None else h_state

        # 3. Core Passes 1 .. num_passes - 1: hybrid prelude + previous-pass gating
        for pass_idx in range(1, s.num_passes):
            x_in = self.loop_gate.mix_input(h_pre, h_curr)
            h_state = x_in
            res = None
            for idx in range(s.core_start, s.core_end + 1):
                h_state, res = self.layers[idx](
                    positions, h_state, res, pass_idx=pass_idx
                )
            h_cand = h_state + res if res is not None else h_state
            h_curr = self.loop_gate.mix_output(h_curr, h_cand)

        # 4. Coda: layers core_end + 1 .. num_hidden_layers - 1 (run once)
        hidden_states = h_curr
        residual = None
        for idx in range(s.core_end + 1, n_layers):
            hidden_states, residual = self.layers[idx](
                positions, hidden_states, residual, pass_idx=0
            )

        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def reload_loop_gate(
        self, path_or_state: str | Path | dict[str, torch.Tensor]
    ) -> list[str]:
        """Hot-reload sidecar ``loop_gate.safetensors`` weights in-place."""
        if isinstance(path_or_state, (str, Path)):
            from safetensors.torch import load_file

            target = Path(path_or_state)
            if target.is_dir():
                target = target / "loop_gate.safetensors"
            state = load_file(str(target))
        else:
            state = path_or_state
        return self.loop_gate.load_sidecar_state_dict(state)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

        gate_param_names = {
            f"loop_gate.{name}" for name, _ in self.loop_gate.named_parameters()
        }
        if self.loop_settings.loop_gate_path:
            loaded_gate = self.reload_loop_gate(self.loop_settings.loop_gate_path)
            logger.info(
                "Loaded sidecar loop_gate weights (%d tensors) from %s",
                len(loaded_gate),
                self.loop_settings.loop_gate_path,
            )
            loaded.update(gate_param_names)
        elif not gate_param_names.issubset(loaded):
            # Base Qwen3 checkpoints do not contain loop_gate tensors; preserve the
            # deterministic weak initialization so pass 1 matches base Qwen3 exactly.
            logger.info(
                "No loop_gate weights in base checkpoint; using deterministic weak init "
                "(seed=%d, out_gate_init_bias=%.2f).",
                self.loop_settings.init_seed,
                self.loop_settings.out_gate_init_bias,
            )
            loaded.update(gate_param_names)

        return loaded


class LoopedQwen3ForCausalLM(
    LocalArgmaxMixin,
    nn.Module,
    SupportsLoRA,
    SupportsQuant,
):
    hf_to_vllm_mapper = Qwen3Model.hf_to_vllm_mapper
    packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping
    embedding_modules = Qwen3ForCausalLM.embedding_modules

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config.get_text_config()
        quant_config = vllm_config.quant_config

        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = LoopedQwen3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def reload_loop_gate(
        self, path_or_state: str | Path | dict[str, torch.Tensor]
    ) -> list[str]:
        return self.model.reload_loop_gate(path_or_state)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
