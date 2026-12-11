"""Deterministic PyTorch + PEFT LoRA verification tests for Looped Qwen3.

Skipped automatically when torch/transformers/peft are absent (so ``training/tests`` stays green
on light local venvs without GPU dependencies). Run locally on CPU with:
    uv run --python 3.12 --with torch --with transformers==5.2.0 --with peft==0.22.0 --with safetensors \
        --with pytest --with httpx --with pyyaml pytest -q training/tests/test_looped_torch.py
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pytest.importorskip("safetensors")

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from sid_train.looped.config import LoopConfig  # noqa: E402
from sid_train.looped.model import LoopedQwen3ForCausalLM  # noqa: E402
from sid_train.looped.verify import (  # noqa: E402
    set_deterministic,
    verify_gate_roundtrip_pytorch,
    verify_gradient_flow_pytorch,
    verify_kv_cache_parity_pytorch,
    verify_pass1_identity_pytorch,
    verify_stability_pytorch,
)


def _tiny_qwen3_with_lora(*, num_layers: int = 8) -> tuple[torch.nn.Module, LoopConfig]:
    set_deterministic(20261130)
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    base = Qwen3ForCausalLM(qcfg).to(torch.float32)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    # Give LoRA B small deterministic non-zero weights (like a trained 0060 checkpoint)
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.02, generator=gen)
    lcfg = LoopConfig(core_start=2, core_end=5, num_passes=3, gate_rank=16)
    return peft_model, lcfg


def test_deterministic_zero_bug_pytorch_suite() -> None:
    peft_model, lcfg = _tiny_qwen3_with_lora(num_layers=8)
    looped = LoopedQwen3ForCausalLM(peft_model, lcfg)
    input_ids = torch.tensor([[1, 17, 42, 99, 5, 12, 88, 201, 7, 13]], dtype=torch.long)

    r1 = verify_pass1_identity_pytorch(peft_model, looped, input_ids, atol=1e-5)
    assert r1.passed, r1

    r2 = verify_kv_cache_parity_pytorch(looped, input_ids, passes_list=(1, 2, 3), prefix_len=5, atol=1e-4)
    assert r2.passed, r2

    r3 = verify_stability_pytorch(looped, input_ids, max_growth_ratio=3.0)
    assert r3.passed, r3

    r4 = verify_gate_roundtrip_pytorch(looped, input_ids)
    assert r4.passed, r4

    r5 = verify_gradient_flow_pytorch(looped, input_ids, test_grad_checkpointing=True)
    assert r5.passed, r5


def test_edge_slices_no_prelude_and_no_coda() -> None:
    for core_start, core_end in ((0, 3), (4, 7)):
        peft_model, _ = _tiny_qwen3_with_lora(num_layers=8)
        lcfg = LoopConfig(core_start=core_start, core_end=core_end, num_passes=3, gate_rank=16)
        looped = LoopedQwen3ForCausalLM(peft_model, lcfg)
        input_ids = torch.tensor([[3, 8, 19, 24, 51, 62]], dtype=torch.long)

        assert verify_pass1_identity_pytorch(peft_model, looped, input_ids, atol=1e-5).passed
        assert verify_kv_cache_parity_pytorch(looped, input_ids, passes_list=(1, 2, 3), prefix_len=3, atol=1e-4).passed


def test_vllm_gate_math_matches_pytorch_gate_bit_exact() -> None:
    """Import LoopedQwen3Gate directly from qwen3_looped.py and verify bit-exact match with LoopGate."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    from sid_train.looped.gate import LoopGate, save_loop_gate

    vllm_src = (
        Path(__file__).resolve().parents[2]
        / "training"
        / "src"
        / "sid_train"
        / "looped"
        / "_qwen3_looped_vllm.py"
    )
    assert vllm_src.is_file()

    # Load qwen3_looped.py in an isolated namespace with lightweight stubs for vllm.* imports
    saved_modules = {k: sys.modules[k] for k in list(sys.modules) if k == "vllm" or k.startswith("vllm.")}
    try:
        stub_names = [
            "vllm",
            "vllm.compilation",
            "vllm.compilation.decorators",
            "vllm.config",
            "vllm.distributed",
            "vllm.logger",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.attention",
            "vllm.model_executor.layers.attention.encoder_only_attention",
            "vllm.model_executor.layers.layernorm",
            "vllm.model_executor.layers.linear",
            "vllm.model_executor.layers.logits_processor",
            "vllm.model_executor.layers.quantization",
            "vllm.model_executor.layers.rotary_embedding",
            "vllm.model_executor.layers.vocab_parallel_embedding",
            "vllm.model_executor.models",
            "vllm.model_executor.models.interfaces",
            "vllm.model_executor.models.qwen3",
            "vllm.model_executor.models.utils",
            "vllm.sequence",
            "vllm.transformers_utils",
            "vllm.transformers_utils.config",
            "vllm.v1",
            "vllm.v1.attention",
            "vllm.v1.attention.backend",
        ]
        for name in stub_names:
            mod = types.ModuleType(name)
            sys.modules[name] = mod

        sys.modules["vllm.compilation.decorators"].support_torch_compile = lambda **kw: (lambda cls: cls)
        sys.modules["vllm.config"].CacheConfig = object
        sys.modules["vllm.config"].VllmConfig = object
        sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: 1
        sys.modules["vllm.logger"].init_logger = lambda name: types.SimpleNamespace(info=lambda *a, **k: None)
        sys.modules["vllm.model_executor.layers.attention.encoder_only_attention"].Attention = object
        sys.modules["vllm.model_executor.layers.attention.encoder_only_attention"].EncoderOnlyAttention = object
        sys.modules["vllm.model_executor.layers.layernorm"].RMSNorm = object
        sys.modules["vllm.model_executor.layers.linear"].QKVParallelLinear = object
        sys.modules["vllm.model_executor.layers.linear"].RowParallelLinear = object
        sys.modules["vllm.model_executor.layers.logits_processor"].LogitsProcessor = object
        sys.modules["vllm.model_executor.layers.quantization"].QuantizationConfig = object
        sys.modules["vllm.model_executor.layers.rotary_embedding"].get_rope = lambda *a, **k: None
        sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].ParallelLMHead = object
        sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].VocabParallelEmbedding = object
        sys.modules["vllm.sequence"].IntermediateTensors = object
        sys.modules["vllm.transformers_utils.config"].set_default_rope_theta = lambda *a, **k: None
        sys.modules["vllm.v1.attention.backend"].AttentionType = types.SimpleNamespace(
            DECODER="decoder", ENCODER_ONLY="encoder_only"
        )
        sys.modules["vllm.model_executor.models.interfaces"].LocalArgmaxMixin = type("LocalArgmaxMixin", (), {})
        sys.modules["vllm.model_executor.models.interfaces"].SupportsLoRA = type("SupportsLoRA", (), {})
        sys.modules["vllm.model_executor.models.interfaces"].SupportsQuant = type("SupportsQuant", (), {})
        sys.modules["vllm.model_executor.models.qwen3"].Qwen3MLP = object
        sys.modules["vllm.model_executor.models.qwen3"].Qwen3Model = types.SimpleNamespace(hf_to_vllm_mapper=None)
        sys.modules["vllm.model_executor.models.qwen3"].Qwen3ForCausalLM = types.SimpleNamespace(
            packed_modules_mapping={}, embedding_modules={}
        )
        sys.modules["vllm.model_executor.models.utils"].AutoWeightsLoader = object
        sys.modules["vllm.model_executor.models.utils"].extract_layer_index = lambda s: 0
        sys.modules["vllm.model_executor.models.utils"].make_layers = lambda *a, **k: (0, 0, [])
        sys.modules["vllm.model_executor.models.utils"].maybe_prefix = lambda a, b: f"{a}.{b}" if a else b

        spec = importlib.util.spec_from_file_location("vllm.model_executor.models.qwen3_looped", str(vllm_src))
        assert spec and spec.loader
        vmod = importlib.util.module_from_spec(spec)
        sys.modules["vllm.model_executor.models.qwen3_looped"] = vmod
        spec.loader.exec_module(vmod)

        lcfg = LoopConfig(core_start=8, core_end=27, num_passes=3, gate_rank=16, init_seed=20261130)
        qcfg = Qwen3Config(num_hidden_layers=36, hidden_size=64)
        qcfg.loop_config = lcfg.to_dict()
        vsettings = vmod.LoopedQwen3Settings.from_hf_config(qcfg)

        # Virtual KV-slot indices match identically between PyTorch LoopConfig and vLLM LoopedQwen3Settings
        for layer_idx in range(36):
            n_slots = 3 if lcfg.is_core_layer(layer_idx) else 1
            for p in range(n_slots):
                assert lcfg.virtual_layer_index(layer_idx, p, 36) == vsettings.virtual_layer_index(layer_idx, p, 36)

        pt_gate = LoopGate.from_config(64, lcfg)
        vllm_gate = vmod.LoopedQwen3Gate(64, vsettings)

        # Deterministic init produces bit-exact weights and bit-exact outputs across both implementations
        gen = torch.Generator().manual_seed(7)
        h_pre = torch.randn(3, 64, generator=gen)
        h_prev = torch.randn(3, 64, generator=gen)
        h_cand = torch.randn(3, 64, generator=gen)
        assert torch.equal(pt_gate.mix_input(h_pre, h_prev), vllm_gate.mix_input(h_pre, h_prev))
        assert torch.equal(pt_gate.mix_output(h_prev, h_cand), vllm_gate.mix_output(h_prev, h_cand))

        # Sidecar safetensors saved from PyTorch load strictly into vLLM LoopedQwen3Gate
        import tempfile
        from safetensors.torch import load_file

        with tempfile.TemporaryDirectory() as tmp:
            with torch.no_grad():
                pt_gate.out_fc2.bias.fill_(-0.5)
            gate_path, _ = save_loop_gate(pt_gate, lcfg, Path(tmp))
            vllm_gate.load_sidecar_state_dict(load_file(str(gate_path)))
            assert torch.equal(pt_gate.mix_output(h_prev, h_cand), vllm_gate.mix_output(h_prev, h_cand))

        lora_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        for name, _ in vllm_gate.named_modules():
            assert name.split(".")[-1] not in lora_targets
    finally:
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                del sys.modules[k]
        sys.modules.update(saved_modules)


def test_greedy_generation_deterministic_and_pass1_exact() -> None:
    peft_model, lcfg = _tiny_qwen3_with_lora(num_layers=8)
    looped = LoopedQwen3ForCausalLM(peft_model, lcfg)
    input_ids = torch.tensor([[2, 11, 29, 41, 7]], dtype=torch.long)

    run_a = looped.generate_greedy_with_logprobs(input_ids, max_new_tokens=6, num_passes=3)
    run_b = looped.generate_greedy_with_logprobs(input_ids, max_new_tokens=6, num_passes=3)
    assert run_a["token_ids"] == run_b["token_ids"]
    assert run_a["logprobs"] == run_b["logprobs"]

    # Pass 1 greedy tokens must match unmodified PEFT Qwen3 step-by-step
    peft_model.eval()
    p1 = looped.generate_greedy_with_logprobs(input_ids, max_new_tokens=6, num_passes=1)
    cur = input_ids
    expected_toks: list[int] = []
    with torch.no_grad():
        for _ in range(6):
            logits = peft_model(input_ids=cur, use_cache=False).logits[:, -1, :]
            tok = int(logits.argmax(dim=-1).item())
            expected_toks.append(tok)
            cur = torch.cat([cur, torch.tensor([[tok]], dtype=torch.long)], dim=1)
    assert p1["token_ids"] == expected_toks


def test_bf16_base_keeps_loop_gate_fp32_and_updates_every_param_under_adamw(tmp_path) -> None:
    """Regression test: bf16 base must keep LoopGate in fp32 so AdamW never underflows ULP."""
    import torch.nn.functional as F
    from sid_train.looped.gate import load_loop_gate, save_loop_gate

    set_deterministic(20261130)
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    base = Qwen3ForCausalLM(qcfg).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    lcfg = LoopConfig(core_start=2, core_end=5, num_passes=3, gate_rank=16, out_gate_init_bias=-3.0)
    looped = LoopedQwen3ForCausalLM(peft_model, lcfg)
    looped.freeze_base_keep_lora_and_gate()
    looped.set_gradient_checkpointing(True)

    # Base model remains bf16 while every LoopGate parameter stays fp32 (matching PEFT LoRA).
    assert next(looped.inner.parameters()).dtype == torch.bfloat16
    for name, p in looped.loop_gate.named_parameters():
        assert p.dtype == torch.float32, f"{name} unexpectedly cast to {p.dtype}"

    before = {name: p.detach().clone() for name, p in looped.loop_gate.named_parameters()}
    opt = torch.optim.AdamW(looped.loop_gate.parameters(), lr=2e-5)

    input_ids = torch.tensor([[1, 17, 42, 99, 5, 12, 88, 201]], dtype=torch.long)
    looped.train()
    out = looped(input_ids=input_ids, use_cache=False, num_passes=3, compute_logits=False, return_diagnostics=True)
    assert out.last_hidden_state is not None
    assert out.last_hidden_state.dtype == torch.bfloat16
    logits = looped.inner.lm_head(out.last_hidden_state[:, :-1, :]).to(torch.float32)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
    loss.backward()
    opt.step()

    # Even at lr=2e-5 (390x smaller than bf16 half-ULP at -3.0), every gate tensor must move.
    for name, p in looped.loop_gate.named_parameters():
        diff = (p.detach() - before[name]).abs()
        assert float(diff.max().item()) > 0.0, f"{name} did not update under AdamW(lr=2e-5)"
    # Specifically verify out_fc2.bias (-3.0) and all 4 RMSNorm weights (1.0) actually moved.
    assert int(((looped.loop_gate.out_fc2.bias.detach() - before["out_fc2.bias"]).abs() > 0).sum().item()) > 0
    for norm_name in ("in_norm_pre.weight", "in_norm_prev.weight", "out_norm_prev.weight", "out_norm_cand.weight"):
        p = dict(looped.loop_gate.named_parameters())[norm_name]
        assert int(((p.detach() - before[norm_name]).abs() > 0).sum().item()) > 0

    # Save/load roundtrip preserves fp32 bit-exactness.
    gate_path, _ = save_loop_gate(looped.loop_gate, lcfg, tmp_path)
    fresh_gate = type(looped.loop_gate).from_config(64, lcfg)
    load_loop_gate(fresh_gate, gate_path)
    for name, p in looped.loop_gate.named_parameters():
        loaded = dict(fresh_gate.named_parameters())[name]
        assert loaded.dtype == torch.float32
        assert torch.equal(p.detach(), loaded.detach()), f"fp32 roundtrip mismatch for {name}"


