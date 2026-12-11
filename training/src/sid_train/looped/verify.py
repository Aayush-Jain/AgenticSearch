"""Deterministic zero-bug verification suite for Looped Qwen3 (PyTorch + vLLM).

All checks run with ``temperature=0.0``, fixed seeds, and fixed multi-turn prompts so
discrepancies reflect genuine numerical or architectural bugs rather than sampling noise.

Usage (on GPU host with vLLM + Qwen3-4B + 0060 adapter):
    python -m sid_train.looped.verify \\
        --base-model Qwen/Qwen3-4B-Instruct-2507 \\
        --lora-path runs/track-b/checkpoints/tb-r2b/0060 \\
        --passes 1 2 3 \\
        --out logs/trackb/looped_verify.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import LoopConfig
from .gate import LoopGate, load_loop_gate, save_loop_gate
from .model import LoopedQwen3ForCausalLM

DEFAULT_SEED = 20261130

# Fixed deterministic prompt suite (plain + multi-hop reasoning + Qwen3 Hermes tool-call format)
DETERMINISTIC_PROMPTS: tuple[str, ...] = (
    "<|im_start|>system\nYou are a careful multi-hop search agent.<|im_end|>\n"
    "<|im_start|>user\nQuestion: Which river flows through the birthplace of the director of Inception?\n"
    "Plan your first search query.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a careful multi-hop search agent.<|im_end|>\n"
    "<|im_start|>user\nQuestion: What is the population of the capital of the country where Marie Curie was born?\n"
    "Think step by step and state the bridge entity.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou have a tool `search(query: str)`. Emit a JSON tool call inside <tool_call></tool_call>.<|im_end|>\n"
    "<|im_start|>user\nFind the composer of the national anthem of the country that hosted the 1964 Summer Olympics.<|im_end|>\n"
    "<|im_start|>assistant\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"1964 Summer Olympics host country\"}}\n</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\nThe 1964 Summer Olympics were held in Tokyo, Japan.\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a search agent. Cite exact passage IDs.<|im_end|>\n"
    "<|im_start|>user\nPassage [p1]: Ada Lovelace collaborated with Charles Babbage on the Analytical Engine.\n"
    "Passage [p2]: Charles Babbage was born in London in 1791.\n"
    "Where was Ada Lovelace's collaborator born?<|im_end|>\n<|im_start|>assistant\n",
)

MULTI_TURN_CONVERSATION: tuple[str, ...] = (
    "<|im_start|>system\nYou are a multi-hop Wikipedia search agent.<|im_end|>\n"
    "<|im_start|>user\nFind the alma mater of the spouse of the author of Frankenstein.<|im_end|>\n"
    "<|im_start|>assistant\n",
    "I will search for the author of Frankenstein first.<|im_end|>\n"
    "<|im_start|>user\nTool result: Frankenstein was written by Mary Shelley.<|im_end|>\n"
    "<|im_start|>assistant\n",
    "Now I will search for Mary Shelley's spouse.<|im_end|>\n"
    "<|im_start|>user\nTool result: Mary Shelley married Percy Bysshe Shelley in 1816.<|im_end|>\n"
    "<|im_start|>assistant\n",
    "Now I will search for Percy Bysshe Shelley's alma mater.<|im_end|>\n"
    "<|im_start|>user\nTool result: Percy Bysshe Shelley attended University College, Oxford.<|im_end|>\n"
    "<|im_start|>assistant\n",
    "Let me double check the answer concisely.<|im_end|>\n"
    "<|im_start|>user\nSummarize the final answer in one sentence.<|im_end|>\n"
    "<|im_start|>assistant\n",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


def set_deterministic(seed: int = DEFAULT_SEED) -> None:
    """Eliminate avoidable nondeterminism during verification."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def verify_pass1_identity_pytorch(
    base_model: torch.nn.Module,
    looped: LoopedQwen3ForCausalLM,
    input_ids: torch.LongTensor,
    *,
    atol: float = 1e-4,
) -> CheckResult:
    """Check 1: ``num_passes=1`` reproduces the unmodified Qwen3 (+ LoRA) model identically."""
    base_model.eval()
    looped.eval()
    with torch.no_grad():
        ref_logits = base_model(input_ids=input_ids, use_cache=False).logits.to(torch.float32)
        loop_logits = looped(input_ids=input_ids, use_cache=False, num_passes=1).logits.to(torch.float32)
    max_diff = float((ref_logits - loop_logits).abs().max().item())
    mean_diff = float((ref_logits - loop_logits).abs().mean().item())
    exact_argmax = bool(torch.equal(ref_logits.argmax(dim=-1), loop_logits.argmax(dim=-1)))
    passed = max_diff <= atol and exact_argmax
    return CheckResult(
        name="pytorch_pass1_identity",
        passed=passed,
        metrics={"max_abs_diff": max_diff, "mean_abs_diff": mean_diff, "exact_argmax": exact_argmax, "atol": atol},
        detail="num_passes=1 must match unmodified base+LoRA model",
    )


def verify_kv_cache_parity_pytorch(
    looped: LoopedQwen3ForCausalLM,
    input_ids: torch.LongTensor,
    passes_list: tuple[int, ...] = (1, 2, 3),
    *,
    prefix_len: int | None = None,
    atol: float = 1e-4,
    mean_atol: float | None = None,
    require_exact_argmax: bool = True,
) -> CheckResult:
    """Check 2: Full-sequence forward (no cache) matches prefill + token-by-token 76-slot KV cache."""
    looped.eval()
    seq_len = int(input_ids.shape[1])
    split = max(1, seq_len - 4) if prefix_len is None else int(prefix_len)
    per_pass: dict[str, Any] = {}
    all_ok = True

    with torch.no_grad():
        for p in passes_list:
            full_logits = looped(input_ids=input_ids, use_cache=False, num_passes=p).logits.to(torch.float32)

            out = looped(input_ids=input_ids[:, :split], use_cache=True, num_passes=p)
            past = out.past_key_values
            step_logits = [out.logits.to(torch.float32)]
            for pos in range(split, seq_len):
                step_out = looped(
                    input_ids=input_ids[:, pos : pos + 1],
                    past_key_values=past,
                    use_cache=True,
                    num_passes=p,
                )
                past = step_out.past_key_values
                step_logits.append(step_out.logits.to(torch.float32))
            cached_logits = torch.cat(step_logits, dim=1)

            tail_full = full_logits[:, split:, :]
            tail_cached = cached_logits[:, split:, :]
            max_diff = float((full_logits - cached_logits).abs().max().item())
            tail_diff = float((tail_full - tail_cached).abs().max().item())
            tail_mean_diff = float((tail_full - tail_cached).abs().mean().item())
            tail_cos = float(
                F.cosine_similarity(tail_full.reshape(-1, tail_full.size(-1)), tail_cached.reshape(-1, tail_cached.size(-1)), dim=-1)
                .min()
                .item()
            )
            tail_exact_argmax = bool(torch.equal(tail_full.argmax(dim=-1), tail_cached.argmax(dim=-1)))
            expected_kv_slots = looped.loop_config.total_kv_layers(looped.config.num_hidden_layers, num_passes=p)
            actual_kv_slots = len(past)
            mean_ok = True if mean_atol is None else (tail_mean_diff <= mean_atol)
            argmax_ok = tail_exact_argmax if require_exact_argmax else True
            ok = (
                max_diff <= atol
                and mean_ok
                and tail_cos >= 0.999
                and argmax_ok
                and actual_kv_slots == expected_kv_slots
            )
            all_ok = all_ok and ok
            per_pass[f"pass_{p}"] = {
                "max_abs_diff": max_diff,
                "tail_max_abs_diff": tail_diff,
                "tail_mean_abs_diff": tail_mean_diff,
                "tail_min_cosine_sim": tail_cos,
                "tail_exact_argmax": tail_exact_argmax,
                "kv_slots": actual_kv_slots,
                "expected_kv_slots": expected_kv_slots,
                "passed": ok,
            }

    return CheckResult(
        name="pytorch_kv_cache_parity",
        passed=all_ok,
        metrics=per_pass,
        detail="Full-sequence forward must match incremental virtual-slot KV cache at every pass",
    )


def verify_stability_pytorch(
    looped: LoopedQwen3ForCausalLM,
    input_ids: torch.LongTensor,
    *,
    max_growth_ratio: float = 3.0,
) -> CheckResult:
    """Check 3: Hidden-state RMS norms stay finite and bounded across passes 1 -> 2 -> 3."""
    looped.eval()
    with torch.no_grad():
        out = looped(
            input_ids=input_ids,
            use_cache=False,
            num_passes=looped.loop_config.num_passes,
            return_diagnostics=True,
        )
    assert out.diagnostics is not None
    base_rms = max(out.diagnostics[0].hidden_rms_mean, 1e-8)
    ratios = [d.hidden_rms_mean / base_rms for d in out.diagnostics]
    all_finite = all(d.finite for d in out.diagnostics) and bool(torch.isfinite(out.logits).all().item())
    bounded = max(ratios) <= max_growth_ratio
    return CheckResult(
        name="pytorch_activation_stability",
        passed=all_finite and bounded,
        metrics={
            "passes": [asdict(d) for d in out.diagnostics],
            "rms_growth_ratios": [round(r, 4) for r in ratios],
            "max_growth_ratio_limit": max_growth_ratio,
        },
        detail="Hidden-state RMS must stay finite and bounded across passes",
    )


def verify_gradient_flow_pytorch(
    looped: LoopedQwen3ForCausalLM,
    input_ids: torch.LongTensor,
    *,
    test_grad_checkpointing: bool = True,
) -> CheckResult:
    """Check 4: Gradients reach every LoopGate and LoRA param while base Qwen weights stay frozen."""
    counts = looped.freeze_base_keep_lora_and_gate()
    modes = [False, True] if test_grad_checkpointing else [False]
    mode_results: dict[str, Any] = {}
    all_ok = True

    for gc_enabled in modes:
        looped.train()
        looped.set_gradient_checkpointing(gc_enabled)
        looped.zero_grad(set_to_none=True)

        out = looped(input_ids=input_ids, use_cache=False, num_passes=looped.loop_config.num_passes)
        shift_logits = out.logits[:, :-1, :].contiguous().to(torch.float32)
        shift_labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss.backward()

        gate_missing: list[str] = []
        gate_nonfinite: list[str] = []
        gate_zero: list[str] = []
        for name, p in looped.loop_gate.named_parameters():
            if p.grad is None:
                gate_missing.append(name)
            elif not torch.isfinite(p.grad).all():
                gate_nonfinite.append(name)
            elif float(p.grad.abs().max().item()) == 0.0:
                gate_zero.append(name)

        lora_total = 0
        lora_nonzero = 0
        lora_nonfinite: list[str] = []
        frozen_with_grad: list[str] = []
        for name, p in looped.base_model.named_parameters():
            if "lora_" in name:
                lora_total += 1
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        lora_nonfinite.append(name)
                    elif float(p.grad.abs().max().item()) > 0.0:
                        lora_nonzero += 1
            else:
                if p.requires_grad or p.grad is not None:
                    frozen_with_grad.append(name)

        ok = (
            not gate_missing
            and not gate_nonfinite
            and not gate_zero
            and not lora_nonfinite
            and not frozen_with_grad
            and (lora_total == 0 or lora_nonzero > 0)
            and bool(torch.isfinite(loss).item())
        )
        all_ok = all_ok and ok
        mode_results[f"grad_ckpt_{gc_enabled}"] = {
            "loss": float(loss.item()),
            "gate_missing": gate_missing,
            "gate_nonfinite": gate_nonfinite,
            "gate_zero": gate_zero,
            "lora_total": lora_total,
            "lora_nonzero": lora_nonzero,
            "lora_nonfinite": lora_nonfinite,
            "frozen_with_grad": frozen_with_grad,
            "passed": ok,
        }

    looped.zero_grad(set_to_none=True)
    looped.set_gradient_checkpointing(False)
    looped.eval()
    return CheckResult(
        name="pytorch_gradient_flow",
        passed=all_ok,
        metrics={"param_counts": counts, "modes": mode_results},
        detail="Gradients must reach all gate and LoRA weights while base Qwen weights remain frozen",
    )


def verify_gate_roundtrip_pytorch(
    looped: LoopedQwen3ForCausalLM,
    input_ids: torch.LongTensor,
) -> CheckResult:
    """Check 5: Saving and reloading ``loop_gate.safetensors`` + ``loop_config.json`` is bit-exact."""
    looped.eval()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with torch.no_grad():
            before = looped(input_ids=input_ids, use_cache=False, num_passes=looped.loop_config.num_passes).logits
        save_loop_gate(looped.loop_gate, looped.loop_config, tmp_dir)
        cfg_reloaded = LoopConfig.load_json(tmp_dir)
        fresh_gate = LoopGate.from_config(looped.config.hidden_size, cfg_reloaded)
        # Deliberately overwrite weights before reloading to ensure load really restores them
        with torch.no_grad():
            for p in fresh_gate.parameters():
                p.fill_(99.0)
        load_loop_gate(fresh_gate, tmp_dir)
        reloaded = LoopedQwen3ForCausalLM(looped.base_model, cfg_reloaded, loop_gate=fresh_gate)
        reloaded.eval()
        with torch.no_grad():
            after = reloaded(input_ids=input_ids, use_cache=False, num_passes=cfg_reloaded.num_passes).logits
    exact = bool(torch.equal(before, after))
    max_diff = float((before.to(torch.float32) - after.to(torch.float32)).abs().max().item())
    return CheckResult(
        name="pytorch_gate_checkpoint_roundtrip",
        passed=exact and cfg_reloaded == looped.loop_config,
        metrics={"bit_exact": exact, "max_abs_diff": max_diff, "config_exact": cfg_reloaded == looped.loop_config},
        detail="loop_gate.safetensors + loop_config.json round-trip must be bit-exact",
    )


def _vllm_generate_deterministic(
    base_model: str,
    prompts: list[str],
    *,
    lora_path: Path | None,
    hf_overrides: dict[str, Any] | None,
    max_tokens: int,
    max_model_len: int,
    enable_prefix_caching: bool,
    enforce_eager: bool,
    gpu_memory_utilization: float,
) -> tuple[list[dict[str, Any]], float]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm_kwargs: dict[str, Any] = {
        "model": base_model,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enable_prefix_caching": enable_prefix_caching,
        "enforce_eager": enforce_eager,
        "seed": DEFAULT_SEED,
    }
    if hf_overrides is not None:
        llm_kwargs["hf_overrides"] = hf_overrides
    if lora_path is not None:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32

    llm = LLM(**llm_kwargs)
    try:
        sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=1, seed=DEFAULT_SEED)
        lora_req = LoRARequest("tb-r2b-60", 1, str(lora_path)) if lora_path is not None else None
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling, lora_request=lora_req, use_tqdm=False)
        elapsed_s = time.perf_counter() - t0

        rows: list[dict[str, Any]] = []
        for req_out in outputs:
            comp = req_out.outputs[0]
            tids = list(comp.token_ids)
            lps: list[float] = []
            for tid, lp_dict in zip(tids, comp.logprobs or []):
                if isinstance(lp_dict, dict) and tid in lp_dict:
                    lps.append(float(lp_dict[tid].logprob))
            rows.append({"token_ids": tids, "logprobs": lps, "text": comp.text})
        return rows, elapsed_s
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_gpu_vllm_verification(
    base_model: str,
    lora_path: Path | None,
    loop_config: LoopConfig,
    *,
    passes_list: tuple[int, ...] = (1, 2, 3),
    max_new_tokens: int = 24,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.70,
    enforce_eager: bool = True,
    logprob_mean_atol: float = 0.03,
    logprob_max_atol: float = 0.25,
) -> list[CheckResult]:
    """Full deterministic CUDA verification: PyTorch self-checks + vLLM vs PyTorch parity."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .vllm_plugin import register

    set_deterministic(DEFAULT_SEED)
    register()

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    prompts = list(DETERMINISTIC_PROMPTS)

    results: list[CheckResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        gate_dir = tmp_dir / "gate_init"
        gate_perturbed_dir = tmp_dir / "gate_step1"

        # 1. Load PyTorch reference model (+ 0060 LoRA if provided)
        torch_base = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="cuda"
        )
        torch_model: torch.nn.Module = (
            PeftModel.from_pretrained(torch_base, str(lora_path)) if lora_path is not None else torch_base
        )
        torch_model.eval()

        looped = LoopedQwen3ForCausalLM(torch_model, loop_config)
        save_loop_gate(looped.loop_gate, loop_config, gate_dir)

        sample_ids = tokenizer(prompts[0], return_tensors="pt").input_ids.to("cuda")
        results.append(verify_pass1_identity_pytorch(torch_model, looped, sample_ids, atol=2e-2))
        results.append(
            verify_kv_cache_parity_pytorch(
                looped,
                sample_ids,
                passes_list=passes_list,
                atol=1.0,
                mean_atol=0.05,
                require_exact_argmax=True,
            )
        )
        results.append(verify_stability_pytorch(looped, sample_ids))
        results.append(verify_gate_roundtrip_pytorch(looped, sample_ids))
        results.append(verify_gradient_flow_pytorch(looped, sample_ids, test_grad_checkpointing=True))

        # Collect deterministic PyTorch greedy outputs & chosen logprobs at passes 1, 2, 3
        pt_outputs: dict[int, list[dict[str, Any]]] = {}
        for p in passes_list:
            pt_outputs[p] = []
            for prompt in prompts:
                ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
                pt_outputs[p].append(
                    looped.generate_greedy_with_logprobs(
                        ids,
                        max_new_tokens=max_new_tokens,
                        num_passes=p,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                )

        # Create a meaningfully perturbed gate (simulating an RL update) and collect PyTorch outputs
        with torch.no_grad():
            looped.loop_gate.out_fc2.bias.fill_(0.0)  # sigmoid(0) = 0.5 vs sigmoid(-3) = 0.047
        save_loop_gate(looped.loop_gate, loop_config, gate_perturbed_dir)
        pt_perturbed = [
            looped.generate_greedy_with_logprobs(
                tokenizer(prompt, return_tensors="pt").input_ids.to("cuda"),
                max_new_tokens=max_new_tokens,
                num_passes=max(passes_list),
                eos_token_id=tokenizer.eos_token_id,
            )
            for prompt in prompts
        ]

        # Free PyTorch model before spinning up vLLM on the same GPU
        del looped, torch_model, torch_base
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Stock vLLM baseline (unmodified Qwen3ForCausalLM + 0060 LoRA)
        stock_vllm, stock_s = _vllm_generate_deterministic(
            base_model,
            prompts,
            lora_path=lora_path,
            hf_overrides=None,
            max_tokens=max_new_tokens,
            max_model_len=max_model_len,
            enable_prefix_caching=False,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=gpu_memory_utilization,
        )

        # 3. Looped vLLM at each pass count (1, 2, 3) -> compare vs PyTorch AND pass 1 vs stock vLLM
        vllm_by_pass: dict[int, list[dict[str, Any]]] = {}
        timings_s: dict[str, float] = {"stock_vllm_s": round(stock_s, 3)}
        for p in passes_list:
            rows, elapsed = _vllm_generate_deterministic(
                base_model,
                prompts,
                lora_path=lora_path,
                hf_overrides=loop_config.to_hf_overrides(
                    num_passes=p, loop_gate_path=str(gate_dir / "loop_gate.safetensors")
                ),
                max_tokens=max_new_tokens,
                max_model_len=max_model_len,
                enable_prefix_caching=False,
                enforce_eager=enforce_eager,
                gpu_memory_utilization=gpu_memory_utilization,
            )
            vllm_by_pass[p] = rows
            timings_s[f"looped_pass_{p}_s"] = round(elapsed, 3)

        # Check A: vLLM pass 1 vs stock vLLM
        if 1 in vllm_by_pass:
            tok_matches = sum(
                s["token_ids"] == l["token_ids"] for s, l in zip(stock_vllm, vllm_by_pass[1])
            )
            lp_diffs = [
                abs(a - b)
                for s, l in zip(stock_vllm, vllm_by_pass[1])
                for a, b in zip(s["logprobs"], l["logprobs"])
            ]
            max_lp_diff = max(lp_diffs) if lp_diffs else 0.0
            mean_lp_diff = (sum(lp_diffs) / len(lp_diffs)) if lp_diffs else 0.0
            results.append(
                CheckResult(
                    name="vllm_pass1_vs_stock",
                    passed=(
                        tok_matches == len(prompts)
                        and mean_lp_diff <= logprob_mean_atol
                        and max_lp_diff <= logprob_max_atol
                    ),
                    metrics={
                        "prompt_exact_matches": tok_matches,
                        "prompts_total": len(prompts),
                        "mean_logprob_diff": mean_lp_diff,
                        "max_logprob_diff": max_lp_diff,
                        "logprob_mean_atol": logprob_mean_atol,
                        "logprob_max_atol": logprob_max_atol,
                    },
                    detail="LoopedQwen3 (num_passes=1) must match unmodified stock vLLM Qwen3",
                )
            )

        # Check B: vLLM vs PyTorch parity at passes 1, 2, 3
        parity_metrics: dict[str, Any] = {"timings": timings_s}
        parity_ok = True
        for p in passes_list:
            exact_prompts = 0
            tok_total = 0
            tok_equal = 0
            lp_diffs = []
            for pt_row, vl_row in zip(pt_outputs[p], vllm_by_pass[p]):
                if pt_row["token_ids"] == vl_row["token_ids"]:
                    exact_prompts += 1
                for t_pt, t_vl, lp_pt, lp_vl in zip(
                    pt_row["token_ids"], vl_row["token_ids"], pt_row["logprobs"], vl_row["logprobs"]
                ):
                    tok_total += 1
                    if t_pt == t_vl:
                        tok_equal += 1
                        lp_diffs.append(abs(lp_pt - lp_vl))
            max_diff = max(lp_diffs) if lp_diffs else 0.0
            mean_diff = (sum(lp_diffs) / len(lp_diffs)) if lp_diffs else 0.0
            p_ok = (
                exact_prompts == len(prompts)
                and mean_diff <= logprob_mean_atol
                and max_diff <= logprob_max_atol
            )
            parity_ok = parity_ok and p_ok
            parity_metrics[f"pass_{p}"] = {
                "prompt_exact_matches": exact_prompts,
                "prompts_total": len(prompts),
                "token_agreement": f"{tok_equal}/{tok_total}",
                "mean_logprob_diff": mean_diff,
                "max_logprob_diff": max_diff,
                "passed": p_ok,
            }
        results.append(
            CheckResult(
                name="vllm_vs_pytorch_parity",
                passed=parity_ok,
                metrics=parity_metrics,
                detail="Deterministic (temperature=0.0) token & logprob parity between vLLM and PyTorch",
            )
        )

        # Check C: Prefix caching ON vs OFF on a 5-turn conversation at max passes
        max_p = max(passes_list)
        turn_prompts: list[str] = []
        acc = ""
        for chunk in MULTI_TURN_CONVERSATION:
            acc += chunk
            turn_prompts.append(acc)
        overrides_max = loop_config.to_hf_overrides(
            num_passes=max_p, loop_gate_path=str(gate_dir / "loop_gate.safetensors")
        )
        pc_off, _ = _vllm_generate_deterministic(
            base_model,
            turn_prompts,
            lora_path=lora_path,
            hf_overrides=overrides_max,
            max_tokens=max_new_tokens,
            max_model_len=max_model_len,
            enable_prefix_caching=False,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        pc_on, _ = _vllm_generate_deterministic(
            base_model,
            turn_prompts,
            lora_path=lora_path,
            hf_overrides=overrides_max,
            max_tokens=max_new_tokens,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        pc_matches = sum(a["token_ids"] == b["token_ids"] for a, b in zip(pc_off, pc_on))
        pc_lp_diffs = [
            abs(x - y)
            for a, b in zip(pc_off, pc_on)
            for x, y in zip(a["logprobs"], b["logprobs"])
        ]
        pc_max_diff = max(pc_lp_diffs) if pc_lp_diffs else 0.0
        pc_mean_diff = (sum(pc_lp_diffs) / len(pc_lp_diffs)) if pc_lp_diffs else 0.0
        results.append(
            CheckResult(
                name="vllm_prefix_cache_parity",
                passed=(
                    pc_matches == len(turn_prompts)
                    and pc_mean_diff <= logprob_mean_atol
                    and pc_max_diff <= logprob_max_atol
                ),
                metrics={
                    "num_passes": max_p,
                    "turn_exact_matches": pc_matches,
                    "turns_total": len(turn_prompts),
                    "mean_logprob_diff": pc_mean_diff,
                    "max_logprob_diff": pc_max_diff,
                },
                detail="5-turn conversation must match with prefix caching ON vs OFF",
            )
        )

        # Check D: Updated loop_gate.safetensors sync check (matches updated PyTorch, differs from old)
        vllm_perturbed, _ = _vllm_generate_deterministic(
            base_model,
            prompts,
            lora_path=lora_path,
            hf_overrides=loop_config.to_hf_overrides(
                num_passes=max_p, loop_gate_path=str(gate_perturbed_dir / "loop_gate.safetensors")
            ),
            max_tokens=max_new_tokens,
            max_model_len=max_model_len,
            enable_prefix_caching=False,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        pert_matches_pt = sum(
            a["token_ids"] == b["token_ids"] for a, b in zip(pt_perturbed, vllm_perturbed)
        )
        pert_lp_diffs_pt = [
            abs(x - y)
            for a, b in zip(pt_perturbed, vllm_perturbed)
            for x, y in zip(a["logprobs"], b["logprobs"])
        ]
        pert_mean_diff = (sum(pert_lp_diffs_pt) / len(pert_lp_diffs_pt)) if pert_lp_diffs_pt else 0.0
        pert_max_diff = max(pert_lp_diffs_pt, default=0.0)
        pert_changed_vs_old = max(
            (
                abs(x - y)
                for a, b in zip(vllm_by_pass[max_p], vllm_perturbed)
                for x, y in zip(a["logprobs"], b["logprobs"])
            ),
            default=0.0,
        )
        results.append(
            CheckResult(
                name="vllm_gate_weight_sync",
                passed=(
                    pert_matches_pt == len(prompts)
                    and pert_mean_diff <= logprob_mean_atol
                    and pert_max_diff <= logprob_max_atol
                    and pert_changed_vs_old > 1e-4
                ),
                metrics={
                    "matches_updated_pytorch": pert_matches_pt,
                    "prompts_total": len(prompts),
                    "mean_logprob_diff_vs_pytorch": pert_mean_diff,
                    "max_logprob_diff_vs_pytorch": pert_max_diff,
                    "max_logprob_change_vs_init": pert_changed_vs_old,
                },
                detail="Updated loop_gate.safetensors must change vLLM output and match updated PyTorch",
            )
        )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic zero-bug verification for Looped Qwen3.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--lora-path", type=Path, default=None)
    parser.add_argument("--core-start", type=int, default=8)
    parser.add_argument("--core-end", type=int, default=27)
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--gate-rank", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-mem-util", type=float, default=0.70)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = LoopConfig(
        core_start=args.core_start,
        core_end=args.core_end,
        num_passes=max(args.passes),
        gate_rank=args.gate_rank,
    )
    results = run_gpu_vllm_verification(
        args.base_model,
        args.lora_path,
        cfg,
        passes_list=tuple(args.passes),
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
    )
    summary = {
        "all_passed": all(r.passed for r in results),
        "config": cfg.to_dict(),
        "checks": [asdict(r) for r in results],
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
