"""Pure PyTorch bf16 SFT + GRPO trainer for both Arm 2 (non-looped) and Arm 3 (looped + hybrid gate).

Both arms use the exact same tokenization, assistant-turn masking, precision (bf16),
gradient checkpointing, optimizer, and GRPO update rule so any Recall@10 difference
between Arm 2 and Arm 3 is attributable strictly to looping + gating.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..trajectory import History, sft_messages
from .config import LOOP_GATE_FILENAME, LoopConfig
from .gate import load_loop_gate, save_loop_gate
from .model import LoopedQwen3ForCausalLM

log = logging.getLogger("sid_train.looped.trainer")


@dataclass
class TokenizedHistory:
    input_ids: list[int]
    loss_mask: list[bool]
    n_loss_tokens: int


def _extract_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def tokenize_history(
    tokenizer: Any,
    history: History,
    *,
    max_seq_len: int = 8192,
) -> TokenizedHistory | None:
    """Tokenize one agent ``History`` and mask strictly the agent's own sampled assistant turns."""
    trained_indices = [i for i, item in enumerate(history.items) if "choice" in item]
    if not trained_indices:
        return None
    msgs = sft_messages(history)
    tools = history.tools or None

    full_ids = _extract_ids(
        tokenizer.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=False)
    )
    mask = [False] * len(full_ids)
    for idx in trained_indices:
        pre_ids = _extract_ids(
            tokenizer.apply_chat_template(msgs[:idx], tools=tools, tokenize=True, add_generation_prompt=True)
        )
        upto_ids = _extract_ids(
            tokenizer.apply_chat_template(msgs[: idx + 1], tools=tools, tokenize=True, add_generation_prompt=False)
        )
        start = len(pre_ids)
        end = len(upto_ids)
        if end > len(full_ids) or start >= end:
            continue
        if full_ids[:start] != pre_ids or full_ids[:end] != upto_ids:
            # Fallback alignment check: skip misaligned turn rather than corrupting mask
            continue
        for pos in range(start, end):
            mask[pos] = True

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        mask = mask[:max_seq_len]

    n_loss = sum(mask[1:])  # shifted labels drop token 0
    if n_loss <= 0:
        return None
    return TokenizedHistory(input_ids=full_ids, loss_mask=mask, n_loss_tokens=n_loss)


def tokenize_sft_conversation(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    max_seq_len: int = 8192,
) -> TokenizedHistory | None:
    """Tokenize a plain chat conversation (masking every assistant turn for SFT)."""
    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not assistant_indices:
        return None
    full_ids = _extract_ids(
        tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=True, add_generation_prompt=False)
    )
    mask = [False] * len(full_ids)
    for idx in assistant_indices:
        pre_ids = _extract_ids(
            tokenizer.apply_chat_template(messages[:idx], tools=tools or None, tokenize=True, add_generation_prompt=True)
        )
        upto_ids = _extract_ids(
            tokenizer.apply_chat_template(
                messages[: idx + 1], tools=tools or None, tokenize=True, add_generation_prompt=False
            )
        )
        start, end = len(pre_ids), len(upto_ids)
        if start < end <= len(full_ids) and full_ids[:start] == pre_ids and full_ids[:end] == upto_ids:
            for pos in range(start, end):
                mask[pos] = True
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        mask = mask[:max_seq_len]
    n_loss = sum(mask[1:])
    if n_loss <= 0:
        return None
    return TokenizedHistory(input_ids=full_ids, loss_mask=mask, n_loss_tokens=n_loss)


@dataclass
class GRPOEpisodeInput:
    qid: str
    attempt: int
    reward: float
    num_passes: int
    histories: list[TokenizedHistory]


class LoopedPyTorchTrainer:
    """bf16 PyTorch SFT + GRPO trainer with CPU offload between rollout and train phases."""

    def __init__(
        self,
        *,
        base_model: str,
        init_lora_dir: Path,
        loop_config: LoopConfig | None,
        lora_lr: float = 5e-6,
        gate_lr: float = 2e-3,
        max_grad_norm: float = 1.0,
        device: str = "cuda",
    ) -> None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.base_model_name = base_model
        self.loop_config = loop_config
        self.lora_lr = lora_lr
        self.gate_lr = gate_lr
        self.max_grad_norm = max_grad_norm
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        log.info("loading base %s + LoRA %s (looped=%s)", base_model, init_lora_dir, loop_config is not None)
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
        self.peft_model = PeftModel.from_pretrained(base, str(init_lora_dir), is_trainable=True)

        # Wrap even Arm 2 (non-looped) with passes=1 if loop_config is None, keeping gate frozen/unused
        effective_cfg = loop_config if loop_config is not None else LoopConfig(core_start=8, core_end=27, num_passes=1)
        self.model = LoopedQwen3ForCausalLM(self.peft_model, effective_cfg)
        self.is_looped = loop_config is not None

        if self.is_looped:
            gate_file = Path(init_lora_dir) / LOOP_GATE_FILENAME
            if gate_file.exists():
                load_loop_gate(self.model.loop_gate, gate_file)
                log.info("restored loop_gate weights from %s", gate_file)
            counts = self.model.freeze_base_keep_lora_and_gate()
        else:
            counts = self.model.freeze_base_keep_lora_and_gate()
            for p in self.model.loop_gate.parameters():
                p.requires_grad_(False)
            counts["gate"] = 0

        self.model.set_gradient_checkpointing(True)
        log.info("trainable param counts: %s", counts)

        param_groups: list[dict[str, Any]] = [
            {"params": [p for p in self.peft_model.parameters() if p.requires_grad], "lr": self.lora_lr}
        ]
        if self.is_looped:
            param_groups.append(
                {"params": [p for p in self.model.loop_gate.parameters() if p.requires_grad], "lr": self.gate_lr}
            )
        self.optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

        opt_path = Path(init_lora_dir) / "optimizer.pt"
        if opt_path.exists():
            try:
                self.optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
                log.info("restored optimizer state from %s", opt_path)
            except Exception as exc:
                log.warning("could not restore optimizer state (%r); starting fresh optimizer", exc)

    def set_lr(self, lora_lr: float, gate_lr: float | None = None) -> None:
        self.optimizer.param_groups[0]["lr"] = lora_lr
        if self.is_looped and len(self.optimizer.param_groups) > 1 and gate_lr is not None:
            self.optimizer.param_groups[1]["lr"] = gate_lr

    def to_gpu(self) -> None:
        self.model.to(self.device)
        # Ensure optimizer state tensors live on the same device
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)

    def to_cpu(self) -> None:
        self.model.to("cpu")
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _trainable_params(self) -> list[torch.nn.Parameter]:
        return [p for g in self.optimizer.param_groups for p in g["params"] if p.requires_grad]

    def _gate_bias_stats(self) -> dict[str, float]:
        if not self.is_looped:
            return {}
        with torch.no_grad():
            b = self.model.loop_gate.out_fc2.bias.detach().to(torch.float32)
            return {
                "out_bias_mean": round(float(b.mean().item()), 5),
                "out_bias_min": round(float(b.min().item()), 5),
                "out_bias_max": round(float(b.max().item()), 5),
            }

    def _forward_seq_nll_and_entropy(
        self,
        seq: TokenizedHistory,
        num_passes: int,
    ) -> tuple[torch.Tensor, float, dict[str, float]]:
        ids = torch.tensor([seq.input_ids], dtype=torch.long, device=self.device)
        mask = torch.tensor(seq.loss_mask[1:], dtype=torch.bool, device=self.device)
        labels = ids[0, 1:]

        out = self.model(
            input_ids=ids,
            use_cache=False,
            num_passes=num_passes,
            return_diagnostics=(self.is_looped and num_passes > 1),
            compute_logits=False,
        )
        # Apply lm_head strictly to masked assistant positions (saves ~5 GB peak VRAM + ~40% time on 8k seqs)
        sel_hidden = out.last_hidden_state[0, :-1, :][mask]
        sel_logits = self.model.inner.lm_head(sel_hidden).to(torch.float32)
        sel_labels = labels[mask]

        log_probs = F.log_softmax(sel_logits, dim=-1)
        nll = F.nll_loss(log_probs, sel_labels, reduction="sum")
        with torch.no_grad():
            probs = log_probs.exp()
            entropy = float((-(probs * log_probs).sum(dim=-1).mean()).item())
        diag_info: dict[str, float] = {}
        if out.diagnostics and len(out.diagnostics) > 1:
            last = out.diagnostics[-1]
            if last.g_in_mean is not None:
                diag_info["g_in_mean"] = last.g_in_mean
            if last.g_out_mean is not None:
                diag_info["g_out_mean"] = last.g_out_mean
            diag_info["rms_ratio"] = last.hidden_rms_mean / max(out.diagnostics[0].hidden_rms_mean, 1e-8)
        return nll, entropy, diag_info

    def train_sft_epoch(
        self,
        examples: list[TokenizedHistory],
        *,
        lora_lr: float = 2e-5,
        gate_lr: float = 2e-3,
        grad_accum: int = 8,
        passes_schedule: tuple[int, ...] = (1, 2, 3),
    ) -> dict[str, Any]:
        """Run 1 SFT epoch over tokenized verified trajectories."""
        t0 = time.perf_counter()
        self.to_gpu()
        self.set_lr(lora_lr, gate_lr)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_tokens = 0
        steps = 0
        entropies: list[float] = []
        g_ins: list[float] = []
        g_outs: list[float] = []
        grad_norms: list[float] = []

        accum_tokens = 0
        accum_count = 0
        pending_examples: list[tuple[TokenizedHistory, int]] = []

        def _flush_batch(batch: list[tuple[TokenizedHistory, int]]) -> None:
            nonlocal total_loss, total_tokens, steps
            denom = sum(ex.n_loss_tokens for ex, _ in batch)
            if denom <= 0:
                return
            for ex, p in batch:
                nll, ent, diag = self._forward_seq_nll_and_entropy(ex, num_passes=p)
                (nll / denom).backward()
                total_loss += float(nll.item())
                total_tokens += ex.n_loss_tokens
                entropies.append(ent)
                if "g_in_mean" in diag:
                    g_ins.append(diag["g_in_mean"])
                if "g_out_mean" in diag:
                    g_outs.append(diag["g_out_mean"])
            gn = float(torch.nn.utils.clip_grad_norm_(self._trainable_params(), self.max_grad_norm).item())
            grad_norms.append(gn)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            steps += 1
            if steps % 25 == 0:
                log.info(
                    "SFT step %d/%d: mean_nll=%.4f gn=%.3f g_in=%s g_out=%s elapsed=%.0fs",
                    steps,
                    math.ceil(len(examples) / max(1, grad_accum)),
                    total_loss / max(1, total_tokens),
                    gn,
                    f"{sum(g_ins[-25:])/len(g_ins[-25:]):.4f}" if g_ins else "-",
                    f"{sum(g_outs[-25:])/len(g_outs[-25:]):.4f}" if g_outs else "-",
                    time.perf_counter() - t0,
                )

        for idx, ex in enumerate(examples):
            p = passes_schedule[idx % len(passes_schedule)] if self.is_looped else 1
            pending_examples.append((ex, p))
            accum_tokens += ex.n_loss_tokens
            accum_count += 1
            if accum_count >= grad_accum:
                _flush_batch(pending_examples)
                pending_examples.clear()
                accum_tokens = 0
                accum_count = 0

        if pending_examples:
            _flush_batch(pending_examples)

        # Reset optimizer LR back to RL defaults and clear SFT momentum before RL starts
        self.optimizer.state.clear()
        self.set_lr(self.lora_lr, self.gate_lr)
        self.to_cpu()

        return {
            "examples": len(examples),
            "optimizer_steps": steps,
            "tokens": total_tokens,
            "mean_nll": round(total_loss / max(1, total_tokens), 4),
            "mean_entropy": round(sum(entropies) / max(1, len(entropies)), 4),
            "mean_grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
            "g_in_mean": round(sum(g_ins) / len(g_ins), 4) if g_ins else None,
            "g_out_mean": round(sum(g_outs) / len(g_outs), 4) if g_outs else None,
            **self._gate_bias_stats(),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }

    def train_grpo_step(
        self,
        groups: list[list[GRPOEpisodeInput]],
    ) -> dict[str, Any]:
        """Run one on-policy GRPO step across trainable question groups (bf16 + grad checkpointing)."""
        t0 = time.perf_counter()
        self.to_gpu()
        self.set_lr(self.lora_lr, self.gate_lr)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        # Compute per-group normalized advantages and total weighted token denominator
        weighted_items: list[tuple[TokenizedHistory, int, float]] = []
        total_weighted_tokens = 0.0
        total_raw_tokens = 0
        for group in groups:
            if len(group) < 2:
                continue
            rewards = [e.reward for e in group]
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            if var_r < 1e-12:
                continue
            std_r = math.sqrt(var_r) + 1e-6
            for ep in group:
                if not ep.histories:
                    continue
                adv = max(-3.0, min(3.0, (ep.reward - mean_r) / std_r))
                team_w = 1.0 / len(ep.histories)
                p = ep.num_passes if self.is_looped else 1
                for h in ep.histories:
                    weighted_items.append((h, p, adv * team_w))
                    total_weighted_tokens += h.n_loss_tokens * team_w
                    total_raw_tokens += h.n_loss_tokens

        if not weighted_items or total_weighted_tokens <= 0.0:
            self.to_cpu()
            return {"trainable_histories": 0, "tokens": 0, "elapsed_s": round(time.perf_counter() - t0, 1)}

        loss_accum = 0.0
        entropies: list[float] = []
        g_ins: list[float] = []
        g_outs: list[float] = []
        rms_ratios: list[float] = []

        for hist, p, eff_adv in weighted_items:
            nll, ent, diag = self._forward_seq_nll_and_entropy(hist, num_passes=p)
            # On-policy GRPO gradient: minimize (nll * adv) == maximize (log_prob * adv)
            scaled = nll * (eff_adv / total_weighted_tokens)
            scaled.backward()
            loss_accum += float(scaled.item())
            entropies.append(ent)
            if "g_in_mean" in diag:
                g_ins.append(diag["g_in_mean"])
            if "g_out_mean" in diag:
                g_outs.append(diag["g_out_mean"])
            if "rms_ratio" in diag:
                rms_ratios.append(diag["rms_ratio"])

        grad_norm = float(torch.nn.utils.clip_grad_norm_(self._trainable_params(), self.max_grad_norm).item())
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.to_cpu()

        return {
            "trainable_histories": len(weighted_items),
            "tokens": total_raw_tokens,
            "loss": round(loss_accum, 5),
            "grad_norm": round(grad_norm, 4),
            "entropy": round(sum(entropies) / max(1, len(entropies)), 4),
            "g_in_mean": round(sum(g_ins) / len(g_ins), 4) if g_ins else None,
            "g_out_mean": round(sum(g_outs) / len(g_outs), 4) if g_outs else None,
            **self._gate_bias_stats(),
            "rms_ratio_max": round(max(rms_ratios), 4) if rms_ratios else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }

    def save_checkpoint(self, out_dir: Path, *, save_optimizer: bool = False, extra_meta: dict[str, Any] | None = None) -> Path:
        """Save LoRA adapter + sidecar loop_gate.safetensors + loop_config.json (+ optional optimizer)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.peft_model.save_pretrained(str(out_dir))
        if self.is_looped and self.loop_config is not None:
            save_loop_gate(self.model.loop_gate, self.loop_config, out_dir)
        if save_optimizer:
            torch.save(self.optimizer.state_dict(), out_dir / "optimizer.pt")
        if extra_meta is not None:
            (out_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2) + "\n", encoding="utf-8")
        return out_dir
