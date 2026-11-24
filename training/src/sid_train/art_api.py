"""The only module that imports OpenPipe ART (openpipe-art[backend]==0.5.24, GPU box only).

ART's API moves between releases; everything sid-train needs from it is here, so an upgrade is
one file plus the GPU smoke test (`sid-train smoke`). Checked against the 0.5.24 sources:
- ``art.TrainableModel(name, run_name, project, base_model, lora_config, base_path, _internal_config)``
- ``art.local.LocalBackend(path=...)``; ``await model.register(backend)`` starts ART's managed vLLM
  (hermes tool parser, token ids as logprobs) and sets ``model.inference_base_url`` / ``_api_key``
- ``model.get_inference_name(step)`` -> ``<name>@<step>``; ``await model.get_step()``
- ``backend.exact_adapter_lease(model, step)``: serve an older checkpoint while the lease is held
- checkpoints are deleted only on request (sid-train prune), never by ART during training
- ``await backend.train(model, groups, learning_rate=...)`` -> result with ``.step`` and ``.metrics``
- ``await model.train_sft(trajectories, config=art.TrainSFTConfig(...))``
- ``await backend._experimental_fork_checkpoint(model, from_model=..., not_after_step=...)``
- ``art.Trajectory(messages_and_choices, tools, additional_histories=[LegacyHistory], reward, metrics)``
"""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .settings import ART_DIR, TrackB
from .trajectory import Built, History

log = logging.getLogger("sid_train.art")

ART_VERSION = "0.5.24"


def _art() -> Any:
    try:
        import art
    except ImportError:
        raise SystemExit("OpenPipe ART is not installed: run ops/trackb/gpu/bootstrap.sh on the GPU box") from None
    version = importlib.metadata.version("openpipe-art")
    if version != ART_VERSION:
        log.warning("openpipe-art %s installed; sid-train was written against %s", version, ART_VERSION)
    return art


def checkpoint_dir(cfg: TrackB, model: str, step: int) -> Path:
    """ART's layout: <art path>/<project>/models/<model>/checkpoints/<step:04d> (adapter files)."""
    return ART_DIR / cfg["project"] / "models" / model / "checkpoints" / f"{step:04d}"


def checkpoint_steps(cfg: TrackB, model: str) -> list[int]:
    root = ART_DIR / cfg["project"] / "models" / model / "checkpoints"
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()) if root.exists() else []


@dataclass
class Policy:
    backend: Any
    model: Any

    @property
    def base_url(self) -> str:
        return str(self.model.inference_base_url).rstrip("/")

    @property
    def api_key(self) -> str | None:
        return self.model.inference_api_key

    def served_name(self, step: int | None = None) -> str:
        return str(self.model.get_inference_name(step))

    async def step(self) -> int:
        return int(await self.model.get_step())

    @asynccontextmanager
    async def at_step(self, step: int) -> AsyncIterator[str]:
        """The served name of checkpoint ``step``; an older step is loaded into vLLM for the duration."""
        if step == await self.step():
            yield self.served_name()
            return
        async with self.backend.exact_adapter_lease(self.model, step):
            yield self.served_name(step)

    async def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if close is not None:
            await close()


def _patch_vllm_cudart() -> None:
    """Ensure ART's managed vLLM child loads real libcudart before tilelang's libcudart_stub.so (CUDA 13)."""
    try:
        from art import vllm_runtime as vr
    except ImportError:
        return
    if getattr(vr, "_sid_cudart_patched", False):
        return
    orig = vr._vllm_runtime_subprocess_env

    def _wrapped(runtime_command: list[str] | None = None) -> dict[str, str]:
        env = orig(runtime_command)
        candidates: list[Path] = []
        if runtime_command:
            rdir = vr._runtime_dir_from_bin(Path(runtime_command[0]))
            if rdir is not None:
                candidates.extend(
                    sorted((rdir / ".venv" / "lib").glob("python*/site-packages/nvidia/*/lib/libcudart.so.*"))
                )
        candidates.extend(
            [
                Path("/usr/local/cuda/lib64/libcudart.so"),
                Path("/usr/local/cuda/lib64/libcudart.so.13"),
                Path("/usr/local/cuda/lib64/libcudart.so.12"),
            ]
        )
        so = next((str(p) for p in candidates if p.exists() and "stub" not in p.name), None)
        if so:
            prev = env.get("LD_PRELOAD", "")
            if so not in prev.split(":"):
                env["LD_PRELOAD"] = f"{so}:{prev}" if prev else so
            env.setdefault("VLLM_CUDART_SO_PATH", so)
        return env

    vr._vllm_runtime_subprocess_env = _wrapped
    vr._sid_cudart_patched = True


async def open_policy(
    cfg: TrackB, model_name: str, run_name: str, fork_from: tuple[str, int] | None = None
) -> Policy:
    """Registers ``model_name`` with ART's LocalBackend (starting vLLM). ``fork_from=(model, step)``
    first copies that model's checkpoint at or before ``step`` (R2b starts from R2a's warm start)."""
    art = _art()
    _patch_vllm_cudart()
    from art.local import LocalBackend

    backend = LocalBackend(path=str(ART_DIR))
    engine = dict(cfg["engine"])
    model = art.TrainableModel(
        name=model_name,
        run_name=run_name,
        project=cfg["project"],
        base_model=cfg["base_model"],
        lora_config={"rank": int(cfg["lora"]["rank"]), "alpha": int(cfg["lora"]["alpha"])},
        base_path=str(ART_DIR),
        _internal_config={
            "init_args": {"max_seq_length": int(engine["max_model_len"])},
            "engine_args": {
                "max_model_len": int(engine["max_model_len"]),
                "gpu_memory_utilization": float(engine["gpu_memory_utilization"]),
            },
        },
    )
    if fork_from is not None and not checkpoint_steps(cfg, model_name):
        source, step = fork_from
        log.info("forking %s from %s at step <= %d", model_name, source, step)
        await backend._experimental_fork_checkpoint(model, from_model=source, not_after_step=step, verbose=True)
    await model.register(backend)
    return Policy(backend, model)


def _items(history: History) -> list[Any]:
    from openai.types.chat.chat_completion import Choice

    return [Choice.model_validate(i["choice"]) if "choice" in i else i for i in history.items]


def to_trajectory(built: Built, reward: float, metrics: dict[str, float], metadata: dict[str, Any]) -> Any:
    """One team episode -> one ART Trajectory (root first, every other history additional)."""
    art = _art()
    from art.trajectories import LegacyHistory

    main, *rest = built.histories
    return art.Trajectory(
        messages_and_choices=_items(main),
        tools=main.tools,
        additional_histories=[LegacyHistory(messages_and_choices=_items(h), tools=h.tools) for h in rest],
        reward=reward,
        metrics=metrics,
        metadata={k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool)) or v is None},
    )


async def train_rl(policy: Policy, groups: list[list[Any]], learning_rate: float) -> tuple[int, dict[str, float]]:
    """One GRPO step over the question groups; ART saves the new LoRA checkpoint and serves it."""
    art = _art()
    result = await policy.backend.train(
        policy.model, [art.TrajectoryGroup(g) for g in groups], learning_rate=learning_rate
    )
    return int(result.step), {k: float(v) for k, v in (result.metrics or {}).items()}


async def train_sft(
    policy: Policy, conversations: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]], learning_rate: float
) -> int:
    """Supervised warm start on plain chat conversations (every assistant turn trains)."""
    art = _art()
    trajectories = [art.Trajectory(messages_and_choices=msgs, tools=tools, reward=0.0) for msgs, tools in conversations]
    await policy.model.train_sft(trajectories, config=art.TrainSFTConfig(learning_rate=learning_rate, assistant_turns="all"))
    return await policy.step()
