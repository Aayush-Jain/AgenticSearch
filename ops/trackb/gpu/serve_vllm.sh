#!/usr/bin/env bash
# R3 (final evaluation) and any evaluation outside training: one standalone vLLM on :8300 serving
# the base model as qwen3-4b-base plus stored LoRA checkpoints under ART's names (<model>@<step>).
# Start it with `run.sh vllm MODEL:STEP ...` (supervised, background); no sid-train stage may run.
#
#   run.sh vllm tb-r2a:180 tb-r2a:12 tb-r2b:170 tb-r2c:150 tb-r2c:9
#
# Checkpoints come from runs/track-b/art/sid-track-b/models/<model>/checkpoints/<step:04d>; one pruned
# from the GPU host can be pushed back from the local copy first (trackb.sh push-checkpoint).
# vLLM is pinned and isolated from ART's own runtime (uvx, its own environment).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/trackb/gpu/box.env

VLLM_VERSION=0.34.0
BASE=Qwen/Qwen3-4B-Instruct-2507
CKPTS=runs/track-b/art/sid-track-b/models

modules=()
for spec in "$@"; do
  model=${spec%%:*}; step=${spec##*:}
  dir=$(printf '%s/%s/checkpoints/%04d' "$CKPTS" "$model" "$step")
  [[ -f "$dir/adapter_config.json" ]] || { echo "missing adapter $dir" >&2; exit 1; }
  modules+=("$model@$step=$ROOT/$dir")
done

args=(serve "$BASE" --served-model-name qwen3-4b-base --host 127.0.0.1 --port "$POLICY_PORT"
      --max-model-len 16384 --gpu-memory-utilization 0.85 --enable-prefix-caching
      --enable-auto-tool-choice --tool-call-parser hermes)
if (( ${#modules[@]} )); then
  args+=(--enable-lora --max-lora-rank 32 --max-loras "${#modules[@]}" --lora-modules "${modules[@]}")
fi
echo "vllm==$VLLM_VERSION ${args[*]}"
exec uvx --python 3.12 --from "vllm==$VLLM_VERSION" vllm "${args[@]}"
