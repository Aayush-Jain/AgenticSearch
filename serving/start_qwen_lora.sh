#!/usr/bin/env bash
# M5 Pro Mac or the Colab VM (ops/colab/vm/run.sh serve policy|coord starts it there, with Colab's ports and
# slots): llama-server with the f16 Qwen3-4B base plus one Track B LoRA (serving/lora_to_gguf.sh), for the
# llama.cpp scores of the 4B rows and for the coordinators of rows 11 and 12.
#
#   LORA=models/lora/tb-r2a@180-F16.gguf ALIAS=tb-r2a@180 serving/start_qwen_lora.sh
#   LORA=none ALIAS=qwen3-4b-f16 serving/start_qwen_lora.sh        # the f16 base alone
#
# Port QLORA_PORT (8002) so it runs next to T-Search (8000) and the Track A coordinator (8001); start
# a second instance on another port for a second adapter. Swarm rows run the gateway against it:
#   SID_GATEWAY_LLM_BASE_URL=http://127.0.0.1:8002/v1 SID_GATEWAY_SLOTS=$QLORA_SLOTS \
#   TB_LLM_BASE_URL=http://127.0.0.1:8002/v1 TB_POLICY_MODEL=$ALIAS TB_TEMPERATURE=<R0's> serving/start_gateway.sh
# Coordinator rows pass --coordinator http://127.0.0.1:8002/v1 --coordinator-model $ALIAS to sid-eval run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a; source serving/serving.env; set +a

BASE=${QLORA_BASE:-models/Qwen3-4B-Instruct-2507-F16.gguf}
LORA=${LORA:?LORA=models/lora/<model>@<step>-F16.gguf or LORA=none}
ALIAS=${ALIAS:?ALIAS, e.g. tb-r2a@180}
PORT=${QLORA_PORT:-8002}
SLOTS=${QLORA_SLOTS:-4}            # one Track B team (up to 4 agents) at a time
CTX_PER_SLOT=${QLORA_CTX_PER_SLOT:-16384}
[[ -f $BASE ]] || { echo "$BASE missing: serving/lora_to_gguf.sh --base-only" >&2; exit 1; }

lora_args=()
if [[ $LORA != none ]]; then
  [[ -f $LORA ]] || { echo "$LORA missing: serving/lora_to_gguf.sh MODEL STEP" >&2; exit 1; }
  lora_args=(--lora "$LORA")
fi

exec "$LLAMA_BIN_DIR/llama-server" \
  --model "$BASE" "${lora_args[@]}" \
  --alias "$ALIAS" \
  --host 127.0.0.1 --port "$PORT" \
  --n-gpu-layers all --flash-attn on --fit off \
  --parallel "$SLOTS" --no-kv-unified \
  --ctx-size $((SLOTS * CTX_PER_SLOT)) \
  --jinja --reasoning off \
  --metrics --slots --no-webui --timeout 600
