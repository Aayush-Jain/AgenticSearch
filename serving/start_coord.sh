#!/usr/bin/env bash
# Qwen coordinator llama-server (non-thinking instruct model, JSON-schema constrained output).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a; source serving/serving.env; set +a

exec "$LLAMA_BIN_DIR/llama-server" \
  --model "$COORD_MODEL" \
  --alias "$COORD_ALIAS" \
  --host 127.0.0.1 --port "$COORD_PORT" \
  --n-gpu-layers all --flash-attn on --fit off \
  --parallel "$COORD_SLOTS" --no-kv-unified \
  --ctx-size $((COORD_SLOTS * COORD_CTX_PER_SLOT)) \
  --jinja --reasoning off \
  --metrics --slots --no-webui --timeout 600
