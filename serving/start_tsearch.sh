#!/usr/bin/env bash
# Worker-model llama-server (T-Search by default, following the t-tech/T-Search-GGUF reference
# setup; SERVE_MODEL=searchswarm serves SearchSwarm). One slot per concurrently running agent;
# the gateway leases slots per session.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a; source serving/serving.env; set +a

SPEC_ARGS=()
if [ "${TSEARCH_MTP}" = "on" ]; then
  SPEC_ARGS=(--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.0 --spec-draft-ngl all)
fi

exec "$LLAMA_BIN_DIR/llama-server" \
  --model "$TSEARCH_MODEL" \
  --alias "$TSEARCH_ALIAS" \
  --host 127.0.0.1 --port "$TSEARCH_PORT" \
  --n-gpu-layers all --flash-attn on --fit off \
  --parallel "$TSEARCH_SLOTS" --no-kv-unified \
  --ctx-size $((TSEARCH_SLOTS * TSEARCH_CTX_PER_SLOT)) \
  --cache-type-k "$TSEARCH_KV_TYPE" --cache-type-v "$TSEARCH_KV_TYPE" \
  --jinja --reasoning on --reasoning-format deepseek \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  --metrics --slots --no-webui --timeout 3600
