#!/usr/bin/env bash
# tsearch-gateway: the only process that imports the T-Search harness. Its slot count must
# equal the llama-server --parallel value; startup fails otherwise.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a; source serving/serving.env; set +a

export SID_GATEWAY_PORT="$GATEWAY_PORT"
export SID_GATEWAY_SLOTS="$TSEARCH_SLOTS"
export SID_GATEWAY_LLM_BASE_URL="http://127.0.0.1:$TSEARCH_PORT/v1"
export SID_GATEWAY_SEARCH_BASE_URL="http://127.0.0.1:$SEARCH_PORT"
exec uv run --project services/gateway --frozen sid-gateway
