#!/usr/bin/env bash
# Track B processes on the Colab VM. The controller calls this over `colab ssh` (ops/colab/colab.sh);
# every process is started with setsid, so it keeps running when the ssh session ends. The VM itself
# stays assigned only while the controller's hold cell runs (ops/colab/hold.py).
#
#   run.sh up                         search-svc (restarted if it exits)
#   run.sh serve tsearch              T-Search llama-server on :8000 (serving/start_tsearch.sh)
#   run.sh serve policy|coord ALIAS [GGUF|none] [BASE]
#                                     Qwen3-4B (BASE, default the f16 base) with an optional LoRA GGUF on :8002 | :8003
#   run.sh gateway tsearch            gateway over T-Search's slots (rows 11-14)
#   run.sh gateway policy MODEL T     gateway over the 4B server's slots; the qwen4b-tb* profiles get MODEL at T
#   run.sh halt NAME                  stop one process (search, tsearch, policy, coord, gateway, stage)
#   run.sh down                       stop everything
#   run.sh stage LABEL CMD...         one long command in the background (bootstrap, rows); one at a time
#   run.sh kill                       SIGTERM the stage now (sid-eval resumes finished queries on the next run)
#   run.sh status                     processes, servers, GPU, disk, the stage log tail
#   run.sh logs NAME [N]              last N lines of logs/colab/NAME.log
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/colab/vm/colab.env
PIDS=logs/colab/pids
mkdir -p "$PIDS"

alive() { [[ -f "$PIDS/$1.pid" ]] && kill -0 "$(cat "$PIDS/$1.pid")" 2>/dev/null; }

supervise() {  # NAME CMD...: run CMD in its own session, restarting it while $PIDS/NAME.want exists
  local name=$1; shift
  if alive "$name"; then echo "$name already running"; return; fi
  touch "$PIDS/$name.want"
  setsid bash -c 'name=$1; shift
    while [[ -f logs/colab/pids/$name.want ]]; do
      echo "[run.sh] $(date -u +%FT%TZ) starting $name" >> "logs/colab/$name.log"
      "$@" >> "logs/colab/$name.log" 2>&1 || true
      [[ -f logs/colab/pids/$name.want ]] && sleep 10
    done' _ "$name" "$@" < /dev/null > /dev/null 2>&1 &
  echo $! > "$PIDS/$name.pid"
  echo "started $name (log logs/colab/$name.log)"
}

halt() {  # NAME: stop a supervised process group
  rm -f "$PIDS/$1.want"
  if alive "$1"; then
    kill -TERM -- "-$(cat "$PIDS/$1.pid")" 2>/dev/null || true
    for _ in $(seq 60); do alive "$1" || break; sleep 1; done
    alive "$1" && kill -KILL -- "-$(cat "$PIDS/$1.pid")" 2>/dev/null || true
    echo "stopped $1"
  fi
  rm -f "$PIDS/$1.pid" "$PIDS/$1.id"
}

wait_http() {  # URL SECONDS
  for _ in $(seq "$2"); do curl -sf "$1" >/dev/null && return 0; sleep 1; done
  return 1
}

cmd=${1:-}; shift || true
case "$cmd" in
  up)
    supervise search uv run --project services/search --frozen sid-search serve
    wait_http "http://127.0.0.1:$SEARCH_PORT/healthz" 900 || { echo "search-svc not healthy; run.sh logs search" >&2; exit 1; }
    ;;
  serve)
    name=${1:?tsearch, policy or coord}
    case "$name" in
      tsearch)
        id="tsearch $TSEARCH_SLOTS"
        [[ "$(cat "$PIDS/tsearch.id" 2>/dev/null)" == "$id" ]] && alive tsearch && { echo "tsearch already serving"; exit 0; }
        halt tsearch
        supervise tsearch serving/start_tsearch.sh
        port=$TSEARCH_PORT ;;
      policy|coord)
        alias=${2:?alias}; gguf=${3:-none}; base=${4:-$BASE_F16}
        if [[ $name == policy ]]; then port=$POLICY_PORT slots=$QLORA_SLOTS ctx=$QLORA_CTX_PER_SLOT
        else port=$COORD_PORT slots=$COORD_SLOTS ctx=$COORD_CTX_PER_SLOT; fi
        id="$alias $gguf $base $slots"
        [[ "$(cat "$PIDS/$name.id" 2>/dev/null)" == "$id" ]] && alive "$name" && { echo "$name already serves $alias"; exit 0; }
        halt "$name"
        QLORA_BASE=$base LORA=$gguf ALIAS=$alias QLORA_PORT=$port QLORA_SLOTS=$slots QLORA_CTX_PER_SLOT=$ctx \
          supervise "$name" serving/start_qwen_lora.sh ;;
      *) echo "serve tsearch|policy|coord" >&2; exit 1 ;;
    esac
    echo "$id" > "$PIDS/$name.id"
    wait_http "http://127.0.0.1:$port/health" 1800 || { echo "$name not healthy; run.sh logs $name" >&2; exit 1; }
    ;;
  gateway)
    mode=${1:?tsearch or policy}
    export SID_GATEWAY_PORT=$GATEWAY_PORT SID_GATEWAY_SEARCH_BASE_URL=http://127.0.0.1:$SEARCH_PORT
    case "$mode" in
      tsearch)
        id="tsearch $TSEARCH_SLOTS"
        export SID_GATEWAY_LLM_BASE_URL=http://127.0.0.1:$TSEARCH_PORT/v1 SID_GATEWAY_SLOTS=$TSEARCH_SLOTS ;;
      policy)
        model=${2:?model alias}; temp=${3:?temperature}
        id="policy $model $temp $QLORA_SLOTS"
        # The qwen4b-tb* profiles read these once, at startup.
        export SID_GATEWAY_LLM_BASE_URL=http://127.0.0.1:$POLICY_PORT/v1 SID_GATEWAY_SLOTS=$QLORA_SLOTS \
          TB_LLM_BASE_URL=http://127.0.0.1:$POLICY_PORT/v1 TB_POLICY_MODEL=$model TB_TEMPERATURE=$temp ;;
      *) echo "gateway tsearch|policy MODEL T" >&2; exit 1 ;;
    esac
    [[ "$(cat "$PIDS/gateway.id" 2>/dev/null)" == "$id" ]] && alive gateway && { echo "gateway already in mode: $id"; exit 0; }
    halt gateway
    supervise gateway uv run --project services/gateway --frozen sid-gateway
    echo "$id" > "$PIDS/gateway.id"
    wait_http "http://127.0.0.1:$GATEWAY_PORT/readyz" 300 || { echo "gateway not ready; run.sh logs gateway" >&2; exit 1; }
    ;;
  halt)
    halt "${1:?name}"
    ;;
  down)
    halt stage; halt gateway; halt tsearch; halt policy; halt coord; halt search
    ;;
  stage)
    label=${1:?label}; shift
    if alive stage; then echo "a stage is running: $(cat "$PIDS/stage.label"); run.sh kill it first" >&2; exit 1; fi
    echo "$label" > "$PIDS/stage.label"
    rm -f "$PIDS/stage.exit"
    setsid bash -c '"$@"; echo $? > logs/colab/pids/stage.exit' _ "$@" >> "logs/colab/$label.log" 2>&1 < /dev/null &
    echo $! > "$PIDS/stage.pid"
    echo "started stage $label: $* (log logs/colab/$label.log)"
    ;;
  kill)
    if alive stage; then kill -TERM -- "-$(cat "$PIDS/stage.pid")"; echo "SIGTERM sent to $(cat "$PIDS/stage.label")"; else echo "no stage running"; fi
    ;;
  status)
    for n in search tsearch policy coord gateway stage; do
      if alive "$n"; then printf '%-8s up    %s\n' "$n" "$(cat "$PIDS/$n.id" 2>/dev/null || true)"; else printf '%-8s down\n' "$n"; fi
    done
    label=$(cat "$PIDS/stage.label" 2>/dev/null || true)
    [[ -n $label ]] && echo "stage $label, exit $(cat "$PIDS/stage.exit" 2>/dev/null || echo '-')"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader || echo "no GPU on this VM"
    df -h "$ROOT" | tail -1
    if [[ -n $label && -f logs/colab/$label.log ]]; then echo "-- logs/colab/$label.log"; tail -n 15 "logs/colab/$label.log"; fi
    ;;
  logs)
    tail -n "${2:-60}" "logs/colab/${1:?name}.log"
    ;;
  *)
    sed -n '2,18p' "$0"; exit 1
    ;;
esac
