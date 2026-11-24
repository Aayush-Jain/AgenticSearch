#!/usr/bin/env bash
# Track B processes on the GPU box. The Air calls this over ssh (ops/trackb/air/trackb.sh); every
# process is started with setsid, so it keeps running when the ssh session ends.
#
#   run.sh up                     search-svc and gateway, each restarted if it exits; the gateway
#                                 waits (up to a day) for a policy on :8300
#   run.sh down                   stop the stage, vLLM (R3), gateway and search-svc
#   run.sh halt NAME              stop one of them (search, gateway, vllm, stage)
#   run.sh restart-gateway        e.g. with TB_POLICY_MODEL / TB_TEMPERATURE set (r3.sh does this);
#                                 `stage` puts it back on tb-policy at the training temperature
#   run.sh stage LABEL ARGS...    one sid-train stage in the background (one at a time: one GPU)
#       run.sh stage smoke smoke --clean
#       run.sh stage r0 r0
#       run.sh stage r1 warmstart --arm r1
#       run.sh stage r2a rl --arm r2a --auto-stop
#   run.sh stop ARM               graceful: the RL loop finishes its current step, then exits
#   run.sh kill                   SIGTERM the stage now (the step in progress is lost; a restart
#                                 resumes from ART's newest checkpoint and the same question order)
#   run.sh vllm ARGS...           R3's standalone vLLM (serve_vllm.sh) in the background
#   run.sh logs NAME [N]          last N lines of logs/trackb/NAME.log (a stage label, search, gateway, vllm)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/trackb/gpu/box.env
PIDS=logs/trackb/pids
mkdir -p "$PIDS"

alive() { [[ -f "$PIDS/$1.pid" ]] && kill -0 "$(cat "$PIDS/$1.pid")" 2>/dev/null; }

supervise() {  # NAME CMD...: run CMD in its own session, restarting it while $PIDS/NAME.want exists
  local name=$1; shift
  if alive "$name"; then echo "$name already running"; return; fi
  touch "$PIDS/$name.want"
  setsid bash -c 'name=$1; shift
    while [[ -f logs/trackb/pids/$name.want ]]; do
      echo "[run.sh] $(date -u +%FT%TZ) starting $name" >> "logs/trackb/$name.log"
      "$@" >> "logs/trackb/$name.log" 2>&1 || true
      [[ -f logs/trackb/pids/$name.want ]] && sleep 10
    done' _ "$name" "$@" < /dev/null > /dev/null 2>&1 &
  echo $! > "$PIDS/$name.pid"
  echo "started $name (log logs/trackb/$name.log)"
}

halt() {  # NAME: stop a supervised process group
  rm -f "$PIDS/$1.want"
  if alive "$1"; then
    kill -TERM -- "-$(cat "$PIDS/$1.pid")" 2>/dev/null || true
    for _ in $(seq 60); do alive "$1" || break; sleep 1; done
    alive "$1" && kill -KILL -- "-$(cat "$PIDS/$1.pid")" 2>/dev/null || true
    echo "stopped $1"
  fi
  rm -f "$PIDS/$1.pid"
}

wait_http() {  # URL SECONDS
  for _ in $(seq "$2"); do curl -sf "$1" >/dev/null && return 0; sleep 1; done
  return 1
}

start_gateway() {  # the qwen4b-tb* profiles read TB_POLICY_MODEL / TB_TEMPERATURE once, at startup
  supervise gateway uv run --project services/gateway --frozen sid-gateway
  echo "$TB_POLICY_MODEL $TB_TEMPERATURE" > "$PIDS/gateway.policy"
}

train_policy() {  # what training needs from the gateway: the proxy alias at rollout.train_temperature
  echo "tb-policy $(training/.venv/bin/python -c "import yaml; print(float(yaml.safe_load(open('configs/trackb.yaml'))['rollout']['train_temperature']))")"
}

cmd=${1:-}; shift || true
case "$cmd" in
  up)
    supervise search uv run --project services/search --frozen sid-search serve
    wait_http "http://127.0.0.1:$SEARCH_PORT/healthz" 900 || { echo "search-svc not healthy; run.sh logs search" >&2; exit 1; }
    curl -s "http://127.0.0.1:$SEARCH_PORT/corpora" | head -c 400; echo
    start_gateway
    ;;
  down)
    halt stage; halt vllm; halt gateway; halt search
    rm -f "$PIDS/vllm.adapters"
    ;;
  halt)
    halt "${1:?name}"
    ;;
  restart-gateway)
    halt gateway
    start_gateway
    ;;
  stage)
    label=${1:?label}; shift
    if alive stage; then echo "a stage is running: $(cat "$PIDS/stage.label"); run.sh stop/kill it first" >&2; exit 1; fi
    if alive vllm; then echo "R3's vLLM holds the GPU; run.sh halt vllm first" >&2; exit 1; fi
    alive search && alive gateway || { echo "services not up; run.sh up first" >&2; exit 1; }
    want=$(train_policy)
    if [[ "$(cat "$PIDS/gateway.policy" 2>/dev/null)" != "$want" ]]; then
      echo "gateway serves $(cat "$PIDS/gateway.policy" 2>/dev/null || echo ?); restarting it with $want"
      halt gateway
      TB_POLICY_MODEL=${want% *} TB_TEMPERATURE=${want#* } start_gateway
    fi
    echo "$label" > "$PIDS/stage.label"
    rm -f "$PIDS/stage.exit"
    if [[ -n ${TB_STAGE_WRAPPER:-} ]]; then
      setsid "$TB_STAGE_WRAPPER" "$label" "$SID_TRAIN" "$@" >> "logs/trackb/$label.log" 2>&1 < /dev/null &
    else
      setsid bash -c '"$@"; echo $? > logs/trackb/pids/stage.exit' _ "$SID_TRAIN" "$@" \
        >> "logs/trackb/$label.log" 2>&1 < /dev/null &
    fi
    echo $! > "$PIDS/stage.pid"
    echo "started stage $label: sid-train $* (log logs/trackb/$label.log)"
    ;;
  stop)
    arm=${1:?arm}
    mkdir -p "runs/track-b/$arm" && touch "runs/track-b/$arm/STOP"
    echo "runs/track-b/$arm/STOP written; the loop exits after its current step and removes it"
    ;;
  kill)
    if alive stage; then kill -TERM -- "-$(cat "$PIDS/stage.pid")"; echo "SIGTERM sent to $(cat "$PIDS/stage.label")"; else echo "no stage running"; fi
    ;;
  vllm)
    if alive stage; then echo "a sid-train stage holds the GPU" >&2; exit 1; fi
    supervise vllm ops/trackb/gpu/serve_vllm.sh "$@"
    ;;
  logs)
    tail -n "${2:-60}" "logs/trackb/${1:?name}.log"
    ;;
  *)
    sed -n '2,20p' "$0"; exit 1
    ;;
esac
