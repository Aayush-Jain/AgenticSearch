#!/usr/bin/env bash
# One screen of GPU box state for the Air (`trackb.sh status`): processes, GPU, disk, every arm's
# status.json / warm start / R0 summary (sid-train status), and the running stage's last log lines.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT" || exit 1
source ops/trackb/gpu/box.env
PIDS=logs/trackb/pids

alive() { [[ -f "$PIDS/$1.pid" ]] && kill -0 "$(cat "$PIDS/$1.pid")" 2>/dev/null; }
probe() { curl -sf -o /dev/null --max-time 5 "$1" && echo up || echo down; }

echo "== processes"
for p in search gateway vllm; do printf '%-8s %s\n' "$p" "$(alive "$p" && echo running || echo stopped)"; done
printf 'search   /healthz %s\ngateway  /readyz  %s\npolicy   :%s      %s\n' \
  "$(probe "http://127.0.0.1:$SEARCH_PORT/healthz")" "$(probe "http://127.0.0.1:$GATEWAY_PORT/readyz")" \
  "$POLICY_PORT" "$(probe "http://127.0.0.1:$POLICY_PORT/health")"
label=$(cat "$PIDS/stage.label" 2>/dev/null || echo -)
if alive stage; then echo "stage    $label running"; else echo "stage    $label finished, exit $(cat "$PIDS/stage.exit" 2>/dev/null || echo ?)"; fi

echo; echo "== GPU"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
echo; echo "== disk"
df -h "$ROOT" | tail -1
du -sh runs/track-b/art 2>/dev/null

echo; echo "== sid-train status"
"$SID_TRAIN" status 2>/dev/null || echo "(sid-train not installed yet: run bootstrap)"

if [[ -f logs/trackb/drive_sync.json ]]; then
  echo; echo "== Google Drive sync"
  cat logs/trackb/drive_sync.json
fi

if [[ "$label" != - && -f "logs/trackb/$label.log" ]]; then
  echo; echo "== logs/trackb/$label.log"
  tail -n 15 "logs/trackb/$label.log"
fi
