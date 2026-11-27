#!/usr/bin/env bash
# Runs one sid-train stage under `ops/trackb/gpu/run.sh` on an ephemeral Colab VM (`TB_STAGE_WRAPPER`).
# Keeps `stage.pid` alive until the final Google Drive sync finishes, so `ops/colab/hold.py` never
# releases the VM while the post-stage checkpoint upload is still in flight.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT" || exit 1

label=${1:?stage label}; shift
mkdir -p logs/trackb/pids

ops/colab/vm/drive_sync.sh watch "$label" &
watch_pid=$!

child_pid=""
on_term() {
  echo "[stage-sync] $(date -u +%FT%TZ) signal caught; stopping $label and syncing completed steps"
  [[ -n $child_pid ]] && kill -TERM "$child_pid" 2>/dev/null || true
}
trap on_term TERM INT

"$@" &
child_pid=$!
rc=0
wait "$child_pid" || rc=$?

kill "$watch_pid" 2>/dev/null || true
wait "$watch_pid" 2>/dev/null || true

echo "[stage-sync] $(date -u +%FT%TZ) $label exited ($rc); running final Google Drive state-save..."
if ! ops/colab/vm/drive_sync.sh state-save; then
  echo "[stage-sync] $(date -u +%FT%TZ) WARNING: final Google Drive state-save failed" >&2
fi
echo "$rc" > logs/trackb/pids/stage.exit
exit "$rc"
