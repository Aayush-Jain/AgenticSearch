#!/usr/bin/env bash
# Step-safe Google Drive checkpoint & state sync for the Looped Qwen3 experiment.
# Isolated under ${DRIVE_REMOTE:-gdrive:AgenticSearch-TrackB}/loop-exp so historical Track B runs stay untouched.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

export PATH="$ROOT/tools/rclone:$HOME/.local/bin:/usr/local/bin:$PATH"
DRIVE_REMOTE="${DRIVE_REMOTE:-gdrive:AgenticSearch-TrackB}"
LOOP_REMOTE="$DRIVE_REMOTE/loop-exp"

refuse_bcp() {
  if [[ -d data/bcp || -d data/eval/bcp ]]; then
    echo "BrowseComp-Plus data detected; refusing to touch Google Drive." >&2
    exit 1
  fi
}

ensure_rclone() {
  if ! command -v rclone >/dev/null 2>&1; then
    ops/colab/vm/drive_sync.sh install-rclone
  fi
}

STAGE_DIR="/tmp/looped_sync_stage"

_do_upload() {
  rclone copy "$STAGE_DIR/runs/" "$LOOP_REMOTE/runs/" \
    --exclude "*.tmp" \
    --drive-chunk-size 64M --fast-list --transfers 4 --checkers 8 --quiet || true
  if [[ -f "$STAGE_DIR/looped_pipeline.log" ]]; then
    rclone copyto "$STAGE_DIR/looped_pipeline.log" "$LOOP_REMOTE/logs/looped_pipeline.log" --quiet || true
  fi
  python3 -c '
import json, time
from pathlib import Path
Path("logs/trackb/loop_drive_sync.json").write_text(
    json.dumps({"synced_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "ts": time.time()}, indent=2) + "\n"
)
'
  echo "[looped_sync] saved state to $LOOP_REMOTE at $(date -u +%FT%TZ)"
}

_snapshot_state() {
  mkdir -p "$STAGE_DIR/runs"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete --exclude "*.tmp" runs/track-b/loop-exp/ "$STAGE_DIR/runs/"
  else
    rm -rf "$STAGE_DIR/runs"
    cp -a runs/track-b/loop-exp "$STAGE_DIR/runs"
  fi
  if [[ -f logs/trackb/looped_pipeline.log ]]; then
    cp logs/trackb/looped_pipeline.log "$STAGE_DIR/looped_pipeline.log" 2>/dev/null || true
  fi
}

save_state() {
  refuse_bcp
  ensure_rclone
  mkdir -p logs/trackb runs/track-b/loop-exp
  rm -rf logs/trackb/.loop_sync.lock
  exec 9>logs/trackb/.loop_sync.flock
  if ! flock -n 9; then
    echo "looped_sync: another sync is active; skipping"
    return 0
  fi
  _snapshot_state
  # Upload the immutable snapshot in the background while keeping flock FD 9 held,
  # so the GPU resumes the next RL step in ~1s instead of sitting idle for 2-5 min.
  nohup bash -c '
    set -euo pipefail
    rclone copy "$1/runs/" "$2/runs/" --exclude "*.tmp" --drive-chunk-size 64M --fast-list --transfers 4 --checkers 8 --quiet || true
    if [[ -f "$1/looped_pipeline.log" ]]; then
      rclone copyto "$1/looped_pipeline.log" "$2/logs/looped_pipeline.log" --quiet || true
    fi
    python3 - <<PY
import json, time
from pathlib import Path
Path("logs/trackb/loop_drive_sync.json").write_text(
    json.dumps({"synced_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "ts": time.time()}, indent=2) + "\n"
)
PY
    echo "[looped_sync] bg saved state to $2 at $(date -u +%FT%TZ)"
  ' _ "$STAGE_DIR" "$LOOP_REMOTE" </dev/null >>logs/trackb/loop_sync_bg.log 2>&1 &
  echo "[looped_sync] snapshotted & queued bg sync to $LOOP_REMOTE at $(date -u +%FT%TZ)"
}

save_state_wait() {
  refuse_bcp
  ensure_rclone
  mkdir -p logs/trackb runs/track-b/loop-exp
  rm -rf logs/trackb/.loop_sync.lock
  exec 9>logs/trackb/.loop_sync.flock
  flock 9
  _snapshot_state
  _do_upload
}

restore_state() {
  refuse_bcp
  ensure_rclone
  mkdir -p runs/track-b/loop-exp logs/trackb /content/base_ckpt/0060
  echo "[looped_sync] restoring base checkpoint tb-r2b/0060 from Drive..."
  rclone copy "$DRIVE_REMOTE/state/runs/track-b/art/sid-track-b/models/tb-r2b/checkpoints/0060" /content/base_ckpt/0060 --transfers 4
  echo "[looped_sync] restoring loop-exp state from Drive (if any)..."
  rclone copy "$LOOP_REMOTE/runs/" runs/track-b/loop-exp/ --transfers 4 --checkers 8 || true
  echo "[looped_sync] restore complete"
}

case "${1:-}" in
  save) save_state ;;
  save-wait) save_state_wait ;;
  restore) restore_state ;;
  *) echo "usage: $0 {save|save-wait|restore}" >&2; exit 1 ;;
esac
