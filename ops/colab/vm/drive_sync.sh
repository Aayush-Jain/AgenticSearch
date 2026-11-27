#!/usr/bin/env bash
# Google Drive cache and step-safe checkpoint sync on a Colab VM (Track B open data only).
# Never runs live training or SQLite/Lucene I/O directly on Drive FUSE: everything runs on local SSD
# (/content/AgenticSearch) and syncs cleanly between chunks/steps.
#
# Supports two backends automatically:
#   1. Headless rclone (preferred): /root/.config/rclone/rclone.conf with remote `${DRIVE_REMOTE:-gdrive:AgenticSearch-TrackB}`
#   2. Mounted Colab Drive UI:      `${DRIVE_MOUNT_DIR:-/content/drive/MyDrive/AgenticSearch-TrackB}`
#
# Commands:
#   drive_sync.sh install-rclone      install static rclone binary to tools/rclone/rclone if missing
#   drive_sync.sh status              detected backend, remote contents and last sync stamp
#   drive_sync.sh cache-save          archive wiki18, Qwen3-4B HF cache, JDK 21 and tokenizer to Drive (once)
#   drive_sync.sh cache-restore       unpack cached bootstrap artifacts from Drive onto local SSD
#   drive_sync.sh state-save          step-safe backup of runs/track-b/ (arms + completed ART steps) and logs/trackb/
#   drive_sync.sh state-restore       restore runs/track-b/ and logs/trackb/ from Drive onto local SSD
#   drive_sync.sh restore-all         cache-restore + state-restore (run before bootstrap on a fresh VM)
#   drive_sync.sh watch [LABEL]       background loop: state-save whenever a step finishes or every SYNC_INTERVAL_S
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

export PATH="$ROOT/tools/rclone:$HOME/.local/bin:$PATH"
DRIVE_REMOTE=${DRIVE_REMOTE:-gdrive:AgenticSearch-TrackB}
DRIVE_REMOTE_NAME=${DRIVE_REMOTE%%:*}
DRIVE_MOUNT_DIR=${DRIVE_MOUNT_DIR:-/content/drive/MyDrive/AgenticSearch-TrackB}
SYNC_INTERVAL_S=${SYNC_INTERVAL_S:-180}
WATCH_POLL_S=${WATCH_POLL_S:-15}
PRUNE_DRIVE_OLD=${PRUNE_DRIVE_OLD:-1}
KEEP_RECENT_STEPS=${KEEP_RECENT_STEPS:-2}

py() {
  if [[ -x training/.venv/bin/python ]]; then training/.venv/bin/python "$@"
  elif [[ -x evaluation/.venv/bin/python ]]; then evaluation/.venv/bin/python "$@"
  else python3 "$@"
  fi
}

refuse_bcp() {
  if [[ -e data/bcp || -e data/eval/bcp || -e configs/slices/bcp.json ]] && [[ -d data/bcp || -d data/eval/bcp ]]; then
    echo "BrowseComp-Plus data found on the VM; refusing to touch Google Drive." >&2
    exit 1
  fi
}

install_rclone() {
  command -v rclone >/dev/null && return 0
  local arch; arch=$(uname -m)
  case "$arch" in
    x86_64)  arch=amd64 ;;
    aarch64|arm64) arch=arm64 ;;
    *) echo "unsupported arch for rclone: $arch" >&2; return 1 ;;
  esac
  mkdir -p tools/rclone.tmp tools/rclone
  curl -fsSL --retry 5 -o tools/rclone.tmp/rclone.zip "https://downloads.rclone.org/rclone-current-linux-${arch}.zip"
  python3 -c "import shutil, pathlib, zipfile; z=zipfile.ZipFile('tools/rclone.tmp/rclone.zip'); p=[n for n in z.namelist() if n.endswith('/rclone')][0]; z.extract(p, 'tools/rclone.tmp'); shutil.move('tools/rclone.tmp/'+p, 'tools/rclone/rclone')"
  chmod +x tools/rclone/rclone
  rm -rf tools/rclone.tmp
  tools/rclone/rclone version | head -1
}

ensure_zstd() {
  command -v zstd >/dev/null && return 0
  if command -v apt-get >/dev/null && [[ $(id -u) -eq 0 ]]; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd >/dev/null || true
  fi
}

detect_backend() {
  if [[ -f "${RCLONE_CONFIG:-$HOME/.config/rclone/rclone.conf}" ]]; then
    install_rclone >/dev/null 2>&1 || true
    if command -v rclone >/dev/null && rclone listremotes 2>/dev/null | grep -qx "${DRIVE_REMOTE_NAME}:"; then
      echo "rclone"
      return 0
    fi
  fi
  if [[ -d /content/drive/MyDrive || -d "$(dirname "$DRIVE_MOUNT_DIR")" ]] && [[ "$DRIVE_MOUNT_DIR" != /content/drive/* || -d /content/drive/MyDrive ]]; then
    mkdir -p "$DRIVE_MOUNT_DIR"
    echo "mount"
    return 0
  fi
  echo "none"
}

require_backend() {
  local b; b=$(detect_backend)
  if [[ $b == none ]]; then
    echo "No Google Drive backend configured on this VM." >&2
    echo "Either run 'ops/colab/colab_rl.sh drive-setup' + 'push' on your Mac (headless rclone)," >&2
    echo "or mount Google Drive at /content/drive in the Colab notebook UI." >&2
    return 1
  fi
  echo "$b"
}

RCLONE_FLAGS=(--transfers 8 --checkers 16 --fast-list --contimeout 30s --timeout 300s --retries 5 --low-level-retries 10)

remote_exists() {  # BACKEND RELPATH
  local b=$1 rel=$2
  if [[ $b == rclone ]]; then
    rclone lsf "$DRIVE_REMOTE/$rel" --max-depth 1 2>/dev/null | grep -q .
  else
    [[ -e "$DRIVE_MOUNT_DIR/$rel" ]]
  fi
}

upload_file() {  # BACKEND LOCAL_FILE REL_DEST
  local b=$1 src=$2 rel=$3
  if [[ $b == rclone ]]; then
    rclone copyto "${RCLONE_FLAGS[@]}" "$src" "$DRIVE_REMOTE/$rel"
  else
    mkdir -p "$(dirname "$DRIVE_MOUNT_DIR/$rel")"
    cp -f "$src" "$DRIVE_MOUNT_DIR/$rel.tmp" && mv -f "$DRIVE_MOUNT_DIR/$rel.tmp" "$DRIVE_MOUNT_DIR/$rel"
  fi
}

download_file() {  # BACKEND REL_SRC LOCAL_DEST
  local b=$1 rel=$2 dst=$3
  mkdir -p "$(dirname "$dst")"
  if [[ $b == rclone ]]; then
    rclone copyto "${RCLONE_FLAGS[@]}" "$DRIVE_REMOTE/$rel" "$dst.tmp" && mv -f "$dst.tmp" "$dst"
  else
    [[ -f "$DRIVE_MOUNT_DIR/$rel" ]] && cp -f "$DRIVE_MOUNT_DIR/$rel" "$dst.tmp" && mv -f "$dst.tmp" "$dst"
  fi
}

sync_dir_up() {  # BACKEND LOCAL_DIR REL_DEST [extra exclude globs...]
  local b=$1 src=$2 rel=$3; shift 3
  [[ -d $src ]] || return 0
  if [[ $b == rclone ]]; then
    local ex=(); for g in "$@"; do ex+=(--exclude "$g"); done
    rclone sync "${RCLONE_FLAGS[@]}" ${ex[@]+"${ex[@]}"} "$src/" "$DRIVE_REMOTE/$rel/"
  else
    mkdir -p "$DRIVE_MOUNT_DIR/$rel"
    local ex=()
    for g in "$@"; do
      if [[ $g == */"**" ]]; then ex+=(--exclude "${g%/**}/"); else ex+=(--exclude "$g"); fi
    done
    rsync -rlpt --delete ${ex[@]+"${ex[@]}"} "$src/" "$DRIVE_MOUNT_DIR/$rel/"
  fi
}

copy_dir_down() {  # BACKEND REL_SRC LOCAL_DIR
  local b=$1 rel=$2 dst=$3
  remote_exists "$b" "$rel" || return 0
  mkdir -p "$dst"
  if [[ $b == rclone ]]; then
    rclone copy "${RCLONE_FLAGS[@]}" "$DRIVE_REMOTE/$rel/" "$dst/"
  else
    [[ -d "$DRIVE_MOUNT_DIR/$rel" ]] && rsync -rlpt "$DRIVE_MOUNT_DIR/$rel/" "$dst/"
  fi
}

delete_remote_dir() {  # BACKEND REL_DIR
  local b=$1 rel=$2
  if [[ $b == rclone ]]; then
    rclone purge "$DRIVE_REMOTE/$rel" 2>/dev/null || true
  else
    rm -rf "${DRIVE_MOUNT_DIR:?}/$rel"
  fi
}

pack_tar() {  # ARCHIVE_PATH PATHS...
  local out=$1; shift
  ensure_zstd
  mkdir -p "$(dirname "$out")"
  if command -v zstd >/dev/null; then
    tar -cf - "$@" | zstd -1 -T0 -q -o "$out"
  else
    tar -czf "$out" "$@"
  fi
}

unpack_tar() {  # ARCHIVE_PATH
  local arc=$1
  ensure_zstd
  if [[ $arc == *.zst ]]; then
    zstd -d -q -c "$arc" | tar -xf -
  else
    tar -xzf "$arc"
  fi
}

cache_ext() { ensure_zstd; command -v zstd >/dev/null && echo "tar.zst" || echo "tar.gz"; }

cache_save() {
  refuse_bcp
  local b; b=$(require_backend)
  local ext; ext=$(cache_ext)
  mkdir -p logs/trackb .cache/drive-stage
  echo "[drive-sync] $(date -u +%FT%TZ) cache-save via $b"

  if [[ -f logs/trackb/bootstrap.json ]]; then
    upload_file "$b" logs/trackb/bootstrap.json cache/bootstrap.json
  fi
  if [[ -f models/tsearch-tokenizer.json ]] && ! remote_exists "$b" cache/tsearch-tokenizer.json; then
    upload_file "$b" models/tsearch-tokenizer.json cache/tsearch-tokenizer.json
  fi
  if [[ -x tools/jdk/bin/java ]] && ! remote_exists "$b" "cache/jdk21-linux.$ext"; then
    echo "[drive-sync] packing tools/jdk..."
    pack_tar ".cache/drive-stage/jdk21-linux.$ext" tools/jdk
    upload_file "$b" ".cache/drive-stage/jdk21-linux.$ext" "cache/jdk21-linux.$ext"
    rm -f ".cache/drive-stage/jdk21-linux.$ext"
  fi
  if [[ -d .cache/hf/hub ]] && ! remote_exists "$b" "cache/qwen3-4b-hf.$ext"; then
    echo "[drive-sync] packing .cache/hf (Qwen3-4B weights)..."
    pack_tar ".cache/drive-stage/qwen3-4b-hf.$ext" .cache/hf
    upload_file "$b" ".cache/drive-stage/qwen3-4b-hf.$ext" "cache/qwen3-4b-hf.$ext"
    rm -f ".cache/drive-stage/qwen3-4b-hf.$ext"
  fi
  if [[ -f data/wiki18/identity.json ]] && ! remote_exists "$b" cache/wiki18-identity.json; then
    echo "[drive-sync] packing prepared data/wiki18 (index + registry + titles)..."
    pack_tar ".cache/drive-stage/wiki18-prepared.$ext" data/wiki18/index data/wiki18/registry.tsv data/wiki18/titles.tsv data/wiki18/identity.json
    upload_file "$b" ".cache/drive-stage/wiki18-prepared.$ext" "cache/wiki18-prepared.$ext"
    upload_file "$b" data/wiki18/identity.json cache/wiki18-identity.json
    rm -f ".cache/drive-stage/wiki18-prepared.$ext"
  fi
  rmdir .cache/drive-stage 2>/dev/null || true
  echo "[drive-sync] $(date -u +%FT%TZ) cache-save complete"
}

restore_archive_if_present() {  # BACKEND BASE_NAME
  local b=$1 base=$2
  mkdir -p .cache/drive-stage
  for ext in tar.zst tar.gz; do
    if remote_exists "$b" "cache/$base.$ext"; then
      echo "[drive-sync] downloading and extracting cache/$base.$ext..."
      download_file "$b" "cache/$base.$ext" ".cache/drive-stage/$base.$ext"
      unpack_tar ".cache/drive-stage/$base.$ext"
      rm -f ".cache/drive-stage/$base.$ext"
      return 0
    fi
  done
  return 1
}

cache_restore() {
  refuse_bcp
  local b; b=$(detect_backend)
  [[ $b == none ]] && { echo "[drive-sync] no Drive backend configured; skipping cache-restore"; return 0; }
  echo "[drive-sync] $(date -u +%FT%TZ) cache-restore via $b"

  if [[ ! -f logs/trackb/bootstrap.json ]] && remote_exists "$b" cache/bootstrap.json; then
    download_file "$b" cache/bootstrap.json logs/trackb/bootstrap.json
  fi
  if [[ ! -f models/tsearch-tokenizer.json ]] && remote_exists "$b" cache/tsearch-tokenizer.json; then
    download_file "$b" cache/tsearch-tokenizer.json models/tsearch-tokenizer.json
  fi
  if [[ ! -x tools/jdk/bin/java ]]; then
    restore_archive_if_present "$b" jdk21-linux || true
  fi
  if [[ ! -d .cache/hf/hub ]]; then
    restore_archive_if_present "$b" qwen3-4b-hf || true
  fi
  if [[ ! -f data/wiki18/identity.json ]]; then
    restore_archive_if_present "$b" wiki18-prepared || true
  fi
  rmdir .cache/drive-stage 2>/dev/null || true
  echo "[drive-sync] $(date -u +%FT%TZ) cache-restore complete"
}

acquire_lock() {
  mkdir -p logs/trackb
  for _ in $(seq 120); do
    mkdir logs/trackb/.drive_sync.lock 2>/dev/null && return 0
    sleep 1
  done
  echo "[drive-sync] timed out waiting for logs/trackb/.drive_sync.lock" >&2
  return 1
}

# Emits tab-separated lines: MODEL <tab> RETAIN_STEPS_CSV <tab> ALL_COMPLETED_STEPS_CSV
checkpoint_plan() {
  py - "$KEEP_RECENT_STEPS" <<'PY'
import json, pathlib, sys, yaml

keep_recent = int(sys.argv[1])
root = pathlib.Path("runs/track-b")
cfg = yaml.safe_load(pathlib.Path("configs/trackb.yaml").read_text())
project = cfg["project"]
art_models = root / "art" / project / "models"
if not art_models.exists():
    raise SystemExit(0)

def read_jsonl(p: pathlib.Path):
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out

model_arms: dict[str, list[str]] = {}
fork_deps: dict[str, set[int]] = {}
for name, body in cfg["arms"].items():
    m = body.get("model")
    if m:
        model_arms.setdefault(m, []).append(name)
    fk = body.get("fork_from") or {}
    ws = root / fk.get("arm", "_") / "warmstart.json"
    if fk.get("model") and ws.exists():
        fork_deps.setdefault(fk["model"], set()).add(int(json.loads(ws.read_text())["step"]))
model_arms.setdefault("tb-smoke", ["smoke"])

for mdir in sorted(p for p in art_models.iterdir() if p.is_dir()):
    model = mdir.name
    ckpts_root = mdir / "checkpoints"
    on_disk = sorted(
        int(p.name) for p in (ckpts_root.iterdir() if ckpts_root.exists() else [])
        if p.is_dir() and p.name.isdigit() and any(p.iterdir())
    )
    if not on_disk:
        continue
    completed: set[int] = {0} & set(on_disk)
    protected: set[int] = ({0} & set(on_disk)) | set(fork_deps.get(model, set()))
    for arm in model_arms.get(model, []):
        d = root / arm
        ws = d / "warmstart.json"
        if ws.exists():
            rec = json.loads(ws.read_text())
            s_Set = {int(rec["step"]), int(rec.get("start_step", 0))}
            completed |= s_Set
            protected |= s_Set
        st = d / "status.json"
        if st.exists():
            completed.add(int(json.loads(st.read_text()).get("step", 0)))
        for r in read_jsonl(d / "steps.jsonl"):
            if "step" in r:
                completed.add(int(r["step"]))
        for r in read_jsonl(d / "evals.jsonl"):
            if "step" in r and str(r.get("tag", "")).startswith("step"):
                s = int(r["step"])
                completed.add(s)
                protected.add(s)
        sm = d / "smoke.json"
        if sm.exists():
            srec = json.loads(sm.read_text())
            for k in ("rl", "sft"):
                if "after" in (srec.get(k) or {}):
                    s = int(srec[k]["after"])
                    completed.add(s)
                    protected.add(s)
            if "before" in (srec.get("rl") or {}):
                s = int(srec["rl"]["before"])
                completed.add(s)
                protected.add(s)
    max_done = max(completed) if completed else -1
    safe = [s for s in on_disk if s <= max_done]
    if not safe:
        continue
    retain = sorted((protected & set(safe)) | set(safe[-keep_recent:]))
    print(f"{model}\t{','.join(f'{s:04d}' for s in retain)}\t{','.join(f'{s:04d}' for s in safe)}")
PY
}

remote_checkpoint_dirs() {  # BACKEND REL_CKPTS_DIR
  local b=$1 rel=$2
  remote_exists "$b" "$rel" || return 0
  if [[ $b == rclone ]]; then
    rclone lsf "$DRIVE_REMOTE/$rel" --dirs-only 2>/dev/null | sed 's:/$::' | grep -E '^[0-9]{4}$' || true
  else
    [[ -d "$DRIVE_MOUNT_DIR/$rel" ]] && (cd "$DRIVE_MOUNT_DIR/$rel" && ls -d [0-9][0-9][0-9][0-9] 2>/dev/null) || true
  fi
}

state_save() {
  refuse_bcp
  local b; b=$(detect_backend)
  [[ $b == none ]] && { echo "[drive-sync] no Drive backend configured; skipping state-save"; return 0; }
  (
    acquire_lock
    trap 'rm -rf logs/trackb/.drive_sync.lock' EXIT

    local project; project=$(py -c "import yaml; print(yaml.safe_load(open('configs/trackb.yaml'))['project'])")
    local summary_models="{}"

    if [[ -d runs/track-b ]]; then
      for d in runs/track-b/*/; do
        [[ -d $d ]] || continue
        local name; name=$(basename "$d")
        [[ $name == art || $name == checkpoints ]] && continue
        sync_dir_up "$b" "${d%/}" "state/runs/track-b/$name" "STOP" "*.tmp"
      done
      [[ -f runs/track-b/digests.json ]] && upload_file "$b" runs/track-b/digests.json state/runs/track-b/digests.json
    fi

    local model retain_csv safe_csv
    while IFS=$'\t' read -r model retain_csv safe_csv; do
      [[ -n ${model:-} ]] || continue
      local mroot="runs/track-b/art/$project/models/$model"
      sync_dir_up "$b" "$mroot" "state/$mroot" "checkpoints/**" "logs/**" "trajectories/**" "*.tmp"
      IFS=',' read -r -a retain_steps <<< "$retain_csv"
      for s in "${retain_steps[@]}"; do
        [[ -n $s && -d "$mroot/checkpoints/$s" ]] || continue
        sync_dir_up "$b" "$mroot/checkpoints/$s" "state/$mroot/checkpoints/$s" "*.tmp"
      done
      if [[ $PRUNE_DRIVE_OLD == 1 && ${#retain_steps[@]} -gt 0 ]]; then
        local keep_pat=" $(printf '%s ' "${retain_steps[@]}")"
        local rstep
        while IFS= read -r rstep; do
          [[ -n $rstep ]] || continue
          if [[ $keep_pat != *" $rstep "* ]]; then
            echo "[drive-sync] pruning superseded unevaluated Drive checkpoint $model/$rstep"
            delete_remote_dir "$b" "state/$mroot/checkpoints/$rstep"
          fi
        done < <(remote_checkpoint_dirs "$b" "state/$mroot/checkpoints")
      fi
      summary_models=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d[sys.argv[2]]=sys.argv[3].split(','); print(json.dumps(d))" "$summary_models" "$model" "$retain_csv")
    done < <(checkpoint_plan)

    for r3 in runs/track-b-r3-*; do
      [[ -d $r3 ]] && sync_dir_up "$b" "$r3" "state/$r3" "checkpoints.sqlite*" "*.tmp"
    done

    if [[ -d logs/trackb ]]; then
      sync_dir_up "$b" logs/trackb state/logs/trackb "pids/**" ".pull.lock/**" ".drive_sync.lock/**" "*.tmp" "drive_sync.json"
    fi

    python3 - "$b" "$summary_models" <<'PY' > logs/trackb/drive_sync.json.tmp
import json, sys, time
print(json.dumps({
    "last_save_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "epoch": round(time.time(), 1),
    "backend": sys.argv[1],
    "retained_checkpoints": json.loads(sys.argv[2]),
}, indent=2))
PY
    mv -f logs/trackb/drive_sync.json.tmp logs/trackb/drive_sync.json
    upload_file "$b" logs/trackb/drive_sync.json state/logs/trackb/drive_sync.json
    echo "[drive-sync] $(date -u +%FT%TZ) state-save complete ($b): $summary_models"
  )
}

state_restore() {
  refuse_bcp
  local b; b=$(detect_backend)
  [[ $b == none ]] && { echo "[drive-sync] no Drive backend configured; skipping state-restore"; return 0; }
  echo "[drive-sync] $(date -u +%FT%TZ) state-restore via $b"
  copy_dir_down "$b" state/logs/trackb logs/trackb
  copy_dir_down "$b" state/runs runs
  find runs/track-b -maxdepth 2 -name STOP -delete 2>/dev/null || true
  find runs/track-b -name '*.tmp' -delete 2>/dev/null || true
  echo "[drive-sync] $(date -u +%FT%TZ) state-restore complete"
  if [[ -f logs/trackb/drive_sync.json ]]; then cat logs/trackb/drive_sync.json; fi
}

state_fingerprint() {
  python3 - <<'PY'
import hashlib, pathlib
h = hashlib.sha256()
for pat in ("runs/track-b/*/status.json", "runs/track-b/*/warmstart.json",
            "runs/track-b/*/eval_temperature.json", "runs/track-b/*/filtered_pool.json",
            "runs/track-b/*/steps.jsonl", "runs/track-b/*/pool.jsonl",
            "runs/track-b/*/episodes.jsonl", "runs/track-b/*/candidates.jsonl",
            "runs/track-b/*/evals.jsonl", "runs/track-b/*/clock.json"):
    for p in sorted(pathlib.Path(".").glob(pat)):
        st = p.stat()
        h.update(f"{p}:{st.st_size}:{st.st_mtime_ns}\n".encode())
print(h.hexdigest())
PY
}

watch_loop() {
  local label=${1:-stage}
  trap 'exit 0' TERM INT
  local last_fp="" last_sync=0
  last_fp=$(state_fingerprint 2>/dev/null || echo "")
  last_sync=$(date +%s)
  echo "[drive-sync] watching $label (step-change poll=${WATCH_POLL_S}s, fallback=${SYNC_INTERVAL_S}s)"
  while true; do
    sleep "$WATCH_POLL_S" || break
    local now fp
    now=$(date +%s)
    fp=$(state_fingerprint 2>/dev/null || echo "")
    if [[ $fp != "$last_fp" ]] || (( now - last_sync >= SYNC_INTERVAL_S )); then
      if state_save; then
        last_fp=$(state_fingerprint 2>/dev/null || echo "$fp")
        last_sync=$(date +%s)
      fi
    fi
  done
}

show_status() {
  local b; b=$(detect_backend)
  echo "backend: $b"
  if [[ $b == rclone ]]; then
    echo "remote:  $DRIVE_REMOTE"
    rclone lsf "$DRIVE_REMOTE" --max-depth 2 2>/dev/null || true
  elif [[ $b == mount ]]; then
    echo "mount:   $DRIVE_MOUNT_DIR"
    ls -la "$DRIVE_MOUNT_DIR" "$DRIVE_MOUNT_DIR/cache" "$DRIVE_MOUNT_DIR/state/runs/track-b" 2>/dev/null || true
  fi
  [[ -f logs/trackb/drive_sync.json ]] && { echo "-- local drive_sync.json"; cat logs/trackb/drive_sync.json; }
}

clean_smoke() {
  local b; b=$(detect_backend)
  [[ $b == none ]] && return 0
  local project; project=$(py -c "import yaml; print(yaml.safe_load(open('configs/trackb.yaml'))['project'])")
  delete_remote_dir "$b" "state/runs/track-b/art/$project/models/tb-smoke"
}

cmd=${1:-status}; shift || true
case "$cmd" in
  install-rclone) install_rclone ;;
  status)         show_status ;;
  cache-save)     cache_save ;;
  cache-restore)  cache_restore ;;
  state-save)     state_save ;;
  state-restore)  state_restore ;;
  restore-all)    cache_restore; state_restore ;;
  clean-smoke)    clean_smoke ;;
  watch)          watch_loop "${1:-stage}" ;;
  *) echo "usage: $0 {install-rclone|status|cache-save|cache-restore|state-save|state-restore|restore-all|clean-smoke|watch}" >&2; exit 1 ;;
esac
