#!/usr/bin/env bash
# MacBook Air controller for running Track B RL (Phase 1: R0 -> R1 -> R2a, and optional R2b/R2c/R3)
# on Google Colab GPU sessions with Google Drive checkpointing + bootstrap caching.
#
# Everything runs on the Colab VM's fast local SSD (/content/AgenticSearch) and syncs step-safely
# to Google Drive (`ops/colab/vm/drive_sync.sh`), plus verified pulls to this Mac (`pull`).
# Never sends BrowseComp-Plus data, GGUF models, tools/, venvs or local runs/ to Colab.
#
#   colab_rl.sh setup                         Colab CLI, ~/.ssh/id_ed25519_colab, Colab sign-in, Air venvs
#   colab_rl.sh drive-setup                   one-time headless Google Drive OAuth -> ops/colab/rclone.conf (git-ignored)
#   colab_rl.sh new                           provision A100 VM (80 GB preferred, 40 GB accepted), start hold cell
#   colab_rl.sh hold                          (re)start keep-alive cell (ops/colab/hold.py)
#   colab_rl.sh push                          push code, open datasets (opendev + opentrain), Track B designs, rclone.conf
#   colab_rl.sh bootstrap                     restore Drive cache+state -> ops/trackb/gpu/bootstrap.sh -> save Drive cache
#   colab_rl.sh up | down                     search-svc + gateway | stop all VM processes
#   colab_rl.sh smoke                         sid-train smoke --clean (with Drive sync)
#   colab_rl.sh smoke-resume-test             smoke -> save to Drive -> wipe local -> restore from Drive -> verify -> clean
#   colab_rl.sh r0                            R0: pool filter, checks, temperature sweep, reference rows
#   colab_rl.sh warmstart ARM                 r1 | r2c-warm
#   colab_rl.sh rl ARM [--auto-stop] [--max-steps N]   r2a | r2b | r2c (e.g. --max-steps 100 per ~18h session)
#   colab_rl.sh eval ARM STEP [args...]       extra checkpoint evaluation
#   colab_rl.sh r3 [--rows 1,6] [--samples 3] final evaluation (env R2A_STEP R2B_STEP R2C_STEP)
#   colab_rl.sh stop ARM | kill               graceful stop after current RL step (+ Drive sync) | SIGTERM (+ Drive sync)
#   colab_rl.sh sync-save | sync-restore      manual on-demand Drive state backup or restore
#   colab_rl.sh drive-status                  show Drive backend, cached archives and backed-up checkpoint steps
#   colab_rl.sh status                        VM processes, GPU, disk, sid-train status, Drive sync, hold beat, CU balance
#   colab_rl.sh logs NAME [N] | follow NAME   stage label (bootstrap, smoke, r0, r1, r2a, ...) or search, gateway, vllm
#   colab_rl.sh pull                          pull results + checkpoints to Air, sha256-verify, rebuild research records
#   colab_rl.sh prune ARM [--drop-unevaluated] [--apply]   prune VM checkpoints the Air verified
#   colab_rl.sh autopull on|off               launchd: `pull` every 30 min while this Mac is awake
#   colab_rl.sh release                       sync-save to Drive, pull to Air, stop services and release VM (0 CU burn)
#   colab_rl.sh ssh [CMD...]                  shell or command in /content/AgenticSearch on the VM
#
# Settings (env): COLAB_SESSION (trackb-rl), COLAB_GPU (A100), COLAB_HIGH_MEM (1; set 0 for 40 GB),
# COLAB_REQUIRE_GPU (A100), HOLD_IDLE_MIN (45), DRIVE_REMOTE (gdrive:AgenticSearch-TrackB).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ $ROOT != *" "* ]] || { echo "move the folder to a path without spaces (rsync -e takes one string)" >&2; exit 1; }

export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
SESSION=${COLAB_SESSION:-trackb-rl}
GPU=${COLAB_GPU:-A100}
HIGH_MEM=${COLAB_HIGH_MEM:-1}
REQUIRE_GPU=${COLAB_REQUIRE_GPU:-A100}
KEY=${COLAB_KEY:-$HOME/.ssh/id_ed25519_colab}
HOLD_IDLE_MIN=${HOLD_IDLE_MIN:-25}
DRIVE_REMOTE=${DRIVE_REMOTE:-gdrive:AgenticSearch-TrackB}
DRIVE_MOUNT_DIR=${DRIVE_MOUNT_DIR:-/content/drive/MyDrive/AgenticSearch-TrackB}
RCLONE_CONF=ops/colab/rclone.conf
DIR=/content/AgenticSearch
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
TRAIN=(uv run --project training --frozen sid-train)
EVAL=(uv run --project evaluation --frozen sid-eval)
TB_ARMS=(r1 r2a r2b r2c-warm r2c r2s)
mkdir -p logs/colab-rl

SSH_CONFIG="$ROOT/logs/colab-rl/ssh_config"
cat > "$SSH_CONFIG" <<EOF
Host colab-rl
  User root
  ProxyCommand $COLAB ssh --proxy-mode -s $SESSION -i $KEY
  IdentityFile $KEY
  IdentitiesOnly yes
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  LogLevel ERROR
  ServerAliveInterval 30
  ServerAliveCountMax 6
  ControlMaster auto
  ControlPath $HOME/.ssh/cm-colab-$SESSION
  ControlPersist 120
EOF
SSH=(ssh -F "$SSH_CONFIG" colab-rl)
drop_ssh() { ssh -F "$SSH_CONFIG" -O exit colab-rl 2>/dev/null || true; }
RSYNC=(rsync -rlptz -e "ssh -F $SSH_CONFIG")

vm() {
  local q; q=$(printf '%q ' "$@")
  "${SSH[@]}" "cd $DIR && DRIVE_REMOTE=$(printf '%q' "$DRIVE_REMOTE") DRIVE_MOUNT_DIR=$(printf '%q' "$DRIVE_MOUNT_DIR") $q"
}

run_sh() {
  vm env TB_STAGE_WRAPPER=ops/colab/vm/stage_with_sync.sh ops/trackb/gpu/run.sh "$@"
}

detach_tb() {  # NAME CMD...: background VM command tracked under logs/trackb/pids/stage.* so hold.py sees it
  local name=$1; shift
  local q; q=$(printf '%q ' "$@")
  "${SSH[@]}" "cd $DIR && mkdir -p logs/trackb/pids && \
    if [[ -f logs/trackb/pids/stage.pid ]] && kill -0 \$(cat logs/trackb/pids/stage.pid) 2>/dev/null; then \
      echo 'a stage is already running: '\$(cat logs/trackb/pids/stage.label) >&2; exit 1; \
    fi && \
    echo $(printf '%q' "$name") > logs/trackb/pids/stage.label && rm -f logs/trackb/pids/stage.exit && \
    { setsid nohup bash -c $(printf '%q' "DRIVE_REMOTE=$(printf '%q' "$DRIVE_REMOTE") DRIVE_MOUNT_DIR=$(printf '%q' "$DRIVE_MOUNT_DIR") $q; rc=\$?; echo \$rc > logs/trackb/pids/stage.exit; exit \$rc") >> logs/trackb/$name.log 2>&1 < /dev/null & \
      echo \$! > logs/trackb/pids/stage.pid; } && echo started $name '(log logs/trackb/$name.log)'"
}

need_cli() { [[ -x $COLAB ]] || { echo "Colab CLI missing: run 'ops/colab/colab_rl.sh setup'" >&2; exit 1; }; }

ensure_mac_rclone() {
  command -v rclone >/dev/null && return 0
  local arch; arch=$(uname -m)
  case "$arch" in
    arm64|aarch64) arch=arm64 ;;
    x86_64)        arch=amd64 ;;
    *) echo "install rclone manually (brew install rclone)" >&2; exit 1 ;;
  esac
  mkdir -p "$HOME/.local/bin" /tmp/rclone-mac
  curl -fsSL -o /tmp/rclone-mac/rclone.zip "https://downloads.rclone.org/rclone-current-osx-${arch}.zip"
  python3 -c "import shutil, zipfile; z=zipfile.ZipFile('/tmp/rclone-mac/rclone.zip'); p=[n for n in z.namelist() if n.endswith('/rclone')][0]; z.extract(p, '/tmp/rclone-mac'); shutil.move('/tmp/rclone-mac/'+p, '$HOME/.local/bin/rclone')"
  chmod +x "$HOME/.local/bin/rclone"
  rm -rf /tmp/rclone-mac
}

hold() {
  local pid; pid=$(cat logs/colab-rl/hold.pid 2>/dev/null || true)
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then echo "hold running here (pid $pid)"; return; fi
  if "${SSH[@]}" "find $DIR/logs/colab/hold.beat -mmin -3 2>/dev/null | grep -q ." 2>/dev/null; then
    echo "hold cell still beating on the VM"; return
  fi
  { echo "MAX_IDLE_MIN = $HOLD_IDLE_MIN"; cat ops/colab/hold.py; } > logs/colab-rl/hold.cell.py
  nohup "$COLAB" exec -s "$SESSION" --timeout 0 -f logs/colab-rl/hold.cell.py >> logs/colab-rl/hold.log 2>&1 < /dev/null &
  echo $! > logs/colab-rl/hold.pid
  echo "hold started (log logs/colab-rl/hold.log; releases VM after ${HOLD_IDLE_MIN} min with no stage)"
}

push() {
  local excl=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .mypy_cache
              --exclude .DS_Store --exclude remote.env --exclude rclone.conf --exclude bcp.json)
  local top=(contracts services orchestrator evaluation training configs ops docs Makefile README.md AGENTS.md
             process-compose.yaml .gitignore)
  for d in data/eval/opendev data/eval/opentrain; do
    [[ -f $d/dataset.json ]] || { echo "$d not prepared on this folder (make data-trackb on the M5 Pro, or section 3 fallback)" >&2; exit 1; }
  done
  "${SSH[@]}" "mkdir -p $DIR/data/eval $DIR/research/experiments $DIR/logs/colab $DIR/logs/trackb"
  local present=(); for p in "${top[@]}"; do [[ -e $p ]] && present+=("$p"); done
  "${RSYNC[@]}" --delete "${excl[@]}" "${present[@]}" "colab-rl:$DIR/"
  "${RSYNC[@]}" --delete data/eval/opendev data/eval/opentrain "colab-rl:$DIR/data/eval/"
  "${RSYNC[@]}" research/hypotheses.yaml "colab-rl:$DIR/research/"
  local designs=(research/experiments/track-b-*.yaml)
  [[ -e ${designs[0]} ]] && "${RSYNC[@]}" "${designs[@]}" "colab-rl:$DIR/research/experiments/"
  if [[ -f $RCLONE_CONF ]]; then
    "${SSH[@]}" "mkdir -p /root/.config/rclone && chmod 700 /root/.config/rclone"
    "${RSYNC[@]}" "$RCLONE_CONF" "colab-rl:/root/.config/rclone/rclone.conf"
    "${SSH[@]}" "chmod 600 /root/.config/rclone/rclone.conf"
    echo "installed rclone config on VM (/root/.config/rclone/rclone.conf)"
  fi
  vm bash -c 'test ! -e data/bcp && test ! -e data/eval/bcp && ! ls models/*.gguf >/dev/null 2>&1' \
    || { echo "BrowseComp-Plus data or GGUF models are on the Colab VM; remove them now" >&2; exit 1; }
  echo "pushed to Colab VM ($SESSION:$DIR)"
}

pull() {
  mkdir -p runs/track-b logs/trackb
  if ! mkdir logs/colab-rl/.pull.lock 2>/dev/null; then echo "another pull is running (rm -r logs/colab-rl/.pull.lock if not)"; return 0; fi
  trap 'rm -rf logs/colab-rl/.pull.lock' EXIT
  date -u +"[pull] %FT%TZ"
  "${RSYNC[@]}" --exclude art --exclude checkpoints --exclude candidates.jsonl --exclude verified.json \
    --exclude manifest.json --exclude '*.tmp' "colab-rl:$DIR/runs/track-b/" runs/track-b/ \
    || { echo "VM unreachable (reclaimed? new, push, bootstrap, then pull)" >&2; return 1; }
  "${RSYNC[@]}" --exclude pids --exclude '.drive_sync.lock' "colab-rl:$DIR/logs/trackb/" logs/trackb/ || true
  local r3; r3=$(vm bash -c 'ls -d runs/track-b-r3-* 2>/dev/null || true')
  for d in $r3; do mkdir -p "$d"; "${RSYNC[@]}" "colab-rl:$DIR/$d/" "$d/"; done
  for arm in "${TB_ARMS[@]}"; do
    [[ -f runs/track-b/$arm/config.json ]] || continue
    vm training/.venv/bin/sid-train manifest --arm "$arm" > "runs/track-b/$arm/manifest.json.tmp"
    mv "runs/track-b/$arm/manifest.json.tmp" "runs/track-b/$arm/manifest.json"
    local model; model=$(uv run --project training --frozen python -c \
      "import json,sys; print(json.load(open(sys.argv[1]))['model'])" "runs/track-b/$arm/manifest.json")
    local steps; steps=$("${TRAIN[@]}" pull-plan --arm "$arm")
    for s in $steps; do
      local step; step=$(printf '%04d' "$s")
      mkdir -p "runs/track-b/checkpoints/$model/$step"
      "${RSYNC[@]}" --delete "colab-rl:$DIR/runs/track-b/art/sid-track-b/models/$model/checkpoints/$step/" \
        "runs/track-b/checkpoints/$model/$step/"
    done
    if ! "${TRAIN[@]}" verify --arm "$arm"; then echo "$arm: digest mismatch; re-run pull" >&2; fi
    "${RSYNC[@]}" "runs/track-b/$arm/verified.json" "colab-rl:$DIR/runs/track-b/$arm/verified.json"
  done
  "${EVAL[@]}" research record --match 'track-b-*' || echo "research records not rebuilt (see above)" >&2
  python3 ops/colab/render_dashboard.py 2>/dev/null || true
  du -sh runs/track-b/checkpoints 2>/dev/null || true
}

autopull() {
  local label=com.sid.colab.rl.pull plist="$HOME/Library/LaunchAgents/com.sid.colab.rl.pull.plist"
  case "${1:-}" in
    on)
      sed -e "s|__ROOT__|$ROOT|g" -e "s|__PATH__|$PATH|g" -e "s|__SESSION__|$SESSION|g" \
        ops/colab/com.sid.colab.rl.pull.plist > "$plist"
      launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
      launchctl bootstrap "gui/$(id -u)" "$plist"
      echo "autopull on: every 10 minutes, log logs/colab-rl/autopull.log" ;;
    off)
      launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
      rm -f "$plist"; echo "autopull off" ;;
    *) echo "autopull on|off" >&2; exit 1 ;;
  esac
}

cmd=${1:-}; shift || true
[[ $cmd == setup || $cmd == drive-setup || $cmd == autopull || $cmd == pull-drive || -z $cmd ]] || need_cli
case "$cmd" in
  setup)
    command -v uv >/dev/null || { echo "install uv: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
    uv tool install --upgrade google-colab-cli
    COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
    "$COLAB" version
    [[ -f $KEY ]] || ssh-keygen -t ed25519 -N "" -f "$KEY" -C "colab-$SESSION"
    "$COLAB" usage
    uv sync --project evaluation --frozen >/dev/null
    uv sync --project training --frozen >/dev/null
    "${TRAIN[@]}" --help >/dev/null && echo "Air Colab-RL controller ready (colab CLI, sid-train, sid-eval)" ;;
  drive-setup)
    ensure_mac_rclone
    local_remote=${DRIVE_REMOTE%%:*}
    echo "Configuring headless Google Drive rclone remote '$local_remote' -> $RCLONE_CONF (git-ignored)..."
    rclone config create "$local_remote" drive scope=drive --config "$RCLONE_CONF"
    chmod 600 "$RCLONE_CONF"
    rclone lsd "$DRIVE_REMOTE" --config "$RCLONE_CONF" 2>/dev/null || rclone mkdir "$DRIVE_REMOTE" --config "$RCLONE_CONF"
    echo "Google Drive ready at $DRIVE_REMOTE (saved to $RCLONE_CONF; 'colab_rl.sh push' installs it on the VM)" ;;
  new)
    flags=(--gpu "$GPU"); [[ $HIGH_MEM == 1 ]] && flags+=(--high-mem)
    drop_ssh
    "$COLAB" new -s "$SESSION" "${flags[@]}"
    name=$("${SSH[@]}" nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)
    if [[ $name != *"$REQUIRE_GPU"* ]]; then
      "$COLAB" stop -s "$SESSION" || true
      echo "got '${name:-no GPU}', not $REQUIRE_GPU; VM released. Retry (or set COLAB_HIGH_MEM=0 for 40 GB A100)." >&2
      exit 1
    fi
    echo "VM $SESSION: $name"
    hold ;;
  hold) hold ;;
  push) push ;;
  bootstrap)
    detach_tb bootstrap bash -c 'ops/colab/vm/drive_sync.sh install-rclone || true; ops/colab/vm/drive_sync.sh restore-all; ops/trackb/gpu/bootstrap.sh && ops/colab/vm/drive_sync.sh cache-save && ops/colab/vm/drive_sync.sh state-save'
    echo "follow: ops/colab/colab_rl.sh follow bootstrap" ;;
  up) run_sh up ;;
  down) run_sh down ;;
  smoke) run_sh stage smoke smoke --clean ;;
  smoke-resume-test)
    detach_tb smoke-resume bash -c '
      set -euo pipefail
      ROOT="$PWD"
      source ops/trackb/gpu/box.env
      "$SID_TRAIN" smoke
      ops/colab/vm/drive_sync.sh state-save
      before=$(python3 -c "import json; s=json.load(open(\"runs/track-b/smoke/smoke.json\")); print(s[\"ok\"], s[\"sft\"][\"after\"])")
      rm -rf runs/track-b/smoke runs/track-b/art/sid-track-b/models/tb-smoke
      ops/colab/vm/drive_sync.sh state-restore
      after=$(python3 -c "import json, pathlib; s=json.load(open(\"runs/track-b/smoke/smoke.json\")); step=s[\"sft\"][\"after\"]; ck=pathlib.Path(f\"runs/track-b/art/sid-track-b/models/tb-smoke/checkpoints/{step:04d}\"); assert ck.is_dir() and any(ck.iterdir()), f\"missing restored {ck}\"; print(s[\"ok\"], step)")
      [[ "$before" == "$after" && "$after" == True* ]] || { echo "mismatch: before=$before after=$after" >&2; exit 1; }
      rm -rf runs/track-b/art/sid-track-b/models/tb-smoke
      ops/colab/vm/drive_sync.sh clean-smoke
      echo "SMOKE + DRIVE WIPE/RESTORE VERIFIED ($after)"
    '
    echo "follow: ops/colab/colab_rl.sh follow smoke-resume" ;;
  r0) run_sh stage r0 r0 ;;
  warmstart) arm=${1:?arm}; run_sh stage "$arm" warmstart --arm "$arm" ;;
  rl) arm=${1:?arm}; shift; run_sh stage "$arm" rl --arm "$arm" "$@" ;;
  eval) arm=${1:?arm}; step=${2:?step}; shift 2; run_sh stage "eval-$arm-$step" eval --arm "$arm" --step "$step" "$@" ;;
  r3)
    detach_tb r3 bash -c "R2A_STEP=${R2A_STEP:-} R2B_STEP=${R2B_STEP:-} R2C_STEP=${R2C_STEP:-} ops/trackb/gpu/r3.sh $(printf '%q ' "$@") && ops/colab/vm/drive_sync.sh state-save"
    echo "follow: ops/colab/colab_rl.sh follow r3" ;;
  stop) run_sh stop "${1:?arm}" ;;
  kill) run_sh kill ;;
  sync-save) vm ops/colab/vm/drive_sync.sh state-save ;;
  sync-restore) vm ops/colab/vm/drive_sync.sh state-restore ;;
  drive-status) vm ops/colab/vm/drive_sync.sh status ;;
  status)
    vm ops/trackb/gpu/status.sh || echo "VM unreachable (reclaimed? new, push, bootstrap)"
    echo; echo "== Colab hold & credits"
    vm cat logs/colab/hold.beat 2>/dev/null || echo "no hold heartbeat on the VM"
    "$COLAB" usage || true ;;
  logs) run_sh logs "${1:?name}" "${2:-60}" ;;
  follow) ssh -t -F "$SSH_CONFIG" colab-rl "tail -n 40 -F $DIR/logs/trackb/${1:?name}.log" ;;
  pull) pull ;;
  prune) arm=${1:?arm}; shift; vm training/.venv/bin/sid-train prune --arm "$arm" "$@" ;;
  autopull) autopull "$@" ;;
  session-r0)
    detach_tb session-r0 bash -c '
      set -euo pipefail
      ROOT="$PWD"
      source ops/trackb/gpu/box.env
      if [[ ! -f logs/trackb/bootstrap.json ]]; then
        ops/colab/vm/drive_sync.sh install-rclone || true
        ops/colab/vm/drive_sync.sh restore-all
        ops/trackb/gpu/bootstrap.sh
        ops/colab/vm/drive_sync.sh cache-save
        ops/colab/vm/drive_sync.sh state-save
      fi
      ops/trackb/gpu/run.sh up
      if [[ ! -s runs/track-b/r0/pool.jsonl ]]; then
        echo "[session-r0] running smoke + Drive wipe/restore verification..."
        "$SID_TRAIN" smoke
        ops/colab/vm/drive_sync.sh state-save
        before=$(python3 -c "import json; s=json.load(open(\"runs/track-b/smoke/smoke.json\")); print(s[\"ok\"], s[\"sft\"][\"after\"])")
        rm -rf runs/track-b/smoke runs/track-b/art/sid-track-b/models/tb-smoke
        ops/colab/vm/drive_sync.sh state-restore
        after=$(python3 -c "import json, pathlib; s=json.load(open(\"runs/track-b/smoke/smoke.json\")); step=s[\"sft\"][\"after\"]; ck=pathlib.Path(f\"runs/track-b/art/sid-track-b/models/tb-smoke/checkpoints/{step:04d}\"); assert ck.is_dir() and any(ck.iterdir()), f\"missing restored {ck}\"; print(s[\"ok\"], step)")
        [[ "$before" == "$after" && "$after" == True* ]] || { echo "mismatch: before=$before after=$after" >&2; exit 1; }
        rm -rf runs/track-b/art/sid-track-b/models/tb-smoke
        ops/colab/vm/drive_sync.sh clean-smoke
        echo "[session-r0] SMOKE + DRIVE WIPE/RESTORE VERIFIED ($after)"
      else
        echo "[session-r0] resuming R0 from restored pool.jsonl ($(wc -l < runs/track-b/r0/pool.jsonl) questions already done)"
      fi
      ops/colab/vm/stage_with_sync.sh r0 "$SID_TRAIN" r0
      ops/trackb/gpu/run.sh down || true
      echo "[session-r0] R0 COMPLETE AND SYNCED TO GOOGLE DRIVE"
    '
    echo "follow: ops/colab/colab_rl.sh follow session-r0" ;;
  session-r2a)
    max_steps=${1:-200}
    detach_tb session-r2a bash -c "
      set -euo pipefail
      ROOT=\"\$PWD\"
      source ops/trackb/gpu/box.env
      ops/colab/vm/drive_sync.sh install-rclone || true
      ops/colab/vm/drive_sync.sh restore-all
      if [[ ! -x training/.venv/bin/sid-train ]] || ! training/.venv/bin/python -c 'import art, torch; assert torch.cuda.is_available()' 2>/dev/null; then
        ops/trackb/gpu/bootstrap.sh
      fi
      ops/trackb/gpu/run.sh up
      ops/colab/vm/stage_with_sync.sh r2a \"\$SID_TRAIN\" rl --arm r2a --max-steps $max_steps
      echo \"[session-r2a] R2A BLOCK COMPLETE AND SYNCED TO GOOGLE DRIVE\"
    "
    echo "follow: ops/colab/colab_rl.sh follow session-r2a" ;;
  pull-drive)
    ensure_mac_rclone
    mkdir -p runs/track-b logs/trackb
    rclone copy "$DRIVE_REMOTE/state/runs/track-b/" runs/track-b/ --exclude "art/**" --exclude "candidates.jsonl" --config "$RCLONE_CONF"
    rclone copy "$DRIVE_REMOTE/state/logs/trackb/" logs/trackb/ --config "$RCLONE_CONF" || true
    "${EVAL[@]}" research record --match 'track-b-*' || true
    echo "pulled Track B state from Google Drive ($DRIVE_REMOTE)" ;;
  release)
    vm ops/colab/vm/drive_sync.sh state-save || echo "warning: Drive state-save failed before release" >&2
    pull || echo "warning: Air pull failed before release" >&2
    run_sh down 2>/dev/null || true
    vm bash -c 'mkdir -p logs/colab && touch logs/colab/release' 2>/dev/null || true
    drop_ssh
    "$COLAB" stop -s "$SESSION"
    pid=$(cat logs/colab-rl/hold.pid 2>/dev/null || true); [[ -n $pid ]] && kill "$pid" 2>/dev/null || true
    rm -f logs/colab-rl/hold.pid
    echo "VM $SESSION synced, pulled and released (0 CU burn)" ;;
  ssh) if (( $# )); then vm "$@"; else ssh -t -F "$SSH_CONFIG" colab-rl "cd $DIR && exec bash -l"; fi ;;
  *) sed -n '2,35p' "$0"; exit 1 ;;
esac
