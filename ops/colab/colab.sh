#!/usr/bin/env bash
# Colab controller for Track B's llama.cpp rows: the T-Search rows 11-14 and the llama.cpp scores of the 4B
# rows, which need a GPU this Mac can't spare for days. Runs on this Mac (the M5 Pro; any macOS or Linux
# machine with uv works) and never talks to the rented GPU box: Track B's inputs (R0's temperature, warm-start
# steps, the box's base revision, final adapters) arrive from the Air through ops/trackb/import_results.sh.
# Needs Google AI Ultra (or Colab Pro+) for background execution, and the Colab CLI (`setup` installs it).
#
#   colab.sh setup                        Colab CLI (uv tool), an ed25519 key for colab ssh, sign-in, balance
#   colab.sh new                          a GPU VM (default A100 80 GB); refuses another GPU type; starts the hold
#   colab.sh hold                         (re)start the keep-alive cell (ops/colab/hold.py) unless one is beating
#   colab.sh push                         code, configs, opendev, Track B designs and the imported Track B inputs
#                                         (never BCP data, models, tools, venvs or runs)
#   colab.sh bootstrap                    ops/colab/vm/bootstrap.sh on the VM as a stage (~30-45 min per VM)
#   colab.sh rows [--rows 12,14] [--samples 1] [--slice ckpt100] [--dry-run]
#                                         ops/colab/vm/rows.sh as a stage (env R2A_STEP R2B_STEP R2C_STEP ...)
#   colab.sh status                       VM processes, GPU, disk, stage log tail, hold heartbeat, compute units
#   colab.sh logs NAME [N] | follow NAME  a stage (bootstrap, rows) or search, tsearch, policy, coord, gateway
#   colab.sh kill                         SIGTERM the running stage (finished queries are kept)
#   colab.sh pull                         results (runs/track-b-ts-*, runs/track-b-ll-*), VM logs, research records
#   colab.sh restore                      push pulled results to a fresh VM, so rows resume after a reclaim
#   colab.sh autopull on|off              launchd: pull every 15 minutes while this Mac is awake
#   colab.sh stop                         pull, end the hold and release the VM (stops compute-unit use)
#   colab.sh ssh [CMD...]                 a shell (or one command) in /content/AgenticSearch on the VM
#
# Settings (environment): COLAB_SESSION (trackb), COLAB_GPU (A100), COLAB_HIGH_MEM (1 = the 80 GB A100),
# COLAB_REQUIRE_GPU (A100-SXM4-80GB, matched against nvidia-smi's name), COLAB_KEY (~/.ssh/id_ed25519_colab),
# HOLD_IDLE_MIN (60). Runbook: docs/track-b/README.md, section "Colab".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ $ROOT != *" "* ]] || { echo "move the folder to a path without spaces (rsync -e takes one string)" >&2; exit 1; }
SESSION=${COLAB_SESSION:-trackb}
GPU=${COLAB_GPU:-A100}
HIGH_MEM=${COLAB_HIGH_MEM:-1}
REQUIRE_GPU=${COLAB_REQUIRE_GPU:-A100-SXM4-80GB}
KEY=${COLAB_KEY:-$HOME/.ssh/id_ed25519_colab}
HOLD_IDLE_MIN=${HOLD_IDLE_MIN:-60}
DIR=/content/AgenticSearch
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
EVAL=(uv run --project evaluation --frozen sid-eval)
mkdir -p logs/colab

# `colab ssh --proxy-mode` carries ssh over Colab's WebSocket, so plain ssh and rsync reach the VM.
# It creates a CPU VM if the session is gone; bootstrap and rows then refuse for lack of a GPU.
# A runtime takes few concurrent ssh connections (more get HTTP 429), so all commands share one.
SSH_CONFIG="$ROOT/logs/colab/ssh_config"
cat > "$SSH_CONFIG" <<EOF
Host colab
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
SSH=(ssh -F "$SSH_CONFIG" colab)
drop_ssh() { ssh -F "$SSH_CONFIG" -O exit colab 2>/dev/null || true; }
# Basic flags only: macOS ships openrsync; Homebrew rsync works the same way.
RSYNC=(rsync -rlptz -e "ssh -F $SSH_CONFIG")

vm() {  # run a command line in DIR on the VM (arguments are quoted for the remote shell)
  local q; q=$(printf '%q ' "$@")
  "${SSH[@]}" "cd $DIR && $q"
}

need_cli() { [[ -x $COLAB ]] || { echo "Colab CLI missing: ops/colab/colab.sh setup" >&2; exit 1; }; }

hold() {
  local pid; pid=$(cat logs/colab/hold.pid 2>/dev/null || true)
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then echo "hold running here (pid $pid)"; return; fi
  if "${SSH[@]}" "find $DIR/logs/colab/hold.beat -mmin -3 2>/dev/null | grep -q ." 2>/dev/null; then
    echo "hold cell still beating on the VM"; return
  fi
  { echo "MAX_IDLE_MIN = $HOLD_IDLE_MIN"; cat ops/colab/hold.py; } > logs/colab/hold.cell.py
  nohup "$COLAB" exec -s "$SESSION" --timeout 0 -f logs/colab/hold.cell.py >> logs/colab/hold.log 2>&1 < /dev/null &
  echo $! > logs/colab/hold.pid
  echo "hold started (log logs/colab/hold.log; it ends after ${HOLD_IDLE_MIN} min without a stage)"
}

push() {
  local excl=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .mypy_cache
              --exclude .DS_Store --exclude remote.env --exclude bcp.json)
  local top=(contracts services orchestrator evaluation configs ops serving docs Makefile README.md AGENTS.md
             process-compose.yaml .gitignore)
  [[ -f data/eval/opendev/dataset.json ]] || { echo "data/eval/opendev not prepared (make data-trackb)" >&2; exit 1; }
  "${SSH[@]}" "mkdir -p $DIR/data/eval $DIR/research/experiments $DIR/logs/colab"
  local present=(); for p in "${top[@]}"; do [[ -e $p ]] && present+=("$p"); done
  "${RSYNC[@]}" --delete "${excl[@]}" "${present[@]}" "colab:$DIR/"
  "${RSYNC[@]}" --delete data/eval/opendev "colab:$DIR/data/eval/"
  "${RSYNC[@]}" research/hypotheses.yaml "colab:$DIR/research/"
  local designs=(research/experiments/track-b-*.yaml)
  [[ -e ${designs[0]} ]] && "${RSYNC[@]}" "${designs[@]}" "colab:$DIR/research/experiments/"
  # Track B inputs from the Air (ops/trackb/import_results.sh); rows that need a missing one refuse.
  local f
  for f in runs/track-b/r0/eval_temperature.json runs/track-b/r1/warmstart.json runs/track-b/r2c-warm/warmstart.json \
           logs/trackb/bootstrap.json; do
    [[ -f $f ]] || continue
    "${SSH[@]}" "mkdir -p $DIR/$(dirname "$f")"
    "${RSYNC[@]}" "$f" "colab:$DIR/$f"
  done
  if [[ -d runs/track-b/checkpoints ]]; then
    "${SSH[@]}" "mkdir -p $DIR/runs/track-b/checkpoints"
    "${RSYNC[@]}" runs/track-b/checkpoints/ "colab:$DIR/runs/track-b/checkpoints/"
  fi
  vm bash -c 'test ! -e data/bcp && test ! -e data/eval/bcp' \
    || { echo "BrowseComp-Plus data is on the Colab VM; remove it now" >&2; exit 1; }
  echo "pushed to the Colab VM ($SESSION:$DIR)"
}

pull() {
  if ! mkdir logs/colab/.pull.lock 2>/dev/null; then echo "another pull is running (rm -r logs/colab/.pull.lock if not)"; return 0; fi
  trap 'rm -rf logs/colab/.pull.lock' EXIT
  date -u +"[pull] %FT%TZ"
  local dirs d
  dirs=$(vm bash -c 'ls -d runs/track-b-ts-* runs/track-b-ll-* 2>/dev/null || true') \
    || { echo "VM unreachable (reclaimed? new, push, bootstrap, restore)" >&2; return 1; }
  # The SQLite checkpoints only resume half-done queries and may be mid-write; they stay on the VM.
  for d in $dirs; do
    mkdir -p "$d"
    "${RSYNC[@]}" --exclude 'checkpoints.sqlite*' --exclude '*.tmp' "colab:$DIR/$d/" "$d/"
  done
  mkdir -p logs/colab/vm
  "${RSYNC[@]}" --exclude pids "colab:$DIR/logs/colab/" logs/colab/vm/ || true
  "${EVAL[@]}" research record --match 'track-b-ts-*' || echo "T-Search records not rebuilt (see above)" >&2
  "${EVAL[@]}" research record --match 'track-b-ll-*' || echo "llama.cpp records not rebuilt (see above)" >&2
}

restore() {
  local d
  for d in runs/track-b-ts-* runs/track-b-ll-*; do
    [[ -d $d ]] || continue
    "${SSH[@]}" "mkdir -p $DIR/$d"
    "${RSYNC[@]}" --ignore-existing "$d/" "colab:$DIR/$d/"
    echo "restored $d"
  done
}

autopull() {
  local label=com.sid.colab.pull plist="$HOME/Library/LaunchAgents/com.sid.colab.pull.plist"
  case "${1:-}" in
    on)
      sed -e "s|__ROOT__|$ROOT|g" -e "s|__PATH__|$PATH|g" -e "s|__SESSION__|$SESSION|g" ops/colab/com.sid.colab.pull.plist > "$plist"
      launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
      launchctl bootstrap "gui/$(id -u)" "$plist"
      echo "autopull on: every 15 minutes, log logs/colab/autopull.log" ;;
    off)
      launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
      rm -f "$plist"; echo "autopull off" ;;
    *) echo "autopull on|off" >&2; exit 1 ;;
  esac
}

rows_env() {  # settings forwarded to rows.sh when set here
  local v
  for v in R2A_STEP R2B_STEP R2C_STEP TSEARCH_SLOTS QLORA_SLOTS COORD_SLOTS RETRY_FAILED DEADLINE_S COLAB_CONCURRENCY; do
    [[ -n ${!v:-} ]] && printf '%s=%s\n' "$v" "${!v}"
  done
  return 0
}

cmd=${1:-}; shift || true
[[ $cmd == setup || $cmd == autopull || -z $cmd ]] || need_cli
case "$cmd" in
  setup)
    command -v uv >/dev/null || { echo "install uv: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
    uv tool install --upgrade google-colab-cli
    COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
    "$COLAB" version
    [[ -f $KEY ]] || ssh-keygen -t ed25519 -N "" -f "$KEY" -C "colab-$SESSION"   # colab ssh accepts ed25519/ECDSA only
    # First use prints a Google sign-in URL and waits for the pasted code; the token stays in the keychain.
    "$COLAB" usage
    uv sync --project evaluation --frozen >/dev/null && echo "controller ready (sid-eval for research records)" ;;
  new)
    flags=(--gpu "$GPU"); [[ $HIGH_MEM == 1 ]] && flags+=(--high-mem)
    drop_ssh
    "$COLAB" new -s "$SESSION" "${flags[@]}"
    name=$("${SSH[@]}" nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)
    if [[ $name != *"$REQUIRE_GPU"* ]]; then
      "$COLAB" stop -s "$SESSION" || true
      echo "got '${name:-no GPU}', not $REQUIRE_GPU (Colab guarantees no GPU type); VM released. Retry later." >&2; exit 1
    fi
    echo "VM $SESSION: $name"
    hold ;;
  hold) hold ;;
  push) push ;;
  bootstrap)
    vm env "QWEN_REV=${QWEN_REV:-}" "TSEARCH=${TSEARCH:-1}" ops/colab/vm/run.sh stage bootstrap ops/colab/vm/bootstrap.sh
    echo "follow: ops/colab/colab.sh follow bootstrap" ;;
  rows)
    settings=(); while IFS= read -r kv; do settings+=("$kv"); done < <(rows_env)
    if [[ " $* " == *" --dry-run "* ]]; then
      vm env ${settings[@]+"${settings[@]}"} ops/colab/vm/rows.sh "$@"
    else
      vm env ${settings[@]+"${settings[@]}"} ops/colab/vm/run.sh stage rows ops/colab/vm/rows.sh "$@"
      echo "follow: ops/colab/colab.sh follow rows"
    fi ;;
  status)
    vm ops/colab/vm/run.sh status || echo "VM unreachable (reclaimed? new, push, bootstrap, restore)"
    vm cat logs/colab/hold.beat 2>/dev/null || echo "no hold heartbeat on the VM"
    "$COLAB" usage || true ;;
  logs) vm ops/colab/vm/run.sh logs "${1:?name}" "${2:-60}" ;;
  follow) ssh -t -F "$SSH_CONFIG" colab "tail -n 40 -F $DIR/logs/colab/${1:?name}.log" ;;
  kill) vm ops/colab/vm/run.sh kill ;;
  pull) pull ;;
  restore) restore ;;
  autopull) autopull "$@" ;;
  stop)
    pull || echo "pull failed; results still on the VM may be lost" >&2
    vm bash -c 'mkdir -p logs/colab && touch logs/colab/release' 2>/dev/null || true
    drop_ssh
    "$COLAB" stop -s "$SESSION"
    pid=$(cat logs/colab/hold.pid 2>/dev/null || true); [[ -n $pid ]] && kill "$pid" 2>/dev/null || true
    rm -f logs/colab/hold.pid; echo "VM $SESSION released" ;;
  ssh) if (( $# )); then vm "$@"; else ssh -t -F "$SSH_CONFIG" colab "cd $DIR && exec bash -l"; fi ;;
  *) sed -n '2,29p' "$0"; exit 1 ;;
esac
