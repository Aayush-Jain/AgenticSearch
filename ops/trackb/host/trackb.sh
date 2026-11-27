#!/usr/bin/env bash
# Local SSH controller for Track B on a remote Linux GPU host. Runs no model locally: it pushes code,
# starts and stops stages on the GPU host over SSH, pulls results and checkpoints, verifies copies and
# rebuilds research records. Every remote process runs detached (setsid), surviving SSH disconnects.
# Settings: ops/trackb/host/remote.env (copy remote.env.example). Runbook: docs/track-b/README.md.
#
#   trackb.sh host-setup                uv environments for sid-train (no ART) and sid-eval locally
#   trackb.sh ping                      ssh works, GPU visible, disk free
#   trackb.sh push                      code, configs, open datasets and Track B designs (never BCP,
#                                       models, tools, venvs, runs or remote.env)
#   trackb.sh bootstrap                 ops/trackb/gpu/bootstrap.sh on the GPU host, in the background
#   trackb.sh up | down                 search-svc + gateway | everything
#   trackb.sh smoke                     sid-train smoke --clean (first GPU run; ~15 min)
#   trackb.sh r0                        R0: pool filter, checks, temperature sweep, reference rows
#   trackb.sh warmstart ARM             r1 | r2c-warm
#   trackb.sh rl ARM [--auto-stop] [--max-steps N]     r2a | r2b | r2c | r2s
#   trackb.sh eval ARM STEP [sid-train eval args]      an extra evaluation of a stored step
#   trackb.sh r3 [--rows 1,6] [--samples 3]            final evaluation (env R2A_STEP R2B_STEP R2C_STEP)
#   trackb.sh stop ARM | kill           graceful stop after the current RL step | SIGTERM the stage now
#   trackb.sh status                    processes, GPU, disk, every arm's progress
#   trackb.sh logs NAME [N] | follow NAME     a stage label, search, gateway, vllm, bootstrap, r3
#   trackb.sh pull                      results, checkpoints (sha256-verified), research records
#   trackb.sh prune ARM [--drop-unevaluated] [--apply]  delete remote checkpoints verified locally
#   trackb.sh push-checkpoint MODEL STEP                restore a pruned step to the GPU host (R3)
#   trackb.sh autopull on|off           launchd: `pull` every 30 minutes
#   trackb.sh ssh [CMD...]              a shell (or one command) in TB_DIR on the GPU host
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
ENV_FILE=ops/trackb/host/remote.env
[[ -f $ENV_FILE ]] || { echo "copy ops/trackb/host/remote.env.example to $ENV_FILE and fill it in" >&2; exit 1; }
# shellcheck source=/dev/null
source "$ENV_FILE"
: "${TB_HOST:?}" "${TB_DIR:?}"
TB_PORT=${TB_PORT:-22}
TB_KEY=${TB_KEY:-$HOME/.ssh/id_ed25519}

SSH_OPTS=(-p "$TB_PORT" -i "$TB_KEY" -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o StrictHostKeyChecking=accept-new)
RSYNC_SSH="ssh -p $TB_PORT -i $TB_KEY -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new"
# Basic flags only: macOS ships openrsync; Homebrew rsync works the same way.
RSYNC=(rsync -rlptz -e "$RSYNC_SSH")
REMOTE="$TB_HOST:$TB_DIR"
TRAIN=(uv run --project training --frozen sid-train)
EVAL=(uv run --project evaluation --frozen sid-eval)
TB_ARMS=(r1 r2a r2b r2c-warm r2c r2s)  # arms with LoRA checkpoints (configs/trackb.yaml)

box() {  # run a command line in TB_DIR on the box (arguments are quoted for the remote shell)
  local q; q=$(printf '%q ' "$@")
  ssh "${SSH_OPTS[@]}" "$TB_HOST" "cd $(printf '%q' "$TB_DIR") && $q"
}

run_sh() { box ops/trackb/gpu/run.sh "$@"; }

push() {
  local excl=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .mypy_cache
              --exclude .DS_Store --exclude remote.env --exclude bcp.json)
  local top=(contracts services orchestrator evaluation training configs ops docs Makefile README.md process-compose.yaml .gitignore)
  for d in data/eval/opendev data/eval/opentrain; do
    [[ -f $d/dataset.json ]] || { echo "$d not prepared (run make data-trackb first)" >&2; exit 1; }
  done
  box mkdir -p data/eval research/experiments logs/trackb
  local present=(); for p in "${top[@]}"; do [[ -e $p ]] && present+=("$p"); done
  "${RSYNC[@]}" --delete "${excl[@]}" "${present[@]}" "$REMOTE/"
  "${RSYNC[@]}" --delete data/eval/opendev data/eval/opentrain "$REMOTE/data/eval/"
  "${RSYNC[@]}" research/hypotheses.yaml "$REMOTE/research/"
  local designs=(research/experiments/track-b-*.yaml)
  [[ -e ${designs[0]} ]] && "${RSYNC[@]}" "${designs[@]}" "$REMOTE/research/experiments/"
  box bash -c 'test ! -e data/bcp && test ! -e data/eval/bcp && ! ls models/*.gguf >/dev/null 2>&1' \
    || { echo "BrowseComp-Plus data or GGUF models are on the box; remove them now" >&2; exit 1; }
  echo "pushed to $REMOTE"
}

detach() {  # NAME CMD...: a box command that outlives the ssh session, logged to logs/trackb/NAME.log
  local name=$1; shift
  local q; q=$(printf '%q ' "$@")
  ssh "${SSH_OPTS[@]}" "$TB_HOST" "cd $(printf '%q' "$TB_DIR") && mkdir -p logs/trackb && \
    setsid nohup bash -c $(printf '%q' "$q") >> logs/trackb/$name.log 2>&1 < /dev/null & echo started $name"
}

pull() {
  mkdir -p runs/track-b logs/trackb
  if ! mkdir logs/trackb/.pull.lock 2>/dev/null; then echo "another pull is running (rm -r logs/trackb/.pull.lock if not)"; return 0; fi
  trap 'rm -rf logs/trackb/.pull.lock' EXIT
  date -u +"[pull] %FT%TZ"
  "${RSYNC[@]}" --exclude art --exclude checkpoints --exclude candidates.jsonl --exclude verified.json \
    --exclude manifest.json --exclude '*.tmp' "$REMOTE/runs/track-b/" runs/track-b/
  "${RSYNC[@]}" --exclude pids "$REMOTE/logs/trackb/" logs/trackb/ || true
  local r3; r3=$(box bash -c 'ls -d runs/track-b-r3-* 2>/dev/null || true')
  for d in $r3; do "${RSYNC[@]}" "$REMOTE/$d/" "$d/"; done
  for arm in "${TB_ARMS[@]}"; do
    [[ -f runs/track-b/$arm/config.json ]] || continue
    box training/.venv/bin/sid-train manifest --arm "$arm" > "runs/track-b/$arm/manifest.json.tmp"
    mv "runs/track-b/$arm/manifest.json.tmp" "runs/track-b/$arm/manifest.json"
    local model; model=$(uv run --project training --frozen python -c \
      "import json,sys; print(json.load(open(sys.argv[1]))['model'])" "runs/track-b/$arm/manifest.json")
    local steps; steps=$("${TRAIN[@]}" pull-plan --arm "$arm")
    for s in $steps; do
      local step; step=$(printf '%04d' "$s")
      mkdir -p "runs/track-b/checkpoints/$model/$step"
      "${RSYNC[@]}" --delete "$REMOTE/runs/track-b/art/sid-track-b/models/$model/checkpoints/$step/" \
        "runs/track-b/checkpoints/$model/$step/"
    done
    if ! "${TRAIN[@]}" verify --arm "$arm"; then echo "$arm: digest mismatch; re-run pull" >&2; fi
    "${RSYNC[@]}" "runs/track-b/$arm/verified.json" "$REMOTE/runs/track-b/$arm/verified.json"
  done
  "${EVAL[@]}" research record --match 'track-b-*' || echo "research records not rebuilt (see above)" >&2
  du -sh runs/track-b/checkpoints 2>/dev/null || true
}

autopull() {
  local label=com.sid.trackb.pull plist="$HOME/Library/LaunchAgents/com.sid.trackb.pull.plist"
  case "${1:-}" in
    on)
      sed -e "s|__ROOT__|$ROOT|g" -e "s|__PATH__|$PATH|g" ops/trackb/host/com.sid.trackb.pull.plist > "$plist"
      launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
      launchctl bootstrap "gui/$(id -u)" "$plist"
      echo "autopull on: every 30 minutes, log logs/trackb/autopull.log" ;;
    off)
      launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
      rm -f "$plist"; echo "autopull off" ;;
    *) echo "autopull on|off" >&2; exit 1 ;;
  esac
}

cmd=${1:-}; shift || true
case "$cmd" in
  host-setup|setup)
    command -v uv >/dev/null || { echo "install uv: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
    uv sync --project evaluation --frozen
    uv sync --project training --frozen
    "${TRAIN[@]}" --help >/dev/null && echo "Controller ready (sid-train without ART, sid-eval)" ;;
  ping)
    box bash -c 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h . | tail -1; uname -a' ;;
  push) push ;;
  bootstrap) detach bootstrap ops/trackb/gpu/bootstrap.sh; echo "follow: trackb.sh follow bootstrap" ;;
  up) run_sh up ;;
  down) run_sh down ;;
  smoke) run_sh stage smoke smoke --clean ;;
  r0) run_sh stage r0 r0 ;;
  warmstart) arm=${1:?arm}; run_sh stage "$arm" warmstart --arm "$arm" ;;
  rl) arm=${1:?arm}; shift; run_sh stage "$arm" rl --arm "$arm" "$@" ;;
  eval) arm=${1:?arm}; step=${2:?step}; shift 2; run_sh stage "eval-$arm-$step" eval --arm "$arm" --step "$step" "$@" ;;
  r3)
    detach r3 env "R2A_STEP=${R2A_STEP:-}" "R2B_STEP=${R2B_STEP:-}" "R2C_STEP=${R2C_STEP:-}" ops/trackb/gpu/r3.sh "$@"
    echo "follow: trackb.sh follow r3" ;;
  stop) run_sh stop "${1:?arm}" ;;
  kill) run_sh kill ;;
  status) box ops/trackb/gpu/status.sh ;;
  logs) run_sh logs "${1:?name}" "${2:-60}" ;;
  follow) ssh -t "${SSH_OPTS[@]}" "$TB_HOST" "tail -n 40 -F $(printf '%q' "$TB_DIR")/logs/trackb/${1:?name}.log" ;;
  pull) pull ;;
  prune) arm=${1:?arm}; shift; box training/.venv/bin/sid-train prune --arm "$arm" "$@" ;;
  push-checkpoint)
    model=${1:?model}; step=$(printf '%04d' "${2:?step}")
    [[ -d runs/track-b/checkpoints/$model/$step ]] || { echo "no local copy of $model/$step" >&2; exit 1; }
    box mkdir -p "runs/track-b/art/sid-track-b/models/$model/checkpoints/$step"
    "${RSYNC[@]}" "runs/track-b/checkpoints/$model/$step/" "$REMOTE/runs/track-b/art/sid-track-b/models/$model/checkpoints/$step/" ;;
  autopull) autopull "$@" ;;
  ssh) if (( $# )); then box "$@"; else ssh -t "${SSH_OPTS[@]}" "$TB_HOST" "cd $(printf '%q' "$TB_DIR") && exec bash -l"; fi ;;
  *) sed -n '2,32p' "$0"; exit 1 ;;
esac
