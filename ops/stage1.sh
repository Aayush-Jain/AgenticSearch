#!/bin/bash
# Start, stop and inspect the unattended Stage 1 run, a launchd user job that does not depend on
# Cursor or a terminal. Services are started from inside the job and keep running after it ends
# (stop them with make down).
#
#   EXPERIMENT=bcp-heldout-100 SLICE=heldout:100 PUBLISH_DEV=bcp-dev ops/stage1.sh start
#   ops/stage1.sh start     # no settings: resume the last run
#   ops/stage1.sh status | logs | stop
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"
LABEL=com.sid.stage1
DOMAIN="gui/$(id -u)"
JOBDIR="$ROOT/logs/launchd"
PLIST="$JOBDIR/$LABEL.plist"
ENVFILE="$JOBDIR/stage1.env"
SETTINGS=(EXPERIMENT SLICE DATASET VARIANTS BATCH MAX_AGENTS DEADLINE_S CONCURRENCY PUBLISH_DEV MIN_FREE_GB)
# launchd jobs do not see the shell environment; carry over certificate and proxy settings.
NETWORK=(SSL_CERT_FILE REQUESTS_CA_BUNDLE HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy)

job_pid() { { launchctl print "$DOMAIN/$LABEL" 2>/dev/null || true; } | awk '$1 == "pid" {print $3; exit}'; }
current() { if [[ -f "$ENVFILE" ]]; then (source "$ENVFILE" && echo "${EXPERIMENT:-}"); fi; }

start() {
  case "$ROOT/" in
    "$HOME/Desktop/"* | "$HOME/Documents/"* | "$HOME/Downloads/"*)
      echo "$ROOT is in a macOS-protected folder; launchd jobs cannot read it." >&2
      echo "Move the repo elsewhere (a symlink may stay at the old path) and run this from there." >&2
      exit 1
      ;;
  esac
  if [[ -n "$(job_pid)" ]]; then
    echo "already running: $(current) (pid $(job_pid)); ops/stage1.sh stop first" >&2
    exit 1
  fi
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  mkdir -p "$JOBDIR"
  if [[ -n "${EXPERIMENT:-}" ]]; then
    : "${SLICE:?set SLICE together with EXPERIMENT}"
    for v in "${SETTINGS[@]}" "${NETWORK[@]}"; do
      if [[ -n "${!v:-}" ]]; then printf '%s=%q\n' "$v" "${!v}"; fi
    done > "$ENVFILE"
  elif [[ ! -f "$ENVFILE" ]]; then
    echo "no previous run to resume; set EXPERIMENT and SLICE" >&2
    exit 1
  fi
  local exp log
  exp="$(current)"
  log="$ROOT/logs/$exp.log"
  sed -e "s|__LABEL__|$LABEL|g" -e "s|__ROOT__|$ROOT|g" -e "s|__ENVFILE__|$ENVFILE|g" -e "s|__LOG__|$log|g" \
    ops/com.sid.stage1.plist > "$PLIST"
  plutil -lint "$PLIST" >/dev/null
  launchctl bootstrap "$DOMAIN" "$PLIST"
  echo "started $exp ($(grep '^SLICE=' "$ENVFILE" | cut -d= -f2)); log: $log"
  echo "progress: make progress    stop: make bench-stop"
}

stop() {
  if ! launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
    echo "not running"
    return
  fi
  echo "stopping $(current) (the current queries are interrupted and resume on the next start)"
  launchctl bootout "$DOMAIN/$LABEL"
  echo "stopped; services are still up (make down stops them)"
}

status() {
  local exp pid
  exp="$(current)"
  pid="$(job_pid)"
  if [[ -n "$pid" ]]; then
    echo "running: $exp (pid $pid)"
  else
    echo "not running${exp:+ (last run: $exp)}"
  fi
  if [[ -n "$exp" && -f "runs/$exp/launcher.json" ]]; then cat "runs/$exp/launcher.json"; fi
  if [[ -n "$exp" && -f "logs/$exp.log" ]]; then tail -n 5 "logs/$exp.log"; fi
}

logs() {
  local exp
  exp="$(current)"
  : "${exp:?no run yet}"
  tail -n 50 -f "logs/$exp.log"
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  logs) logs ;;
  *)
    echo "usage: ops/stage1.sh start|stop|status|logs" >&2
    exit 2
    ;;
esac
