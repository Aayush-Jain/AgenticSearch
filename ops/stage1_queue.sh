#!/bin/bash
# Run a queue of unattended Stage 1 runs back to back. Each non-comment line of the queue file holds
# one run's settings as VAR=value pairs (the variables ops/stage1.sh takes; values without spaces).
# The queue is its own launchd user job, so it does not depend on Cursor or a terminal. It waits for
# the active run, starts the next one with ops/stage1.sh once the previous one is done, and restarts a
# run that stopped early or stalled (runs resume where they stopped).
#
#   ops/stage1_queue.sh start ops/queues/track-a.queue
#   ops/stage1_queue.sh status | stop
#   touch logs/launchd/stage1-queue.pause    # hold: start or restart nothing while the file exists
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"
LABEL=com.sid.stage1queue
STAGE1_LABEL=com.sid.stage1
DOMAIN="gui/$(id -u)"
JOBDIR="$ROOT/logs/launchd"
PLIST="$JOBDIR/$LABEL.plist"
QUEUE_COPY="$JOBDIR/stage1-queue.queue"
NETENV="$JOBDIR/stage1-queue.env"
DONE_DIR="$JOBDIR/stage1-queue.done"
PAUSE="$JOBDIR/stage1-queue.pause"
STAGE1_ENV="$JOBDIR/stage1.env"
LOG="$ROOT/logs/stage1-queue.log"
POLL_S=${POLL_S:-300}
HEARTBEAT_S=${HEARTBEAT_S:-1800}
RETRY_WAIT_S=${RETRY_WAIT_S:-600}
MAX_STARTS=${MAX_STARTS:-6}
# A query may legitimately run for the 5400 s deadline; no progress for twice that means a hang.
STALL_S=${STALL_S:-10800}
SETTINGS=(EXPERIMENT SLICE DATASET VARIANTS BATCH MAX_AGENTS DEADLINE_S CONCURRENCY PUBLISH_DEV MIN_FREE_GB)
NETWORK=(SSL_CERT_FILE REQUESTS_CA_BUNDLE HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy)
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

say() { echo "$(date '+%F %T') [queue] $*"; }
notify() { osascript -e "display notification \"$2\" with title \"Stage 1 queue\" subtitle \"$1\"" >/dev/null 2>&1 || true; }
job_pid() { { launchctl print "$DOMAIN/$1" 2>/dev/null || true; } | awk '$1 == "pid" {print $3; exit}'; }
field() { local kv; for kv in $1; do [[ $kv == "$2="* ]] && echo "${kv#*=}"; done; }
launcher() { sed -nE "s/.*\"$2\": \"([^\"]*)\".*/\1/p" "runs/$1/launcher.json" 2>/dev/null; }
active_run() { if [[ -f "$STAGE1_ENV" ]]; then (source "$STAGE1_ENV" && echo "${EXPERIMENT:-}|${VARIANTS:-}"); fi; }
marker() { echo "$DONE_DIR/$(printf '%s' "$1" | shasum | cut -c1-12)"; }

LAST_BEAT=0
beat() {
  local now
  now=$(date +%s)
  if ((now - LAST_BEAT >= HEARTBEAT_S)); then
    say "$*"
    LAST_BEAT=$now
  fi
}

last_activity() {
  local newest=0 f m
  for f in "runs/$1"/launcher.json "runs/$1"/checkpoints.sqlite* "runs/$1"/*/results.jsonl "logs/$1.log"; do
    [[ -e $f ]] || continue
    m=$(stat -f %m "$f")
    ((m > newest)) && newest=$m
  done
  ((newest > 0)) || newest=$(date +%s)
  echo "$newest"
}

start_run() {
  (
    unset "${SETTINGS[@]}"
    for kv in $1; do export "$kv"; done
    if [[ -f "$NETENV" ]]; then set -a && source "$NETENV" && set +a; fi
    ops/stage1.sh start
  )
}

# Returns 0 once the run is done, 1 if it should be given up.
run_one() {
  local n=$1 line=$2 exp variants starts=0 pid idle state
  exp=$(field "$line" EXPERIMENT)
  variants=$(field "$line" VARIANTS)
  while true; do
    if [[ -f "$(marker "$line")" ]]; then
      say "run $n already done: $line"
      return 0
    fi
    pid=$(job_pid "$STAGE1_LABEL")
    if [[ -z $pid && "$(launcher "$exp" state)" == done && "$(launcher "$exp" variants)" == "$variants" ]]; then
      date '+%F %T' > "$(marker "$line")"
      say "run $n done: $exp $variants"
      notify "run $n done" "$exp $variants"
      return 0
    fi
    if [[ -n $pid ]]; then
      if [[ "$(active_run)" == "$exp|$variants" ]]; then
        idle=$(($(date +%s) - $(last_activity "$exp")))
        if ((idle > STALL_S)); then
          say "run $n: no progress for ${idle}s; stopping it so it restarts"
          notify "run $n stalled" "restarting $exp"
          ops/stage1.sh stop
          sleep 30
          continue
        fi
        beat "run $n running: $exp $variants (pid $pid, last activity ${idle}s ago)"
      else
        beat "run $n waiting: another run is active ($(active_run))"
      fi
      sleep "$POLL_S"
      continue
    fi
    if [[ -f $PAUSE ]]; then
      beat "paused ($PAUSE exists); run $n not started"
      sleep "$POLL_S"
      continue
    fi
    if ((starts >= MAX_STARTS)); then
      say "GIVING UP on run $n after $starts starts: $line"
      notify "gave up" "$exp $variants after $starts starts"
      return 1
    fi
    if ((starts > 0)); then
      state=$(launcher "$exp" state)
      say "run $n is not running (state ${state:-none}); restarting in ${RETRY_WAIT_S}s"
      notify "run $n stopped" "$exp state ${state:-none}; restarting"
      sleep "$RETRY_WAIT_S"
      [[ -n "$(job_pid "$STAGE1_LABEL")" || -f $PAUSE ]] && continue
    fi
    starts=$((starts + 1))
    say "starting run $n (start $starts of at most $MAX_STARTS): $line"
    start_run "$line" || say "ops/stage1.sh start failed for run $n"
    sleep "$POLL_S"
  done
}

run_queue() {
  caffeinate -i -w $$ &
  mkdir -p "$DONE_DIR"
  local lines=() line n=0
  while IFS= read -r line; do lines+=("$line"); done < <(grep -vE '^[[:space:]]*(#|$)' "$QUEUE_COPY")
  say "queue started: ${#lines[@]} runs"
  for line in "${lines[@]}"; do
    n=$((n + 1))
    if ! run_one "$n" "$line"; then
      say "queue stopped at run $n"
      exit 0
    fi
  done
  say "queue finished"
  notify "finished" "all ${#lines[@]} runs done"
}

start() {
  local queue=${1:?usage: ops/stage1_queue.sh start QUEUE_FILE}
  [[ -f $queue ]] || { echo "no queue file $queue" >&2; exit 1; }
  if [[ -n "$(job_pid "$LABEL")" ]]; then
    echo "queue already running (pid $(job_pid "$LABEL")); ops/stage1_queue.sh stop first" >&2
    exit 1
  fi
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  mkdir -p "$JOBDIR" "$DONE_DIR"
  cp "$queue" "$QUEUE_COPY"
  for v in "${NETWORK[@]}"; do
    if [[ -n "${!v:-}" ]]; then printf '%s=%q\n' "$v" "${!v}"; fi
  done > "$NETENV"
  sed -e "s|__LABEL__|$LABEL|g" -e "s|__ROOT__|$ROOT|g" -e "s|__LOG__|$LOG|g" \
    ops/com.sid.stage1queue.plist > "$PLIST"
  plutil -lint "$PLIST" >/dev/null
  launchctl bootstrap "$DOMAIN" "$PLIST"
  echo "queue started from $queue; log: $LOG"
}

stop() {
  if ! launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
    echo "queue not running"
    return
  fi
  launchctl bootout "$DOMAIN/$LABEL"
  echo "queue stopped; the active Stage 1 run (if any) keeps going"
}

status() {
  local pid
  pid="$(job_pid "$LABEL")"
  if [[ -n $pid ]]; then echo "queue running (pid $pid)"; else echo "queue not running"; fi
  [[ -f $PAUSE ]] && echo "paused: $PAUSE exists"
  ls "$DONE_DIR" 2>/dev/null | sed 's/^/done marker: /'
  [[ -f $LOG ]] && tail -n 8 "$LOG"
}

case "${1:-}" in
  start) start "${2:-}" ;;
  run) run_queue ;;
  stop) stop ;;
  status) status ;;
  *)
    echo "usage: ops/stage1_queue.sh start QUEUE_FILE | status | stop" >&2
    exit 2
    ;;
esac
