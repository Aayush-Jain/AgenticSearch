#!/bin/bash
# Unattended Stage 1 benchmark run. Start it with `make bench-start` (ops/stage1.sh), not directly,
# so it does not depend on Cursor or a terminal. Re-running resumes: finished queries are skipped
# and half-done ones continue from their SQLite checkpoints.
#
# Settings come from the environment, or from an env file given as the only argument:
#   EXPERIMENT, SLICE (required); DATASET=bcp VARIANTS=A,B,C,D1,D2,C-matched BATCH=10 MAX_AGENTS=3
#   DEADLINE_S=1800 CONCURRENCY= (default: 2 for single/multi-agent variants, slots // max_agents
#   for teams) PUBLISH_DEV= (publish runs/stage1_report.md against this dev run)
#   Serving settings pass through to the stack it (re)starts: TSEARCH_SLOTS (default 3; use the
#   experiment's recorded slot count when resuming), SERVE_MODEL, SID_GATEWAY_TEAM_RELAY.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"
if [[ $# -gt 0 ]]; then
  set -a; source "$1"; set +a
fi
: "${EXPERIMENT:?set EXPERIMENT}" "${SLICE:?set SLICE}"
DATASET=${DATASET:-bcp}
VARIANTS=${VARIANTS:-A,B,C,D1,D2,C-matched}
BATCH=${BATCH:-10}
MAX_AGENTS=${MAX_AGENTS:-3}
DEADLINE_S=${DEADLINE_S:-1800}
CONCURRENCY=${CONCURRENCY:-}
PUBLISH_DEV=${PUBLISH_DEV:-}
MIN_FREE_GB=${MIN_FREE_GB:-10}

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export JAVA_HOME="$ROOT/tools/jdk/Contents/Home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 PYTHONUNBUFFERED=1
SID_EVAL="$ROOT/evaluation/.venv/bin/sid-eval"
STATE="$ROOT/runs/$EXPERIMENT/launcher.json"
mkdir -p "$ROOT/runs/$EXPERIMENT" "$ROOT/logs"

caffeinate -dimsu -w $$ &

say() { echo "$(date '+%F %T') [stage1] $*"; }
notify() { osascript -e "display notification \"$2\" with title \"Stage 1 $EXPERIMENT\" subtitle \"$1\"" >/dev/null 2>&1 || true; }
write_state() {
  printf '{"state": "%s", "batch_limit": %s, "total": %s, "variants": "%s", "pid": %s, "updated": "%s"}\n' \
    "$1" "${2:-0}" "${TOTAL:-0}" "$VARIANTS" $$ "$(date '+%F %T')" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
  [[ -f "$ROOT/runs/$EXPERIMENT/experiment.json" ]] && "$SID_EVAL" progress --experiment "$EXPERIMENT" >/dev/null 2>&1
  return 0
}
fail() {
  say "FAIL $*"
  write_state failed "${LIMIT:-0}"
  notify "failed" "$*"
  exit 1
}

CHILD=0
on_stop() {
  say "stop requested; interrupting the current batch (it resumes on the next start)"
  if [[ $CHILD -gt 0 ]]; then
    kill -TERM "$CHILD" 2>/dev/null # background children of a script ignore SIGINT
    wait "$CHILD"
  fi
  write_state stopped "${LIMIT:-0}"
  notify "stopped" "resume with make bench-start"
  exit 130
}
trap on_stop TERM INT

# Run a command in the background so a stop signal is handled while it runs.
run() {
  "$@" &
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=0
  return $rc
}

services_ready() {
  curl -sf -m 5 localhost:8000/health >/dev/null && curl -sf -m 5 localhost:8001/health >/dev/null &&
    curl -sf -m 5 localhost:8100/healthz >/dev/null && curl -sf -m 5 localhost:8200/readyz >/dev/null
}

ensure_services() {
  services_ready && return 0
  say "services not ready; (re)starting them with process-compose"
  process-compose down >/dev/null 2>&1
  run process-compose up --detached --tui=false || return 1
  for _ in $(seq 1 180); do
    services_ready && { say "services ready"; return 0; }
    sleep 5
  done
  return 1
}

write_state preflight 0
say "starting $EXPERIMENT: dataset=$DATASET slice=$SLICE variants=$VARIANTS batch=$BATCH max_agents=$MAX_AGENTS"
run make -s test || fail "make test failed"
run "$ROOT/evaluation/.venv/bin/python" serving/verify_models.py || fail "model files do not match serving/models.lock"
FREE_GB=$(df -g "$ROOT" | awk 'NR == 2 {print $4}')
((FREE_GB >= MIN_FREE_GB)) || fail "only ${FREE_GB} GB free disk (need ${MIN_FREE_GB})"
ensure_services || fail "services did not become ready (see logs/process-compose.log)"
TOTAL=$("$SID_EVAL" slice-size --dataset "$DATASET" --slice "$SLICE") || fail "unknown slice $SLICE"
# Provenance for research records: every launch's settings (sourcing the file gives the latest)
# and the current serving stack.
{
  echo "# $(date '+%F %T')"
  for k in EXPERIMENT DATASET SLICE VARIANTS BATCH MAX_AGENTS DEADLINE_S CONCURRENCY PUBLISH_DEV TSEARCH_SLOTS SERVE_MODEL; do
    printf '%s=%q\n' "$k" "${!k:-}"
  done
} >> "$ROOT/runs/$EXPERIMENT/launch.env"
"$ROOT/evaluation/.venv/bin/python" ops/serving_snapshot.py "$ROOT/runs/$EXPERIMENT/serving.json" ||
  say "serving snapshot failed (run continues)"
say "preflight passed: $TOTAL queries, ${FREE_GB} GB free"

LIMIT=0
while ((LIMIT < TOTAL)); do
  LIMIT=$((LIMIT + BATCH > TOTAL ? TOTAL : LIMIT + BATCH))
  for attempt in 1 2; do
    ensure_services || fail "services did not become ready (see logs/process-compose.log)"
    write_state running "$LIMIT"
    say "batch: queries 1-$LIMIT of $TOTAL (attempt $attempt)"
    run "$SID_EVAL" run --experiment "$EXPERIMENT" --dataset "$DATASET" --slice "$SLICE" --variants "$VARIANTS" \
      --max-agents "$MAX_AGENTS" --deadline-s "$DEADLINE_S" ${CONCURRENCY:+--concurrency "$CONCURRENCY"} \
      --limit "$LIMIT" --retry-failed && break
    rc=$?
    ((attempt == 2)) && fail "batch to query $LIMIT exited with $rc twice"
    say "batch exited with $rc; retrying once after a service check"
  done
  run "$SID_EVAL" report --experiment "$EXPERIMENT" >/dev/null || say "report failed (run continues)"
  notify "batch done" "queries 1-$LIMIT of $TOTAL"
done

if [[ -n "$PUBLISH_DEV" ]]; then
  run "$SID_EVAL" publish --heldout "$EXPERIMENT" --dev "$PUBLISH_DEV" || say "publish failed"
fi
write_state done "$TOTAL"
say "finished $EXPERIMENT"
notify "finished" "$TOTAL queries; see runs/$EXPERIMENT/report.md"
