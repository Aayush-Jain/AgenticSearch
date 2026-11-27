#!/usr/bin/env bash
# R3: final evaluation of the ten 4B rows on the open dev questions (GPU box, after the last arm).
# One standalone vLLM (serve_vllm.sh) serves the base model and every adapter the rows need; each
# row restarts the gateway with its searcher model and the evaluation temperature, then runs
# `sid-eval run` once per sample. No sid-train stage may run at the same time.
#
#   R2A_STEP=180 R2B_STEP=170 R2C_STEP=150 ops/trackb/gpu/r3.sh [--rows 1,2,6] [--samples 3] [--slice dev500]
#
# R2A_STEP / R2B_STEP / R2C_STEP are the chosen checkpoints (matched GPU hours; README "Choosing the
# final checkpoints"). Rows 4 and 5 use the warm-start steps from runs/track-b/{r1,r2c-warm}/warmstart.json.
# The temperature is R0's choice (runs/track-b/r0/eval_temperature.json).
#
# Rows (plan "Evaluation rows"; 11-15 run via llama.cpp / search-svc):
#   1 R2a final          TB-swarm  4   searchers tb-r2a@R2A_STEP
#   2 R2b final          TB-nomsg  4   searchers tb-r2b@R2B_STEP
#   3 R2c final          TB-coord  3+1 coordinator and searchers tb-r2c@R2C_STEP
#   4 R2a warm start     TB-swarm  4   tb-r2a@<r1 step>
#   5 R2c warm start     TB-coord  3+1 tb-r2c@<r2c-warm step>
#   6 untrained swarm    TB-swarm  4   base
#   7 untrained D2-deep  TB-coord  3+1 base coordinator, base searchers
#   8 mixed              TB-coord  3+1 base coordinator, tb-r2c@R2C_STEP searchers
#   9 width control      TB-width  4   base
#  10 single agent       TB-single 1   base
#
# Experiment ids: track-b-r3-<label>-s<k>, with the checkpoint step in the label (r2a-180, coord, ...),
# so a different final checkpoint is a new experiment rather than a manifest-pin clash. All of them
# share research/experiments/track-b-r3.yaml (experiments: track-b-r3-*), which must exist first.
# Re-running resumes: finished queries are skipped. RETRY_FAILED=1 re-runs infrastructure failures.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/trackb/gpu/box.env

ROWS=1,2,3,4,5,6,7,8,9,10
SAMPLES=3
SLICE=dev500
DRY=0
while (( $# )); do
  case "$1" in
    --rows) ROWS=$2; shift 2 ;;
    --samples) SAMPLES=$2; shift 2 ;;
    --slice) SLICE=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) sed -n '2,30p' "$0"; exit 1 ;;
  esac
done

[[ -f research/experiments/track-b-r3.yaml ]] || { echo "write research/experiments/track-b-r3.yaml first (experiment-logging rule)" >&2; exit 1; }
PY=training/.venv/bin/python
json_field() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
T=$(json_field runs/track-b/r0/eval_temperature.json temperature)
CONCURRENCY=$("$PY" -c "import yaml; print(yaml.safe_load(open('configs/trackb.yaml'))['rollout']['concurrency'])")
BASE=qwen3-4b-base

need() { [[ -n "${!1:-}" ]] || { echo "row $2 needs $1 (the chosen checkpoint step)" >&2; exit 1; }; }
warm_step() { json_field "runs/track-b/$1/warmstart.json" step; }

# row -> "label variant max_agents searcher_model coordinator_model(- for none)"
row_spec() {
  case "$1" in
    1) need R2A_STEP 1; echo "r2a-$R2A_STEP TB-swarm 4 tb-r2a@$R2A_STEP -" ;;
    2) need R2B_STEP 2; echo "r2b-$R2B_STEP TB-nomsg 4 tb-r2b@$R2B_STEP -" ;;
    3) need R2C_STEP 3; echo "r2c-$R2C_STEP TB-coord 3 tb-r2c@$R2C_STEP tb-r2c@$R2C_STEP" ;;
    4) s=$(warm_step r1); echo "r1-$s TB-swarm 4 tb-r2a@$s -" ;;
    5) s=$(warm_step r2c-warm); echo "r2c-warm-$s TB-coord 3 tb-r2c@$s tb-r2c@$s" ;;
    6) echo "swarm TB-swarm 4 $BASE -" ;;
    7) echo "coord TB-coord 3 $BASE $BASE" ;;
    8) need R2C_STEP 8; echo "mixed-$R2C_STEP TB-coord 3 tb-r2c@$R2C_STEP $BASE" ;;
    9) echo "width TB-width 4 $BASE -" ;;
    10) echo "single TB-single 1 $BASE -" ;;
    *) echo "unknown row $1 (1-10)" >&2; exit 1 ;;
  esac
}

IFS=, read -ra rows <<< "$ROWS"
specs=(); adapters=()
for r in "${rows[@]}"; do
  spec=$(row_spec "$r"); specs+=("$spec")
  read -r _ _ _ searcher coord <<< "$spec"
  for m in "$searcher" "$coord"; do
    [[ $m == "$BASE" || $m == - ]] && continue
    a="${m%@*}:${m#*@}"
    [[ " ${adapters[*]-} " == *" $a "* ]] || adapters+=("$a")
  done
done

echo "R3: rows ${ROWS}, ${SAMPLES} samples, opendev:${SLICE}, temperature ${T}, concurrency ${CONCURRENCY}"
echo "adapters: ${adapters[*]:-none}"
for s in "${specs[@]}"; do echo "  $s"; done
(( DRY )) && exit 0

if [[ -f logs/trackb/pids/stage.pid ]] && kill -0 "$(cat logs/trackb/pids/stage.pid)" 2>/dev/null; then
  echo "a sid-train stage is running ($(cat logs/trackb/pids/stage.label)); R3 needs the GPU to itself" >&2; exit 1
fi
want="${adapters[*]-}"
if [[ "$(cat logs/trackb/pids/vllm.adapters 2>/dev/null)" != "$want" ]] || ! curl -sf "http://127.0.0.1:$POLICY_PORT/health" >/dev/null; then
  ops/trackb/gpu/run.sh halt vllm
  ops/trackb/gpu/run.sh vllm "${adapters[@]}"
  echo "$want" > logs/trackb/pids/vllm.adapters
fi
echo "waiting for vLLM on :$POLICY_PORT (model load and CUDA graphs, a few minutes)"
for _ in $(seq 1800); do curl -sf "http://127.0.0.1:$POLICY_PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$POLICY_PORT/v1/models" >/dev/null || { echo "vLLM not up; run.sh logs vllm" >&2; exit 1; }

for spec in "${specs[@]}"; do
  read -r label variant agents searcher coord <<< "$spec"
  TB_POLICY_MODEL=$searcher TB_TEMPERATURE=$T ops/trackb/gpu/run.sh restart-gateway
  for _ in $(seq 300); do curl -sf "http://127.0.0.1:$GATEWAY_PORT/readyz" >/dev/null && break; sleep 1; done
  extra=()
  if [[ $coord != - ]]; then
    extra=(--coordinator "http://127.0.0.1:$POLICY_PORT/v1" --coordinator-model "$coord" --coordinator-temperature "$T"
           --coordinator-seed -1 --coordinator-backend openai)
  fi
  [[ ${RETRY_FAILED:-0} == 1 ]] && extra+=(--retry-failed)
  for k in $(seq "$SAMPLES"); do
    exp="track-b-r3-$label-s$k"
    echo; echo "== $exp: $variant, $agents agents, searchers $searcher, coordinator $coord"
    uv run --project evaluation --frozen sid-eval run --experiment "$exp" --dataset opendev --slice "$SLICE" \
      --variants "$variant" --max-agents "$agents" --concurrency "$CONCURRENCY" \
      --gateway "http://127.0.0.1:$GATEWAY_PORT" --search "http://127.0.0.1:$SEARCH_PORT" "${extra[@]}" \
      2>&1 | tee -a "logs/trackb/r3-$label.log"
  done
done
echo; echo "R3 done. Records: research/records/track-b-r3-*; the gateway still serves the last row's model"
echo "(run.sh stage restarts it for training). Free the GPU with run.sh down, or keep vLLM for more rows."
