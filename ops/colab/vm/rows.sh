#!/usr/bin/env bash
# Track B rows on llama.cpp (Colab VM): the T-Search rows 11-14 and the llama.cpp scores of 4B rows, so
# T-Search comparisons use one backend on both sides. Per row it starts the servers the row needs
# (run.sh serve), puts the gateway in the row's mode, then runs `sid-eval run` once per sample.
# Started by the controller as a stage: ops/colab/colab.sh rows [--rows 12,14] [--samples 1] [--slice ckpt100]
#
# Rows (plan "Evaluation rows"; R2A_STEP / R2B_STEP / R2C_STEP are the chosen checkpoints, as in R3):
#   1 R2a final         TB-swarm   4    searchers tb-r2a@R2A_STEP
#   2 R2b final         TB-nomsg   4    searchers tb-r2b@R2B_STEP
#   3 R2c final         TB-coord   3+1  coordinator and searchers tb-r2c@R2C_STEP
#   4 R2a warm start    TB-swarm   4    tb-r2a@<r1 step>
#   5 R2c warm start    TB-coord   3+1  tb-r2c@<r2c-warm step>
#   6 untrained swarm   TB-swarm   4    base
#   7 untrained coord   TB-coord   3+1  base coordinator, base searchers
#   8 mixed             TB-coord   3+1  base coordinator, tb-r2c@R2C_STEP searchers
#   9 width control     TB-width   4    base
#  10 single agent      TB-single  1    base
#  11 R2c coordinator   D1,D2-deep 3+1  Track A's coordinator with R2c's LoRA (tb-r2c@R2C_STEP), T-Search searchers
#  12 base coordinator  D1,D2-deep 3+1  Track A's coordinator, T-Search searchers (the T-Search reference line)
#  13 4 T-Search agents B,C        4    RRF over 4 independent agents; C's first agent is B's rollout
#  14 1 T-Search agent  B          1    (same experiment as 13)
#
# Experiment ids: rows 1-10 track-b-ll-<label>-s<k> (design research/experiments/track-b-llama.yaml),
# rows 11-14 track-b-ts-<label>-s<k> (track-b-tsearch.yaml); a design must exist before its rows run.
# "base" is the f16 Qwen3-4B at the GPU box's base_revision, with no adapter, in both roles; coordinators
# run on their own server (:8003). Temperature: rows 1-10 use R0's choice (runs/track-b/r0/eval_temperature.json)
# for the 4B policy and coordinator, unseeded, as in R3. "trackA" is Track A's coordinator, the Q8_0 GGUF at
# temperature 0 and seed 0: row 12 is Track A's D2-deep on open dev and needs nothing from the GPU box, and
# row 11 differs from it only by R2c's LoRA. T-Search agents keep the harness's settings.
# Re-running resumes: finished queries are skipped. RETRY_FAILED=1 re-runs infrastructure failures.
# T-Search rows keep Track A's pilot settings: DEADLINE_S (default 5400) and one query in flight for the
# D waves on 3 slots. COLAB_CONCURRENCY overrides the queries in flight for every row.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/colab/vm/colab.env

ROWS=12
SAMPLES=1
SLICE=ckpt100
DRY=0
while (( $# )); do
  case "$1" in
    --rows) ROWS=$2; shift 2 ;;
    --samples) SAMPLES=$2; shift 2 ;;
    --slice) SLICE=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) sed -n '2,31p' "$0"; exit 1 ;;
  esac
done

json_field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
need() { [[ -n "${!1:-}" ]] || { echo "row $2 needs $1 (the chosen checkpoint step)" >&2; exit 1; }; }
warm_step() {
  [[ -f runs/track-b/$1/warmstart.json ]] || { echo "runs/track-b/$1/warmstart.json missing (import results from the Air, then push)" >&2; exit 1; }
  json_field "runs/track-b/$1/warmstart.json" step
}

# row -> "experiment variants max_agents searchers coordinator" (searchers: tsearch, base or <model>@<step>)
row_spec() {
  case "$1" in
    1) need R2A_STEP 1; echo "track-b-ll-r2a-$R2A_STEP TB-swarm 4 tb-r2a@$R2A_STEP -" ;;
    2) need R2B_STEP 2; echo "track-b-ll-r2b-$R2B_STEP TB-nomsg 4 tb-r2b@$R2B_STEP -" ;;
    3) need R2C_STEP 3; echo "track-b-ll-r2c-$R2C_STEP TB-coord 3 tb-r2c@$R2C_STEP tb-r2c@$R2C_STEP" ;;
    4) s=$(warm_step r1) || exit 1; echo "track-b-ll-r1-$s TB-swarm 4 tb-r2a@$s -" ;;
    5) s=$(warm_step r2c-warm) || exit 1; echo "track-b-ll-r2c-warm-$s TB-coord 3 tb-r2c@$s tb-r2c@$s" ;;
    6) echo "track-b-ll-swarm TB-swarm 4 base -" ;;
    7) echo "track-b-ll-coord TB-coord 3 base base" ;;
    8) need R2C_STEP 8; echo "track-b-ll-mixed-$R2C_STEP TB-coord 3 tb-r2c@$R2C_STEP base" ;;
    9) echo "track-b-ll-width TB-width 4 base -" ;;
    10) echo "track-b-ll-single TB-single 1 base -" ;;
    11) need R2C_STEP 11; echo "track-b-ts-r2c-$R2C_STEP D1,D2-deep 3 tsearch trackA+tb-r2c@$R2C_STEP" ;;
    12) echo "track-b-ts-coord D1,D2-deep 3 tsearch trackA" ;;
    13) echo "track-b-ts-c4 B,C 4 tsearch -" ;;
    14) echo "track-b-ts-c4 B 4 tsearch -" ;;
    *) echo "unknown row $1 (1-14)" >&2; exit 1 ;;
  esac
}

IFS=, read -ra rows <<< "$ROWS"
[[ ",$ROWS," == *,13,* ]] && rows=("${rows[@]/#14/}")   # row 13's run includes B
specs=(); adapters=(); need_t=0; need_base=0; need_q8=0
for r in "${rows[@]}"; do
  [[ -n $r ]] || continue
  spec=$(row_spec "$r"); specs+=("$spec")
  read -r exp _ _ searchers coord <<< "$spec"
  design=research/experiments/track-b-llama.yaml; [[ $exp == track-b-ts-* ]] && design=research/experiments/track-b-tsearch.yaml
  [[ -f $design ]] || { echo "write $design first (experiment-logging rule)" >&2; exit 1; }
  [[ $searchers != tsearch ]] && need_t=1
  case $coord in -) ;; trackA*) need_q8=1 ;; *) need_t=1 ;; esac
  coord=${coord#trackA}; coord=${coord#+}
  for m in "$searchers" "$coord"; do
    [[ $m == tsearch || $m == - || -z $m ]] && continue
    need_base=1
    [[ $m == base || " ${adapters[*]-} " == *" $m "* ]] || adapters+=("$m")
  done
done

T=-
if (( need_t )); then
  [[ -f runs/track-b/r0/eval_temperature.json ]] || { echo "runs/track-b/r0/eval_temperature.json missing (R0's results from the Air, then push)" >&2; exit 1; }
  T=$(json_field runs/track-b/r0/eval_temperature.json temperature)
fi
echo "rows ${ROWS}: ${SAMPLES} sample(s), opendev:${SLICE}, temperature ${T}, adapters ${adapters[*]:-none}"
for s in "${specs[@]}"; do echo "  $s"; done
(( DRY )) && exit 0

if (( need_base )); then
  [[ -f $BASE_F16 ]] || { echo "$BASE_F16 missing: push logs/trackb/bootstrap.json (or set QWEN_REV), then serving/lora_to_gguf.sh --base-only" >&2; exit 1; }
fi
if (( need_q8 )); then
  [[ -f $COORD_Q8 ]] || { echo "$COORD_Q8 missing: ops/colab/vm/bootstrap.sh fetches it (not with TSEARCH=0)" >&2; exit 1; }
fi
gguf_for() {  # MODEL@STEP -> its LoRA GGUF, converted on first use; base -> none
  [[ $1 == base ]] && { echo none; return; }
  local out="models/lora/$1-F16.gguf"
  [[ -f $out ]] || serving/lora_to_gguf.sh "${1%@*}" "${1#*@}" >&2
  echo "$out"
}
alias_for() { [[ $1 == base ]] && echo "$BASE_ALIAS" || echo "$1"; }

ops/colab/vm/run.sh up
for spec in "${specs[@]}"; do
  read -r exp variants agents searchers coord <<< "$spec"
  extra=()
  if [[ $searchers == tsearch ]]; then
    ops/colab/vm/run.sh halt policy
    ops/colab/vm/run.sh serve tsearch
    ops/colab/vm/run.sh gateway tsearch
    extra+=(--deadline-s "${DEADLINE_S:-5400}")
  else
    ops/colab/vm/run.sh halt tsearch
    ops/colab/vm/run.sh serve policy "$(alias_for "$searchers")" "$(gguf_for "$searchers")"
    ops/colab/vm/run.sh gateway policy "$(alias_for "$searchers")" "$T"
  fi
  case $coord in
    -) ops/colab/vm/run.sh halt coord ;;
    trackA*)
      lora=${coord#trackA}; lora=${lora#+}
      if [[ -n $lora ]]; then calias=$lora cgguf=$(gguf_for "$lora"); else calias=$COORD_Q8_ALIAS cgguf=none; fi
      ops/colab/vm/run.sh serve coord "$calias" "$cgguf" "$COORD_Q8"
      extra+=(--coordinator "http://127.0.0.1:$COORD_PORT/v1" --coordinator-model "$calias"
              --coordinator-temperature 0 --coordinator-seed 0 --coordinator-backend llamacpp) ;;
    *)
      ops/colab/vm/run.sh serve coord "$(alias_for "$coord")" "$(gguf_for "$coord")"
      extra+=(--coordinator "http://127.0.0.1:$COORD_PORT/v1" --coordinator-model "$(alias_for "$coord")"
              --coordinator-temperature "$T" --coordinator-seed -1 --coordinator-backend llamacpp) ;;
  esac
  conc=${COLAB_CONCURRENCY:-}
  [[ -z $conc && $searchers == tsearch && $variants == D* ]] && conc=1
  [[ -n $conc ]] && extra+=(--concurrency "$conc")
  [[ ${RETRY_FAILED:-0} == 1 ]] && extra+=(--retry-failed)
  for k in $(seq "$SAMPLES"); do
    id="$exp-s$k"
    echo; echo "== $(date -u +%FT%TZ) $id: $variants, $agents agents, searchers $searchers, coordinator $coord"
    mkdir -p "runs/$id"
    uv run --project evaluation --frozen python ops/serving_snapshot.py "runs/$id/serving.json" \
      "agents=$([[ $searchers == tsearch ]] && echo "$TSEARCH_PORT" || echo "$POLICY_PORT")" "coordinator=$COORD_PORT" || true
    uv run --project evaluation --frozen sid-eval run --experiment "$id" --dataset opendev --slice "$SLICE" \
      --variants "$variants" --max-agents "$agents" \
      --gateway "http://127.0.0.1:$GATEWAY_PORT" --search "http://127.0.0.1:$SEARCH_PORT" "${extra[@]}"
    uv run --project evaluation --frozen sid-eval report --experiment "$id" >/dev/null || true
  done
done
echo; echo "$(date -u +%FT%TZ) rows ${ROWS} done; pull them with ops/colab/colab.sh pull"
