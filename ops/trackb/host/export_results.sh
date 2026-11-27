#!/usr/bin/env bash
# Bundle Track B results and verified checkpoints into a portable tarball, where
# ops/trackb/import_results.sh unpacks them. Run `trackb.sh pull` first.
#
#   ops/trackb/host/export_results.sh [--adapters tb-r2a:80,tb-r2b:60,tb-r2c:80] [--out DIR]
#
# Bundled: research/experiments|records|paper/generated track-b-*; runs/track-b/<arm>/ (steps, evals,
# episodes, warm-start and R0 summaries: qids and numbers); the R3 experiments runs/track-b-r3-*;
# logs/trackb/{bootstrap,check}.json; and the listed adapters (for GGUF LoRA conversion and row 11).
# Never ART's full model directory or candidates.jsonl.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

ADAPTERS=""
OUT="."
while (( $# )); do
  case "$1" in
    --adapters) ADAPTERS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    *) sed -n '2,12p' "$0"; exit 1 ;;
  esac
done

paths=()
add() { for p in "$@"; do [[ -e $p ]] && paths+=("$p"); done; return 0; }
add research/experiments/track-b-*.yaml research/records/track-b-* research/paper/generated/track-b-*
for d in runs/track-b/*/; do
  name=$(basename "$d")
  [[ $name == checkpoints || $name == art ]] && continue
  add "${d%/}"
done
add runs/track-b-r3-* logs/trackb/bootstrap.json logs/trackb/check.json
IFS=, read -ra specs <<< "$ADAPTERS"
for spec in "${specs[@]}"; do
  model=${spec%%:*}; step=$(printf '%04d' "${spec##*:}")
  dir="runs/track-b/checkpoints/$model/$step"
  [[ -f $dir/adapter_config.json ]] || { echo "no verified local copy of $model step ${spec##*:} ($dir)" >&2; exit 1; }
  paths+=("$dir")
done
(( ${#paths[@]} )) || { echo "nothing to export; run trackb.sh pull first" >&2; exit 1; }

mkdir -p "$OUT"
tarball="$OUT/trackb-results-$(date +%Y%m%d-%H%M).tar.gz"
tar -czf "$tarball" --exclude candidates.jsonl --exclude manifest.json --exclude '*.tmp' "${paths[@]}"
echo "$tarball ($(du -h "$tarball" | cut -f1))"
shasum -a 256 "$tarball"
echo "Import with: ops/trackb/import_results.sh $(basename "$tarball")"
