#!/usr/bin/env bash
# Build one portable tarball of everything a Track B controller host (and through it the GPU host)
# needs for Track B, excluding local weights, indexes, logs, and evaluation-only benchmark data.
#
#   ops/trackb/pack_bundle.sh [--out DIR] [--with-git]
#
# Included: code, configs, ops, docs, research/, AGENTS.md, CLAUDE.md, .cursor/rules, serving scripts, the prepared open
# datasets (data/eval/opendev, data/eval/opentrain) and their slices.
# Excluded: GGUF models and models/hf, tools/ (local binaries), every BrowseComp-Plus file under data/,
# the Wikipedia index (the GPU host downloads its own; `sid-train check` compares the identities),
# runs/, logs/, virtualenvs and caches. .git only with --with-git.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

OUT="."
GIT=0
while (( $# )); do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --with-git) GIT=1; shift ;;
    *) sed -n '2,12p' "$0"; exit 1 ;;
  esac
done

for d in data/eval/opendev data/eval/opentrain; do
  [[ -f $d/dataset.json ]] || { echo "$d is not prepared: run make data-trackb first" >&2; exit 1; }
done
for s in configs/slices/opendev.json configs/slices/opentrain.json; do
  [[ -f $s ]] || { echo "$s missing: run make data-trackb first" >&2; exit 1; }
done
[[ -f data/wiki18/identity.json ]] || { echo "data/wiki18/identity.json missing: the datasets need the index identity" >&2; exit 1; }
ls research/experiments/track-b-*.yaml >/dev/null 2>&1 || { echo "write the Track B design files first (research/experiments/track-b-*.yaml)" >&2; exit 1; }

items=(contracts services orchestrator evaluation training configs ops docs research serving Makefile README.md
       process-compose.yaml .gitignore AGENTS.md CLAUDE.md .cursor/rules data/eval/opendev data/eval/opentrain)
(( GIT )) && items+=(.git)
present=(); for p in "${items[@]}"; do [[ -e $p ]] && present+=("$p"); done

mkdir -p "$OUT"
tarball="$OUT/AgenticSearch-bundle-$(date +%Y%m%d-%H%M).tar.gz"
tar -czf "$tarball" --exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache \
  --exclude .mypy_cache --exclude .DS_Store --exclude 'ops/trackb/host/remote.env' --exclude 'ops/colab/rclone.conf' --exclude '*.gguf' "${present[@]}"

leaks=$(tar -tzf "$tarball" | grep -E '(^|/)data/(bcp|eval/bcp)(/|$)|\.gguf$|(^|/)tools/|(^|/)\.venv/' || true)
if [[ -n $leaks ]]; then rm -f "$tarball"; echo "refusing: excluded files in the pack:" >&2; echo "$leaks" | head >&2; exit 1; fi
echo "$tarball ($(du -h "$tarball" | cut -f1), $(tar -tzf "$tarball" | wc -l | tr -d ' ') entries)"
shasum -a 256 "$tarball"
echo "Unpack with: mkdir AgenticSearch && tar -xzf $(basename "$tarball") -C AgenticSearch, then see docs/track-b/README.md"
