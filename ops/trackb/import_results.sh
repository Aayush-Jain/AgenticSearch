#!/usr/bin/env bash
# On the M5 Pro Mac: unpack a bundle from ops/trackb/air/export_results.sh and rebuild the Track B
# research records here. Refuses any entry outside the Track B paths, so nothing else is overwritten.
#
#   ops/trackb/import_results.sh ~/Downloads/trackb-results-YYYYMMDD-HHMM.tar.gz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
tarball=${1:?tarball}

bad=$(tar -tzf "$tarball" | grep -Ev '^(research/experiments/track-b-[^/]*\.yaml|research/records/track-b-[^/]*|research/paper/generated/track-b-[^/]*|runs/track-b/.*|runs/track-b-r3-[^/]*(/.*)?|logs/trackb/[^/]*\.json)$' || true)
if [[ -n $bad ]]; then echo "refusing: entries outside the Track B paths:" >&2; echo "$bad" | head -20 >&2; exit 1; fi
if tar -tzf "$tarball" | grep -q '\.\./'; then echo "refusing: path with .." >&2; exit 1; fi

tar -xzf "$tarball"
echo "unpacked $(tar -tzf "$tarball" | wc -l | tr -d ' ') entries"
uv run --project evaluation --frozen sid-eval research record --match 'track-b-*'
ls -d runs/track-b/checkpoints/*/* 2>/dev/null | sed 's/^/adapter: /' || true
echo "Laptop scoring of an adapter: serving/lora_to_gguf.sh MODEL STEP, then serving/start_qwen_lora.sh (docs/track-b/README.md)"
