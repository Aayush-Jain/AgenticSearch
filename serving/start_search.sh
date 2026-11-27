#!/usr/bin/env bash
# search-svc: Pyserini BM25 over the frozen corpora in configs/corpora.yaml.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a; source serving/serving.env; set +a

export JAVA_HOME="${JAVA_HOME:-$ROOT/tools/jdk/Contents/Home}"
export SID_SEARCH_PORT="$SEARCH_PORT"
exec uv run --project services/search --frozen sid-search serve
