#!/usr/bin/env bash
# Setup of a fresh Colab VM for Track B's llama.cpp rows (T-Search rows 11-14, llama.cpp scores of the
# 4B rows). A Colab VM loses its disk when it is reclaimed, so this runs once per session; every step
# skips what is already done. Started by the controller (`ops/colab/colab.sh bootstrap`), about 30-45
# minutes: the 11 GB wiki18 download, the 25 GB T-Search GGUF and the llama.cpp CUDA build.
#
#   1. uv, a Linux JDK 21 (pyserini), the T-Search tokenizer (search-svc snippets; pinned + sha256)
#   2. uv sync of the serving and evaluation projects from the Mac-built locks (no training/, no ART)
#   3. llama.cpp at serving/models.lock's build, compiled with CUDA for this GPU; the converter venv
#   4. T-Search-Q5_K_M.gguf and Track A's Q8_0 coordinator (rows 11-12) at their pinned revisions, sha256
#      checked against serving/models.lock
#   5. wiki18-v1 (sid-search prepare-wiki18); its identity must equal the one opendev's gold passages
#      were computed on
#   6. the f16 Qwen3-4B base GGUF at the GPU box's base_revision (logs/trackb/bootstrap.json, pushed
#      by the controller; QWEN_REV overrides). Only rows 1-11 need it; until the box has run, rows 12-14 can.
# TSEARCH=0 skips step 4 (a session for 4B rows only). Writes logs/colab/bootstrap.json at the end.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/colab/vm/colab.env
mkdir -p logs/colab tools models .cache

TOKENIZER_URL="https://huggingface.co/t-tech/T-Search/resolve/bf0b272e0f69921ec39040807336602758448099/tokenizer.json"
TOKENIZER_SHA256=06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523

step() { echo; echo "== $(date -u +%FT%TZ) $*"; }

step "GPU and disk"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free_gb=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4 / 1048576)}')
echo "free disk: ${free_gb} GB"
if (( free_gb < 100 )); then echo "need about 100 GB free (T-Search 25 GB, wiki18 25 GB, f16 base 8 GB, venvs)" >&2; exit 1; fi
if [[ -e data/bcp || -e data/eval/bcp ]]; then
  echo "BrowseComp-Plus data found on the Colab VM; it must never be here. Remove it." >&2; exit 1
fi

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

step "JDK 21"
if [[ ! -x tools/jdk/bin/java ]]; then
  arch=$(uname -m); [[ $arch == x86_64 ]] && arch=x64
  curl -fL --retry 5 -o tools/jdk21-linux.tar.gz "https://api.adoptium.net/v3/binary/latest/21/ga/linux/$arch/jdk/hotspot/normal/eclipse"
  rm -rf tools/jdk.tmp && mkdir -p tools/jdk.tmp && tar -xzf tools/jdk21-linux.tar.gz -C tools/jdk.tmp
  rm -rf tools/jdk && mv tools/jdk.tmp/* tools/jdk && rm -rf tools/jdk.tmp tools/jdk21-linux.tar.gz
fi
tools/jdk/bin/java -version 2>&1 | head -1

step "T-Search tokenizer (search-svc snippet bounds)"
if [[ "$(sha256sum models/tsearch-tokenizer.json 2>/dev/null | cut -d' ' -f1)" != "$TOKENIZER_SHA256" ]]; then
  curl -fL --retry 5 -o models/tsearch-tokenizer.json "$TOKENIZER_URL"
  echo "$TOKENIZER_SHA256  models/tsearch-tokenizer.json" | sha256sum -c -
fi

step "project environments"
for p in contracts services/search services/gateway orchestrator evaluation; do
  echo "-- $p"; uv sync --project "$p" --python 3.12 --frozen
done

step "llama.cpp $LLAMA_BUILD (CUDA)"
if [[ ! -f $LLAMA_SRC/CMakeLists.txt ]]; then
  curl -fL --retry 5 -o "tools/llama-src-$LLAMA_BUILD.tar.gz" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_BUILD.tar.gz"
  rm -rf "$LLAMA_SRC" && mkdir -p "$LLAMA_SRC"
  tar -xzf "tools/llama-src-$LLAMA_BUILD.tar.gz" -C "$LLAMA_SRC" --strip-components=1
  rm -f "tools/llama-src-$LLAMA_BUILD.tar.gz"
fi
if [[ ! -x $LLAMA_BIN_DIR/llama-server ]]; then
  # native: kernels for this VM's GPU only, a few minutes instead of every architecture.
  cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build "$LLAMA_SRC/build" --config Release -j "$(nproc)" --target llama-server
fi
"$LLAMA_BIN_DIR/llama-server" --version 2>&1 | tail -2
if [[ ! -x tools/convert-venv/bin/python ]]; then
  uv venv --python 3.12 tools/convert-venv
  uv pip install --python tools/convert-venv/bin/python -r "$LLAMA_SRC/requirements/requirements-convert_hf_to_gguf.txt" \
    --extra-index-url https://download.pytorch.org/whl/cpu
  uv pip install --python tools/convert-venv/bin/python -e "$LLAMA_SRC/gguf-py"
fi

lock_field() {  # ROLE FIELD: a value from serving/models.lock
  python3 -c "import json,sys; a=[x for x in json.load(open('serving/models.lock'))['artifacts'] if x['role']==sys.argv[1]][0]; print(a[sys.argv[2]])" "$1" "$2"
}

fetch_locked() {  # ROLE: download a serving/models.lock artifact at its revision; the sha256 is checked once
  local path want stamp=logs/colab/.$1-verified
  path=$(lock_field "$1" path); want=$(lock_field "$1" sha256)
  if [[ ! -f $path || "$(cat "$stamp" 2>/dev/null)" != "$want" ]]; then
    curl -fL --retry 5 --retry-delay 5 -C - -o "$path" \
      "https://huggingface.co/$(lock_field "$1" repo)/resolve/$(lock_field "$1" revision)/$(lock_field "$1" file)"
    echo "$want  $path" | sha256sum -c -
    echo "$want" > "$stamp"
  fi
  ls -la "$path"
}

if [[ ${TSEARCH:-1} == 1 ]]; then
  step "T-Search GGUF and Track A's coordinator"
  fetch_locked tsearch
  fetch_locked coordinator
  [[ $(lock_field coordinator path) == "$COORD_Q8" ]] || { echo "colab.env COORD_Q8 differs from serving/models.lock" >&2; exit 1; }
fi

step "wiki18-v1"
if [[ ! -f data/wiki18/identity.json ]]; then
  uv run --project services/search --frozen sid-search prepare-wiki18
fi
uv run --project evaluation --frozen python - <<'EOF'
import json, sys
ident = json.load(open("data/wiki18/identity.json"))
corpus = json.load(open("data/eval/opendev/dataset.json")).get("corpus") or {}
keys = ("index_fingerprint", "registry_sha256", "titles_sha256")
bad = [k for k in keys if corpus.get(k) != ident.get(k)]
print(json.dumps({k: ident.get(k) for k in keys}, indent=2))
sys.exit(f"wiki18 identity differs from opendev's ({bad}); the gold passages would not match" if bad else 0)
EOF

step "f16 Qwen3-4B base"
if [[ -n ${QWEN_REV:-} || -f logs/trackb/bootstrap.json ]]; then
  serving/lora_to_gguf.sh --base-only
else
  echo "no base revision yet (logs/trackb/bootstrap.json comes from the GPU box via the Air): rows 12-14 only"
fi

LLAMA_VERSION=$("$LLAMA_BIN_DIR/llama-server" --version 2>&1 | tail -2 | tr '\n' ' ') \
uv run --project evaluation --frozen python - <<'EOF' > logs/colab/bootstrap.json
import json, os, platform, subprocess, time
from pathlib import Path
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
rev = Path("models/hf/Qwen3-4B-Instruct-2507/REVISION")
print(json.dumps({"at": time.time(), "platform": platform.platform(), "gpu": gpu,
                  "llama_cpp": os.environ["LLAMA_VERSION"].strip(),
                  "tsearch_verified": Path("logs/colab/.tsearch-verified").exists(),
                  "coordinator_verified": Path("logs/colab/.coordinator-verified").exists(),
                  "base_f16_revision": rev.read_text().strip() if rev.exists() else None,
                  "wiki18": json.load(open("data/wiki18/identity.json"))}, indent=2))
EOF
cat logs/colab/bootstrap.json
echo; echo "bootstrap done. Next: ops/colab/colab.sh rows --rows 12 --slice ckpt100 --dry-run, then without --dry-run"
