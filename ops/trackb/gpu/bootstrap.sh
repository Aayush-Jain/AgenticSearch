#!/usr/bin/env bash
# One-time setup of a Linux GPU host (x86_64 or aarch64, NVIDIA driver for CUDA 12.8+).
# Re-runnable; every step skips what is already done. Started by the controller (`trackb.sh bootstrap`),
# about 30-60 minutes, most of it the 11 GB wiki18 download and extraction.
#
#   1. uv, a Linux JDK 21 (pyserini), the T-Search tokenizer (search-svc snippets; pinned + sha256)
#   2. uv sync of every project from the repository lockfiles
#   3. openpipe-art[backend]==0.5.24 into training/.venv (CUDA torch from the PyTorch index)
#   4. wiki18-v1 (sid-search prepare-wiki18), then `sid-train check`: the box's index identity
#      must equal the one the opendev/opentrain gold passages were computed on
#   5. Qwen3-4B-Instruct-2507 weights into the HF cache
# Writes logs/trackb/bootstrap.json (versions, GPU) at the end.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source ops/trackb/gpu/box.env
mkdir -p logs/trackb tools models .cache

ART_VERSION=0.5.24
TOKENIZER_URL="https://huggingface.co/t-tech/T-Search/resolve/bf0b272e0f69921ec39040807336602758448099/tokenizer.json"
TOKENIZER_SHA256=06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523

step() { echo; echo "== $*"; }

step "GPU and disk"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free_gb=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4 / 1048576)}')
echo "free disk: ${free_gb} GB"
if (( free_gb < 120 )); then echo "need about 120 GB free (wiki18 25 GB, HF cache 10 GB, checkpoints, venvs)" >&2; exit 1; fi
if [[ -d data/bcp || -d data/eval/bcp || -e models/T-Search-Q5_K_M.gguf ]]; then
  echo "BrowseComp-Plus data or GGUF models found on the GPU box; they must never be here. Remove them." >&2; exit 1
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
for p in contracts services/search services/gateway orchestrator evaluation training; do
  echo "-- $p"; uv sync --project "$p" --python 3.12 --frozen --all-groups
done

step "OpenPipe ART $ART_VERSION into training/.venv"
if [[ -z ${UV_TORCH_BACKEND:-} ]]; then
  cuda_ver=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)
  case "$cuda_ver" in
    12.[89]*|1[3-9].*) UV_TORCH_BACKEND=cu128 ;;
    12.[67]*)          UV_TORCH_BACKEND=cu126 ;;
    12.[45]*)          UV_TORCH_BACKEND=cu124 ;;
    *)                 UV_TORCH_BACKEND=cu128 ;;
  esac
  echo "detected driver CUDA ${cuda_ver:-unknown} -> UV_TORCH_BACKEND=$UV_TORCH_BACKEND"
fi
if ! training/.venv/bin/python -c "import importlib.metadata as m, sys; sys.exit(m.version('openpipe-art') != '$ART_VERSION')" 2>/dev/null; then
  UV_TORCH_BACKEND="$UV_TORCH_BACKEND" uv pip install --python training/.venv/bin/python "openpipe-art[backend]==$ART_VERSION"
fi
training/.venv/bin/python -c "import art, torch; ok = torch.cuda.is_available(); print('art', getattr(art, '__version__', '?'), 'torch', torch.__version__, 'cuda', ok); raise SystemExit(0 if ok else 'torch.cuda.is_available() is False; check driver vs UV_TORCH_BACKEND')"

step "wiki18-v1"
if [[ ! -f data/wiki18/identity.json ]]; then
  uv run --project services/search --frozen sid-search prepare-wiki18
fi
cat data/wiki18/identity.json

step "Qwen3-4B-Instruct-2507 weights"
if [[ -z ${BASE_REVISION:-} && -f logs/trackb/bootstrap.json ]]; then
  BASE_REVISION=$(python3 -c "import json; print(json.load(open('logs/trackb/bootstrap.json')).get('base_revision') or '')" 2>/dev/null || true)
fi
base_path=$(BASE_REVISION="${BASE_REVISION:-}" training/.venv/bin/python -c "
import os
from huggingface_hub import snapshot_download
rev = os.environ.get('BASE_REVISION') or None
print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision=rev))")
echo "$base_path"
export BASE_REVISION=${base_path##*/}   # the snapshot directory is the commit; the f16 GGUF base uses it too

step "sid-train check"
"$SID_TRAIN" check | tee logs/trackb/check.json

training/.venv/bin/python - <<'EOF' > logs/trackb/bootstrap.json
import importlib.metadata as m, json, os, platform, subprocess, time
v = lambda p: m.version(p) if p in {d.metadata["Name"] for d in m.distributions()} else None
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print(json.dumps({"at": time.time(), "platform": platform.platform(), "gpu": gpu,
                  "base_model": "Qwen/Qwen3-4B-Instruct-2507", "base_revision": os.environ["BASE_REVISION"],
                  "packages": {p: v(p) for p in ("openpipe-art", "torch", "transformers", "peft", "unsloth", "vllm", "openai")}}, indent=2))
EOF
cat logs/trackb/bootstrap.json
echo; echo "bootstrap done. Next: ops/trackb/gpu/run.sh up, then run.sh stage smoke smoke --clean"
