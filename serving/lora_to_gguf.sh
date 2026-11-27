#!/usr/bin/env bash
# Local host or Colab VM (ops/colab/vm/bootstrap.sh and rows.sh call it there): turn a Track B LoRA
# checkpoint (imported with ops/trackb/import_results.sh, pushed to Colab by ops/colab/colab.sh) into a
# small GGUF adapter for llama-server --lora, and build the f16 base it applies to (once).
#
#   serving/lora_to_gguf.sh tb-r2a 180      -> models/lora/tb-r2a@180-F16.gguf
#   serving/lora_to_gguf.sh --base-only     -> models/Qwen3-4B-Instruct-2507-F16.gguf
#
# The base is converted from Qwen/Qwen3-4B-Instruct-2507 at the revision the GPU host trained on
# (base_revision in logs/trackb/bootstrap.json; QWEN_REV overrides), not from Track A's Q8_0, so
# GGUF scores stay close to the trained weights. Converters come from the llama.cpp source of
# the bundled build (tools/llama.cpp-src-b12521, tools/convert-venv; serving/fetch_searchswarm.sh
# installs them locally, ops/colab/vm/bootstrap.sh on Colab).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi; }

SRC=tools/llama.cpp-src-${LLAMA_BUILD:-b12521}
VENV=tools/convert-venv
REPO=Qwen/Qwen3-4B-Instruct-2507
HF_DIR=models/hf/Qwen3-4B-Instruct-2507
BASE=models/Qwen3-4B-Instruct-2507-F16.gguf
[[ -f $SRC/convert_lora_to_gguf.py && -x $VENV/bin/python ]] || { echo "converter missing: run serving/fetch_searchswarm.sh (Colab: ops/colab/vm/bootstrap.sh)" >&2; exit 1; }

REV=${QWEN_REV:-}
if [[ -z $REV && -f logs/trackb/bootstrap.json ]]; then
  REV=$("$VENV/bin/python" -c "import json; print(json.load(open('logs/trackb/bootstrap.json')).get('base_revision') or '')")
fi
[[ -n $REV ]] || { echo "set QWEN_REV (the GPU box's base_revision from logs/trackb/bootstrap.json)" >&2; exit 1; }

if [[ ! -f $BASE ]]; then
  echo ">> $REPO@$REV -> $BASE"
  "$VENV/bin/python" -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" "$REPO" "$REV" "$HF_DIR"
  "$VENV/bin/python" "$SRC/convert_hf_to_gguf.py" "$HF_DIR" --outtype f16 --outfile "$BASE.tmp"
  mv "$BASE.tmp" "$BASE"
  echo "$REV" > "$HF_DIR/REVISION"
  # The adapter converter needs only the config and tokenizer files.
  [[ ${KEEP_INTERMEDIATE:-0} == 1 ]] || rm -f "$HF_DIR"/model-*.safetensors "$HF_DIR"/model.safetensors
fi
[[ "$(cat "$HF_DIR/REVISION" 2>/dev/null)" == "$REV" ]] || { echo "$BASE was built from another revision than $REV" >&2; exit 1; }
[[ ${1:-} == --base-only ]] && { sha256 "$BASE"; exit 0; }

model=${1:?model (tb-r2a, tb-r2b, tb-r2c)}; step=${2:?step}
adapter=runs/track-b/checkpoints/$model/$(printf '%04d' "$step")
[[ -f $adapter/adapter_config.json ]] || { echo "no adapter at $adapter (pull or import checkpoint first)" >&2; exit 1; }
out=models/lora/$model@$step-F16.gguf
mkdir -p models/lora
"$VENV/bin/python" "$SRC/convert_lora_to_gguf.py" --base "$HF_DIR" --outtype f16 --outfile "$out.tmp" "$adapter"
mv "$out.tmp" "$out"
sha256 "$out"
