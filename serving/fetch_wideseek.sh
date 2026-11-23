#!/usr/bin/env bash
# Downloads WideSeek-R1-4B (safetensors, pinned revision, Apache-2.0), verifies every file against
# the Hub, converts it to GGUF with the llama.cpp converter from the same build as tools/llama.cpp,
# quantizes it to Q8_0 and records it in serving/models.lock.
# Re-runnable: finished steps are skipped and curl resumes partial files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

REPO="WideSeek-R1/WideSeek-R1-4b"
REV="e32921455e24cfb2f57d85160b5254ce057eda7e"
LLAMA_BUILD="${LLAMA_BUILD:-b12521}"
QUANT="${QUANT:-Q8_0}"
HF_DIR="models/hf/WideSeek-R1-4b"
BF16="models/WideSeek-R1-4B-BF16.gguf"
OUT="models/WideSeek-R1-4B-$QUANT.gguf"

FILES=(config.json configuration.json generation_config.json model.safetensors.index.json
       tokenizer.json tokenizer_config.json vocab.json README.md)
for i in 1 2 3; do FILES+=("model-0000${i}-of-00003.safetensors"); done

if [ ! -f "$OUT" ]; then
  mkdir -p "$HF_DIR"
  for f in "${FILES[@]}"; do
    [ -f "$HF_DIR/$f.done" ] && continue
    echo ">> $REPO@$REV $f"
    curl -fL --retry 10 --retry-delay 10 -C - -o "$HF_DIR/$f" "https://huggingface.co/$REPO/resolve/$REV/$f"
    touch "$HF_DIR/$f.done"
  done
  if [ ! -f "$HF_DIR/verified.json" ]; then
    echo ">> verify against the Hub"
    python3 serving/write_models_lock.py --verify-source wideseek
  fi

  SRC="tools/llama.cpp-src-$LLAMA_BUILD"
  VENV="tools/convert-venv"
  if [ ! -f "$SRC/convert_hf_to_gguf.py" ] || [ ! -x "$VENV/bin/python" ]; then
    echo "run serving/fetch_searchswarm.sh first: it installs the converter ($SRC, $VENV)"; exit 1
  fi

  if [ ! -f "$BF16" ]; then
    echo ">> convert to BF16 GGUF"
    "$VENV/bin/python" "$SRC/convert_hf_to_gguf.py" "$HF_DIR" --outtype bf16 --outfile "$BF16.tmp"
    mv "$BF16.tmp" "$BF16"
  fi

  echo ">> quantize $QUANT"
  tools/llama.cpp/llama-quantize "$BF16" "$OUT.tmp" "$QUANT"
  mv "$OUT.tmp" "$OUT"
fi

if [ "${KEEP_INTERMEDIATE:-0}" != "1" ]; then
  rm -f "$BF16"
  rm -rf "$HF_DIR"/model-*.safetensors "$HF_DIR"/model-*.safetensors.done
fi
python3 serving/write_models_lock.py
echo ">> done: $OUT"
