#!/usr/bin/env bash
# Downloads SearchSwarm-30B-A3B (safetensors, pinned revision), verifies every file against the
# Hub, converts it to GGUF with the llama.cpp converter from the same build as tools/llama.cpp,
# quantizes it to Q5_K_M and records it in serving/models.lock.
# Re-runnable: finished steps are skipped and curl resumes partial files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

REPO="SearchSwarm/SearchSwarm-30B-A3B"
REV="3d9b3b649d89bf6ef901ef0a0b7a9b97e990cb22"
LLAMA_BUILD="${LLAMA_BUILD:-b12521}"
QUANT="${QUANT:-Q5_K_M}"
HF_DIR="models/hf/SearchSwarm-30B-A3B"
BF16="models/SearchSwarm-30B-A3B-BF16.gguf"
OUT="models/SearchSwarm-30B-A3B-$QUANT.gguf"

FILES=(added_tokens.json chat_template.jinja config.json merges.txt model.safetensors.index.json
       special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json README.md)
for i in $(seq -w 1 13); do FILES+=("model-000${i}-of-00013.safetensors"); done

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
    python3 serving/write_models_lock.py --verify-source searchswarm
  fi

  SRC="tools/llama.cpp-src-$LLAMA_BUILD"
  if [ ! -f "$SRC/convert_hf_to_gguf.py" ]; then
    echo ">> llama.cpp source $LLAMA_BUILD (converter)"
    curl -fL --retry 5 -o "tools/llama-src-$LLAMA_BUILD.tar.gz" \
      "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_BUILD.tar.gz"
    rm -rf "$SRC" && mkdir -p "$SRC"
    tar -xzf "tools/llama-src-$LLAMA_BUILD.tar.gz" -C "$SRC" --strip-components=1
  fi

  VENV="tools/convert-venv"
  if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" -r "$SRC/requirements/requirements-convert_hf_to_gguf.txt" \
      --extra-index-url https://download.pytorch.org/whl/cpu
    uv pip install --python "$VENV/bin/python" -e "$SRC/gguf-py"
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
