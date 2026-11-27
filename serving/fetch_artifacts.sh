#!/usr/bin/env bash
# Downloads pinned serving artifacts into models/ and tools/. Re-runnable: curl resumes partial files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p models tools

LLAMA_BUILD="${LLAMA_BUILD:-b12521}"
TSEARCH_REPO="t-tech/T-Search-GGUF"
TSEARCH_REV="5e5a39987b20533c6bf09ca10d3c0c6e81eae067"
TSEARCH_FILE="${TSEARCH_FILE:-T-Search-Q5_K_M.gguf}"
TOKENIZER_REPO="t-tech/T-Search"
TOKENIZER_REV="bf0b272e0f69921ec39040807336602758448099"
COORD_REPO="unsloth/Qwen3-4B-Instruct-2507-GGUF"
COORD_REV="a06e946bb6b655725eafa393f4a9745d460374c9"
COORD_FILE="${COORD_FILE:-Qwen3-4B-Instruct-2507-Q8_0.gguf}"

hf_get() {  # repo rev file dest
  echo ">> $1@$2 $3"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$4" "https://huggingface.co/$1/resolve/$2/$3"
}

if [ ! -x "tools/llama.cpp/llama-server" ]; then
  echo ">> llama.cpp $LLAMA_BUILD"
  curl -fL --retry 5 -o "tools/llama-$LLAMA_BUILD.tar.gz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-$LLAMA_BUILD-bin-macos-arm64.tar.gz"
  rm -rf tools/llama.cpp.tmp && mkdir -p tools/llama.cpp.tmp
  tar -xzf "tools/llama-$LLAMA_BUILD.tar.gz" -C tools/llama.cpp.tmp
  bindir="$(dirname "$(find tools/llama.cpp.tmp -name llama-server -type f | head -1)")"
  rm -rf tools/llama.cpp && mv "$bindir" tools/llama.cpp && rm -rf tools/llama.cpp.tmp
  xattr -dr com.apple.quarantine tools/llama.cpp 2>/dev/null || true
fi

if [ ! -x "tools/jdk/Contents/Home/bin/java" ] && [ ! -x "tools/jdk/bin/java" ]; then
  echo ">> Temurin JDK 21"
  curl -fL --retry 5 -o tools/jdk21.tar.gz \
    "https://api.adoptium.net/v3/binary/latest/21/ga/mac/aarch64/jdk/hotspot/normal/eclipse"
  rm -rf tools/jdk.tmp && mkdir -p tools/jdk.tmp
  tar -xzf tools/jdk21.tar.gz -C tools/jdk.tmp
  rm -rf tools/jdk && mv tools/jdk.tmp/* tools/jdk && rm -rf tools/jdk.tmp
fi

hf_get "$TOKENIZER_REPO" "$TOKENIZER_REV" tokenizer.json models/tsearch-tokenizer.json
hf_get "$COORD_REPO" "$COORD_REV" "$COORD_FILE" "models/$COORD_FILE"
hf_get "$TSEARCH_REPO" "$TSEARCH_REV" "$TSEARCH_FILE" "models/$TSEARCH_FILE"
echo ">> done"
