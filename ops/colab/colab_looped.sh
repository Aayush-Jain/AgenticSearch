#!/usr/bin/env bash
# Local controller for the Looped Qwen3 MuSiQue Colab A100 experiment.
# Isolates session, Drive path, and logs from historical Track B runs.
#
#   colab_looped.sh new                    provision A100-80GB (falls back to A100-40GB if 80GB unavailable)
#   colab_looped.sh push                   push code, musique-loop splits, musique docs.jsonl, rclone.conf
#   colab_looped.sh bootstrap              install deps, build musique-v1 (2s), restore Drive state + 0060 + vLLM nightly
#   colab_looped.sh up | down              start/stop search-svc (:8100) and gateway (:8200)
#   colab_looped.sh run [stage]            launch pipeline.py detached (all | filter-rl | gen-sft | arm2 | arm3 | eval)
#   colab_looped.sh status                 live pipeline progress, GPU, Drive sync, CU balance
#   colab_looped.sh logs [N]               tail live pipeline log
#   colab_looped.sh pull                   pull loop-exp state/logs locally and render dashboard_looped.html
#   colab_looped.sh release                sync Drive, pull locally, stop VM (0 CU burn)
#   colab_looped.sh ssh [CMD...]           run command on VM
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
SESSION=${COLAB_SESSION:-trackb-looped}
GPU=${COLAB_GPU:-A100}
HIGH_MEM=${COLAB_HIGH_MEM:-1}
KEY=${COLAB_KEY:-$HOME/.ssh/colab_ed25519}
HOLD_IDLE_MIN=${HOLD_IDLE_MIN:-40}
DRIVE_REMOTE=${DRIVE_REMOTE:-gdrive:AgenticSearch-TrackB}
RCLONE_CONF=ops/colab/rclone.conf
DIR=/content/AgenticSearch
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")

mkdir -p logs/colab-looped logs/trackb runs/track-b/loop-exp
SSH_CONFIG="$ROOT/logs/colab-looped/ssh_config"
cat > "$SSH_CONFIG" <<EOF
Host colab-looped
  User root
  ProxyCommand $COLAB ssh --proxy-mode -s $SESSION -i $KEY
  IdentityFile $KEY
  IdentitiesOnly yes
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  LogLevel ERROR
  ServerAliveInterval 30
  ControlMaster auto
  ControlPath $HOME/.ssh/cm-colab-$SESSION
  ControlPersist 120
EOF
SSH=(ssh -F "$SSH_CONFIG" colab-looped)
drop_ssh() { ssh -F "$SSH_CONFIG" -O exit colab-looped 2>/dev/null || true; }
RSYNC=(rsync -rlptz -e "ssh -F $SSH_CONFIG")

vm() {
  local q; q=$(printf '%q ' "$@")
  "${SSH[@]}" "cd $DIR && DRIVE_REMOTE=$(printf '%q' "$DRIVE_REMOTE") $q"
}

hold() {
  local pid; pid=$(cat logs/colab-looped/hold.pid 2>/dev/null || true)
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then return 0; fi
  { echo "MAX_IDLE_MIN = $HOLD_IDLE_MIN"; cat ops/colab/hold.py; } > logs/colab-looped/hold.cell.py
  nohup "$COLAB" exec -s "$SESSION" --timeout 0 -f logs/colab-looped/hold.cell.py >> logs/colab-looped/hold.log 2>&1 < /dev/null &
  echo $! > logs/colab-looped/hold.pid
}

cmd_new() {
  [[ -f $KEY ]] || ssh-keygen -t ed25519 -N "" -f "$KEY" -C "colab-$SESSION"
  drop_ssh
  if [[ -f logs/colab-looped/hold.pid ]]; then
    kill "$(cat logs/colab-looped/hold.pid)" 2>/dev/null || true
    rm -f logs/colab-looped/hold.pid
  fi
  local flags=(--gpu "$GPU")
  [[ $HIGH_MEM == 1 ]] && flags+=(--high-mem)
  if ! "$COLAB" new -s "$SESSION" "${flags[@]}"; then
    if [[ $HIGH_MEM == 1 ]]; then
      echo "high-mem A100 unavailable; retrying standard A100..."
      "$COLAB" new -s "$SESSION" --gpu "$GPU"
    else
      exit 1
    fi
  fi
  local name; name=$("${SSH[@]}" nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)
  echo "VM $SESSION: $name"
  hold
}

cmd_push() {
  local excl=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .mypy_cache
              --exclude .DS_Store --exclude remote.env --exclude rclone.conf --exclude bcp.json)
  local top=(contracts services orchestrator evaluation training configs ops docs Makefile README.md AGENTS.md .gitignore)
  "${SSH[@]}" "mkdir -p $DIR/data/eval/musique-loop $DIR/data/musique/collection $DIR/research/experiments $DIR/logs/colab $DIR/logs/trackb"
  local present=(); for p in "${top[@]}"; do [[ -e $p ]] && present+=("$p"); done
  "${RSYNC[@]}" --delete "${excl[@]}" "${present[@]}" "colab-looped:$DIR/"
  "${RSYNC[@]}" --delete data/eval/musique-loop/ "colab-looped:$DIR/data/eval/musique-loop/"
  "${RSYNC[@]}" data/musique/collection/docs.jsonl "colab-looped:$DIR/data/musique/collection/"
  "${RSYNC[@]}" data/musique/identity.json "colab-looped:$DIR/data/musique/local_identity.json"
  local designs=(research/experiments/track-b-*.yaml)
  [[ -e ${designs[0]} ]] && "${RSYNC[@]}" "${designs[@]}" "colab-looped:$DIR/research/experiments/"
  if [[ -f $RCLONE_CONF ]]; then
    "${SSH[@]}" "mkdir -p /root/.config/rclone && chmod 700 /root/.config/rclone"
    "${RSYNC[@]}" "$RCLONE_CONF" "colab-looped:/root/.config/rclone/rclone.conf"
    "${SSH[@]}" "chmod 600 /root/.config/rclone/rclone.conf"
  fi
  vm bash -c 'test ! -e data/bcp && test ! -e data/eval/bcp && ! ls models/*.gguf >/dev/null 2>&1' \
    || { echo "BCP or GGUF found on Colab VM!" >&2; exit 1; }
  echo "pushed to $SESSION:$DIR"
}

cmd_bootstrap() {
  vm bash -lc '
    set -euo pipefail
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    mkdir -p tools models logs/trackb data/musique

    # Restore rclone, cached wiki18/JDK/HF weights (if present), base 0060, and any prior loop-exp progress
    ops/colab/vm/drive_sync.sh install-rclone || true
    ops/colab/vm/drive_sync.sh cache-restore || true
    ops/colab/vm/looped_sync.sh restore

    # Ensure JDK 21 for Pyserini Lucene
    if [[ ! -x tools/jdk/bin/java ]]; then
      arch=$(uname -m); [[ $arch == x86_64 ]] && arch=x64
      curl -fL --retry 5 -o tools/jdk21-linux.tar.gz "https://api.adoptium.net/v3/binary/latest/21/ga/linux/$arch/jdk/hotspot/normal/eclipse"
      rm -rf tools/jdk.tmp && mkdir -p tools/jdk.tmp && tar -xzf tools/jdk21-linux.tar.gz -C tools/jdk.tmp
      rm -rf tools/jdk && mv tools/jdk.tmp/* tools/jdk && rm -rf tools/jdk.tmp tools/jdk21-linux.tar.gz
    fi
    export JAVA_HOME="$PWD/tools/jdk"
    export PATH="$JAVA_HOME/bin:$PATH"

    # T-Search tokenizer for search-svc snippet bounds
    TOKENIZER_URL="https://huggingface.co/t-tech/T-Search/resolve/bf0b272e0f69921ec39040807336602758448099/tokenizer.json"
    TOKENIZER_SHA256=06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523
    if [[ "$(sha256sum models/tsearch-tokenizer.json 2>/dev/null | cut -d" " -f1)" != "$TOKENIZER_SHA256" ]]; then
      curl -fL --retry 5 -o models/tsearch-tokenizer.json "$TOKENIZER_URL"
      echo "$TOKENIZER_SHA256  models/tsearch-tokenizer.json" | sha256sum -c -
    fi

    # Sync lightweight service venvs (search + gateway)
    for p in contracts services/search services/gateway orchestrator evaluation; do
      uv sync --project "$p" --python 3.12 --frozen
    done

    # Build dedicated musique-v1 Lucene index from pushed docs.jsonl (~2s!)
    if [[ ! -f data/musique/identity.json ]] || ! ls data/musique/index/segments_* >/dev/null 2>&1; then
      services/search/.venv/bin/python -m pyserini.index.lucene \
        --collection JsonCollection \
        --input data/musique/collection \
        --index data/musique/index \
        --generator DefaultLuceneDocumentGenerator \
        --threads 8 \
        --storeRaw
      services/search/.venv/bin/sid-search build-registry musique-v1
      services/search/.venv/bin/sid-search identity musique-v1
    fi

    # Clean vLLM nightly + PyTorch training venv (zero C++ compile; exact commit a639e3ca1!)
    if [[ ! -x /content/vllm-loop-venv/bin/python ]]; then
      uv venv /content/vllm-loop-venv --python 3.12
      uv pip install --python /content/vllm-loop-venv/bin/python --prerelease=allow \
        --extra-index-url https://wheels.vllm.ai/nightly \
        vllm peft safetensors httpx pyyaml uvicorn pydantic
    fi
    uv pip install --python /content/vllm-loop-venv/bin/python --no-deps -e contracts -e orchestrator -e evaluation -e training
    uv pip install --python /content/vllm-loop-venv/bin/python langgraph langgraph-checkpoint-sqlite aiosqlite pyarrow
    # Overlay our verified LoopedQwen3ForCausalLM into vLLM site-packages
    VLLM_MODELS=$(/content/vllm-loop-venv/bin/python -c "import vllm.model_executor.models as m, pathlib; print(pathlib.Path(m.__file__).parent)")
    cp training/src/sid_train/looped/_qwen3_looped_vllm.py "$VLLM_MODELS/qwen3_looped.py"
    /content/vllm-loop-venv/bin/python -c "
import pathlib
reg = pathlib.Path(\"$VLLM_MODELS/registry.py\")
txt = reg.read_text()
entry = \"    \\\"LoopedQwen3ForCausalLM\\\": (\\\"qwen3_looped\\\", \\\"LoopedQwen3ForCausalLM\\\"),\\n\"
if \"LoopedQwen3ForCausalLM\" not in txt:
    anchor = \"    \\\"Qwen3ForCausalLM\\\": (\\\"qwen3\\\", \\\"Qwen3ForCausalLM\\\"),\\n\"
    reg.write_text(txt.replace(anchor, entry + anchor, 1))
"
    /content/vllm-loop-venv/bin/python -c "import torch, vllm, transformers, peft; from vllm import ModelRegistry; assert \"LoopedQwen3ForCausalLM\" in ModelRegistry.get_supported_archs(); print(\"BOOTSTRAP OK:\", torch.__version__, vllm.__version__, transformers.__version__, peft.__version__)"
  '
}

cmd_up() {
  vm bash -lc '
    set -euo pipefail
    ROOT="$PWD"
    source ops/trackb/gpu/box.env
    mkdir -p logs/trackb/pids

    # Start search-svc (:8100) serving musique-v1 (+ wiki18-v1 if cached)
    if ! curl -sf http://127.0.0.1:8100/healthz >/dev/null 2>&1; then
      nohup services/search/.venv/bin/sid-search serve >> logs/trackb/search.log 2>&1 < /dev/null &
      echo $! > logs/trackb/pids/search.pid
      for _ in $(seq 1 60); do curl -sf http://127.0.0.1:8100/healthz >/dev/null && break; sleep 2; done
    fi
    echo "search-svc corpora: $(curl -sf http://127.0.0.1:8100/corpora | head -c 300)"

    # Start gateway (:8200); it waits cleanly for :8300/health once pipeline starts vLLM
    if [[ -f logs/trackb/pids/gateway.pid ]] && kill -0 "$(cat logs/trackb/pids/gateway.pid)" 2>/dev/null; then
      echo "gateway already running"
    else
      nohup services/gateway/.venv/bin/sid-gateway >> logs/trackb/gateway.log 2>&1 < /dev/null &
      echo $! > logs/trackb/pids/gateway.pid
      sleep 2
      echo "gateway started (pid $(cat logs/trackb/pids/gateway.pid))"
    fi
  '
}

cmd_down() {
  vm bash -lc '
    for f in logs/trackb/pids/*.pid; do
      [[ -f $f ]] || continue
      kill "$(cat "$f")" 2>/dev/null || true
      rm -f "$f"
    done
    pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  '
}

cmd_run() {
  local stage=${1:-all}
  shift || true
  local extra; extra=$(printf '%q ' "$@")
  vm bash -lc "
    set -euo pipefail
    mkdir -p logs/trackb/pids
    if [[ -f logs/trackb/pids/stage.pid ]] && kill -0 \$(cat logs/trackb/pids/stage.pid) 2>/dev/null; then
      echo 'stage already running: '\$(cat logs/trackb/pids/stage.label) >&2; exit 1
    fi
    echo 'looped-$stage' > logs/trackb/pids/stage.label
    rm -f logs/trackb/pids/stage.exit
    CMD='ROOT=\"\$PWD\"; source ops/trackb/gpu/box.env; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PYTHONPATH=\"\$PWD/training/src:\$PWD/contracts/src:\$PWD/orchestrator/src:\$PWD/evaluation/src\"; /content/vllm-loop-venv/bin/python -m sid_train.looped.pipeline --stage $stage --base-ckpt /content/base_ckpt/0060 --vllm-python /content/vllm-loop-venv/bin/python --sync-cmd \"ops/colab/vm/looped_sync.sh save\" $extra'
    { setsid nohup bash -lc \"\$CMD; rc=\\\$?; echo \\\$rc > logs/trackb/pids/stage.exit; ops/colab/vm/looped_sync.sh save-wait || true; exit \\\$rc\" >> logs/trackb/looped_pipeline.log 2>&1 < /dev/null & echo \$! > logs/trackb/pids/stage.pid; }
    echo 'started looped-$stage (log logs/trackb/looped_pipeline.log)'
  "
}

cmd_pull() {
  mkdir -p runs/track-b/loop-exp logs/trackb
  "${RSYNC[@]}" --exclude 'optimizer.pt' --exclude '*.tmp' --exclude 'raw_candidates.jsonl' "colab-looped:$DIR/runs/track-b/loop-exp/" runs/track-b/loop-exp/ || true
  "${SSH[@]}" "cd $DIR && cat logs/trackb/loop_drive_sync.json 2>/dev/null || true" > logs/trackb/loop_drive_sync.json.tmp && [[ -s logs/trackb/loop_drive_sync.json.tmp ]] && mv logs/trackb/loop_drive_sync.json.tmp logs/trackb/loop_drive_sync.json || rm -f logs/trackb/loop_drive_sync.json.tmp
  "${SSH[@]}" "cd $DIR && tail -n 100 logs/trackb/looped_pipeline.log 2>/dev/null || true" > logs/trackb/looped_pipeline_tail.log || true
  local bal; bal=$("$COLAB" usage 2>/dev/null | sed -n 's/Current balance: \([0-9.]*\).*/\1/p' | head -1 || true)
  python3 -c "import json, time; from pathlib import Path; Path('logs/trackb/loop_cu_status.json').write_text(json.dumps({'balance': '${bal}', 'ts': time.time()}, indent=2) + '\n')"
  python3 ops/colab/render_looped_dashboard.py
}

cmd_status() {
  vm bash -lc '
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
    echo "== stage =="
    if [[ -f logs/trackb/pids/stage.pid ]]; then
      pid=$(cat logs/trackb/pids/stage.pid)
      if kill -0 "$pid" 2>/dev/null; then echo "RUNNING $(cat logs/trackb/pids/stage.label) (pid $pid)"
      else echo "EXITED $(cat logs/trackb/pids/stage.label) rc=$(cat logs/trackb/pids/stage.exit 2>/dev/null || echo ?)"; fi
    else echo "no stage pid"; fi
    cat runs/track-b/loop-exp/pipeline_status.json 2>/dev/null || true
    tail -n 12 logs/trackb/looped_pipeline.log 2>/dev/null || true
  ' || echo "VM unreachable"
  "$COLAB" usage || true
}

cmd_release() {
  vm ops/colab/vm/looped_sync.sh save-wait || true
  cmd_pull || true
  cmd_down || true
  vm bash -c 'mkdir -p logs/colab && touch logs/colab/release' 2>/dev/null || true
  drop_ssh
  "$COLAB" stop -s "$SESSION" || true
  local pid; pid=$(cat logs/colab-looped/hold.pid 2>/dev/null || true)
  [[ -n $pid ]] && kill "$pid" 2>/dev/null || true
  rm -f logs/colab-looped/hold.pid
  echo "VM $SESSION synced, pulled, and released (0 CU burn)"
}

cmd=${1:-}; shift || true
case "$cmd" in
  new) cmd_new ;;
  push) cmd_push ;;
  bootstrap) cmd_bootstrap ;;
  up) cmd_up ;;
  down) cmd_down ;;
  run) cmd_run "$@" ;;
  pull) cmd_pull ;;
  status) cmd_status ;;
  logs) vm tail -n "${1:-60}" logs/trackb/looped_pipeline.log ;;
  release) cmd_release ;;
  ssh) if (( $# )); then vm "$@"; else ssh -t -F "$SSH_CONFIG" colab-looped "cd $DIR && exec bash -l"; fi ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
