# Track B: Team-Reward RL of Qwen3-4B Search Swarms (Runbook)

Operational guide for Track B. Repo-wide invariants are in `AGENTS.md`; background design rationale is in `research/experiment_plan.md` (Track B section). Track A (`T-Search` swarms on BrowseComp-Plus) is independent and untouched by Track B.

## What Is Trained

`Qwen/Qwen3-4B-Instruct-2507` with a rank-32 LoRA (`alpha = 64`), trained with GRPO (`OpenPipe ART 0.5.24`) on one **shared team reward**:
team Recall@10 of the RRF-fused ranking against gold passages, minus `0.1 x` the episode's malformed tool-call share. Every agent's own sampled tokens enter the loss; prompts, tool outputs, and received messages are masked out.

| Arm | What | Config (`configs/trackb.yaml`) |
|---|---|---|
| `R0` | untrained baselines: pool filter, bring-up checks, temperature sweep, reference rows | `r0` |
| `R1` | `R2a` warm start (fork-hinted episodes, hint stripped, 1 SFT epoch) | `r1` -> model `tb-r2a` |
| `R2a` | decentralised swarm with context-forking and messaging (`TB-swarm`) | `r2a`, continues `tb-r2a` |
| `R2b` | decentralised context-forking without `message`/`wait` (`TB-nomsg`), forked from `R1` | `r2b` -> `tb-r2b` |
| `R2c` warm | warm start of the central coordinator pipeline | `r2c-warm` -> `tb-r2c` |
| `R2c` | trained central coordinator + 3+1 searchers, all 4B (`TB-coord`) | `r2c`, continues `tb-r2c` |
| `R2s` | dedicated single-agent GRPO (`TB-single`, `--no-warm-start`) + fixed-width `TB-width3` / `TB-width` RRF ablations | `r2s` -> `tb-r2s` |
| `R3` | confirmatory multi-sample evaluation on `opendev` | `ops/trackb/gpu/r3.sh` |

Data is strictly open: `opentrain` (`HotpotQA`, `MuSiQue`, `2WikiMultiHopQA` train; pool of 5,000, filtered in `R0` to 1,449) and `opendev` (500 dev questions; `ckpt100` = first 100) over 2018 Wikipedia DPR 100-word passages with BM25 (`wiki18-v1`). **Track B uses zero BrowseComp-Plus data.**

## Host Roles

| Host Role | Responsibilities | Never |
|---|---|---|
| Local controller host | implementation, unit tests, dataset prep, SSH/Colab orchestration, sha256 checkpoint verification, research records | sends BCP data, GGUF models, `tools/`, venvs, or credentials to remote hosts |
| Linux GPU host (e.g. A100 40GB/80GB) | OpenPipe ART (`vLLM` + PyTorch LoRA trainer), `search-svc` (`wiki18-v1`), gateway, RL stages, checkpoint evaluations, `R3` | receives BCP data, GGUF models, `tools/`, or local venvs |
| Colab GPU VM (A100 80GB/40GB) | (a) `llama.cpp` rows (`ops/colab/colab.sh`: `T-Search` rows 11–14 and GGUF LoRA scores) or (b) Drive-synced RL sessions (`ops/colab/colab_rl.sh`) | receives BCP data |

## Code Map

| Path | Role |
|---|---|
| `configs/trackb.yaml` | every arm and hyperparameter; frozen per arm in `runs/track-b/<arm>/config.json` |
| `training/src/sid_train/` | `sid-train`: `art_api.py` (the only ART import), `runtime.py` (live policy, proxy, clock), `rollout.py`, `trajectory.py`, `reward.py`, `warmstart.py`, `train.py`, `evaluate.py`, `prune.py`, `smoke.py`, `cli.py` |
| `configs/agents/qwen4b-tb*.yaml`, `configs/prompts/trackb/` | 4B agent profiles and prompts |
| `configs/variants.yaml` (`TB-*`) | Track B variants (`TB-single`, `TB-width3`, `TB-width`, `TB-swarm`, `TB-nomsg`, `TB-coord`) |
| `ops/trackb/gpu/` | GPU host scripts: `box.env`, `bootstrap.sh`, `run.sh`, `status.sh`, `serve_vllm.sh`, `r3.sh` |
| `ops/trackb/host/` | SSH controller scripts: `trackb.sh`, `remote.env.example`, `export_results.sh`, `com.sid.trackb.pull.plist` |
| `ops/trackb/pack_bundle.sh`, `ops/trackb/import_results.sh` | portable code/data bundle and results import helpers |
| `ops/colab/` | Colab controllers: `colab_rl.sh` (Drive-synced RL), `colab.sh` (`llama.cpp` rows), `hold.py`, `render_dashboard.py`, `vm/` |
| `serving/lora_to_gguf.sh`, `serving/start_qwen_lora.sh` | GGUF conversion and `llama-server` LoRA serving |
| `research/experiments/track-b-*.yaml` | experiment design files (written before every launch) |

How one training step works: `sid-train` opens ART's `LocalBackend` with the arm's model, starts the **policy proxy** on `:8300` (mapping `tb-policy` to ART's newest `<model>@<step>` and overriding evaluation temperature), runs 8 questions × 4 attempts through the gateway (32 episodes in flight), scores them, builds one trajectory per episode, calls `backend.train`, and advances the proxy. Every 20 steps it evaluates on `ckpt100`.

## 1. Local Dataset Preparation

```bash
make sync && make test
# Ensure Java 21 (tools/jdk or JAVA_HOME) and models/tsearch-tokenizer.json exist (see root README.md)
uv run --project services/search --frozen sid-search prepare-wiki18
serving/start_search.sh &
until curl -sf http://127.0.0.1:8100/corpora | grep -q wiki18-v1; do sleep 2; done
uv run --project evaluation --frozen sid-eval prepare opendev opentrain
```

## 2. Controller Setup (SSH GPU Host Path)

```bash
ops/trackb/host/trackb.sh host-setup
cp ops/trackb/host/remote.env.example ops/trackb/host/remote.env   # set TB_HOST, TB_PORT, TB_KEY, TB_DIR
```

Provision a Linux A100 (40 GB or 80 GB, Ubuntu 22.04+, NVIDIA driver for CUDA 12.8+, at least 150 GB free disk, outbound internet for PyPI, Hugging Face, GitHub, and Pyserini).

## 3. Dedicated GPU Host Runbook

Ensure the matching design file in `research/experiments/track-b-*.yaml` is up to date before launching.

```bash
T=ops/trackb/host/trackb.sh
$T ping                      # verify SSH, GPU, free disk
$T push                      # push code, open datasets, and Track B designs
$T bootstrap && $T follow bootstrap     # 30-60 min; ends with `sid-train check` -> "ok": true
$T up                        # start search-svc (wiki18-v1) + gateway
$T smoke                     # ~15 min end-to-end ART + vLLM + SFT + RL check
$T status

# Baselines & pool filter
$T r0
$T pull

# Decentralised swarm arms (R1 -> R2a, and fork-only R2b)
$T warmstart r1
$T rl r2a --max-steps 100
$T rl r2b --max-steps 100

# Central coordinator arm (r2c-warm -> R2c)
$T warmstart r2c-warm
$T rl r2c --max-steps 100

# Dedicated single-agent GRPO arm (R2s) + fixed-width ablations
$T rl r2s --no-warm-start --max-steps 100
$T eval r2s 80 --variant TB-width3 --max-agents 3
$T eval r2s 80 --variant TB-width --max-agents 4
$T pull
```

## 4. Colab + Google Drive RL Path (`ops/colab/colab_rl.sh`)

When running RL on Google Colab A100 VMs instead of a dedicated SSH box, `ops/colab/colab_rl.sh` runs training on local NVMe (`/content/AgenticSearch`) and syncs completed checkpoints step-safely to Google Drive via `ops/colab/vm/drive_sync.sh`:

```bash
G=ops/colab/colab_rl.sh
$G setup                      # Colab CLI, SSH key, sign-in, local venvs
$G drive-setup                # headless Google Drive OAuth -> ops/colab/rclone.conf (git-ignored)

$G new && $G push && $G bootstrap && $G follow bootstrap
$G up && $G smoke-resume-test && $G follow smoke-resume
$G r0 && $G follow r0
$G release                    # syncs Drive, pulls + verifies locally, releases VM (0 CU burn)
```

Subsequent sessions restore cached indexes/weights and prior checkpoints automatically via `$G new && $G push && $G bootstrap && $G up`, then run `$G warmstart ...`, `$G rl <arm> --max-steps 100`, or `$G eval ...`.

## 5. Checkpoint Verification & Pruning

ART writes per-step LoRA adapters under `runs/track-b/art/sid-track-b/models/<model>/checkpoints/<step:04d>/`.

`pull` performs:
1. `rsync` of `runs/track-b/` metadata/evals (excluding `art/` and prompt-bearing `candidates.jsonl`) and `logs/trackb/`;
2. `sid-train manifest --arm <arm>` on the GPU host, `sid-train pull-plan` locally, `rsync` of evaluated/warm-start/latest steps into `runs/track-b/checkpoints/<model>/<step>/`, `sid-train verify`, and upload of `verified.json`;
3. `sid-eval research record --match 'track-b-*'` to regenerate `research/records/track-b-*.{json,md}`.

Pruning (`$T prune <arm> [--drop-unevaluated] [--apply]`) deletes remote checkpoints **only** if their sha256 digest matches the locally verified `verified.json` receipt, and never deletes warm-start, fork-dependency, or latest checkpoints.

## 6. Colab `llama.cpp` Reference Rows (`ops/colab/colab.sh`)

```bash
C=ops/colab/colab.sh
$C setup
$C new && $C push && $C bootstrap && $C follow bootstrap
$C rows --rows 12 --slice ckpt100
$C stop
```

## 7. Known Caveats

- **ART API:** isolated in `training/src/sid_train/art_api.py` against `openpipe-art==0.5.24` (includes a runtime preemption-span rebase guard for high-concurrency vLLM KV pressure).
- **80 GB GPU vLLM utilization:** `ops/trackb/gpu/box.env` automatically sets `SID_VLLM_GPU_MEM_UTIL=0.60` on GPUs with `>= 70 GB` VRAM so 32 concurrent 4-agent swarms have ample KV cache headroom alongside the trainer.
- **Prompt reconstruction:** a call trains only if its prompt rebuilds identically from the agent's final transcript (`no_prompt_mismatch` in smoke; `skipped_calls` per step).
- **Invariants:** zero BrowseComp-Plus data on remote GPU/Colab hosts; frozen `configs/trackb.yaml` per arm; `make test` and `uv run --project training --all-groups pytest -q training/tests` stay green without a GPU.
