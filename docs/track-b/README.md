# Track B: team-reward RL of Qwen3-4B swarms (runbook)

This file is the brief for whoever operates Track B, in particular the coding agent on the MacBook Air (any
agent; the repo-wide rules are in `AGENTS.md`), which has not seen the planning discussion. Every decision it
needs is here or in
`research/experiment_plan.md` (Track B section). Track A (T-Search swarms on BrowseComp-Plus) is done and
written up; nothing here touches it.

## What is being trained

Qwen3-4B-Instruct-2507 with a rank-32 LoRA, trained with GRPO (OpenPipe ART 0.5.24) on one **team reward**:
team Recall@10 of the fused ranking against the gold passages, minus 0.1 x the team's share of malformed
calls. Every agent's own sampled tokens are trained; one team episode is one ART trajectory.

| Arm | What | Config (`configs/trackb.yaml`) |
|---|---|---|
| R0 | untrained baseline: pool filter, checks, temperature sweep, reference rows | `r0` |
| R1 | R2a's warm start (fork-hinted episodes, hint stripped, SFT) | `r1` -> model `tb-r2a` |
| R2a | decentralised swarm with forking and messaging (`TB-swarm`) | `r2a`, continues `tb-r2a` |
| R2b | the same swarm without message/wait (`TB-nomsg`), forked from R1's checkpoint | `r2b` -> `tb-r2b` |
| R2c warm | warm start of the coordinator pipeline | `r2c-warm` -> `tb-r2c` |
| R2c | trained central coordinator, 3+1 searchers, all 4B (`TB-coord`) | `r2c`, continues `tb-r2c` |
| R3 | final evaluation of the ten 4B rows on 500 dev questions | `ops/trackb/gpu/r3.sh` |

Order: R0, R1, R2a first (first 50 GPU hours). R2a keeps training while it improves; the user adds hours.
Then R2c's warm start, R2b and R2c, compared with R2a at **matched GPU hours**. Then R3.

Data is open only: `opentrain` (HotpotQA, MuSiQue, 2WikiMultiHopQA train; pool of 5,000) and `opendev`
(500 dev questions; `ckpt100` = its first 100) over 2018 Wikipedia in DPR 100-word passages with BM25
(`wiki18-v1`). **Track B uses no BrowseComp-Plus data.**

## Machines

| Machine | Does | Never |
|---|---|---|
| M5 Pro Mac (64 GB) | implementation, tests, data prep; Colab controller (`ops/colab/colab.sh`): push, start/stop, pull, records of the llama.cpp rows | talks to the GPU box |
| MacBook Air (16 GB) | controller: push, start/stop over ssh, pull + verify checkpoints, research records | runs a model |
| GPU box (rented A100-40GB, Linux) | ART (vLLM + trainer), search-svc with wiki18, gateway, every 4B episode, checkpoint evaluations, R3 | receives BCP data, GGUF models, `tools/`, venvs |
| Colab VM (Google AI Ultra, A100 80 GB, Linux) | llama.cpp rows: T-Search rows 11-14 and the llama.cpp scores of the 4B rows | receives BCP data; talks to the GPU box or the Air |

The folder moves M5 Pro -> Air once (`ops/trackb/pack_for_air.sh`); results move Air -> M5 Pro by hand
(`ops/trackb/air/export_results.sh`, then `ops/trackb/import_results.sh`). The Air's copy is authoritative for
training code and Track B results; the M5 Pro's for the llama.cpp rows, which it runs on Colab (section 8).
The two GPU paths are independent: RL never waits for Colab, and Colab needs from Track B only R0's
temperature, the base revision and the final adapters, all of which arrive through `import_results.sh`.

## Code map

| Path | Role |
|---|---|
| `configs/trackb.yaml` | every arm and hyperparameter; frozen per arm in `runs/track-b/<arm>/config.json` |
| `training/src/sid_train/` | `sid-train`: `art_api.py` (the only ART import), `runtime.py` (live policy, proxy, clock), `rollout.py`, `trajectory.py`, `reward.py`, `warmstart.py`, `train.py`, `evaluate.py` (checkpoint evals, R0), `prune.py`, `smoke.py`, `cli.py` |
| `configs/agents/qwen4b-tb*.yaml`, `configs/prompts/trackb/` | the 4B agent profiles and prompts (gateway) |
| `configs/variants.yaml` (`TB-*`) | the Track B variants |
| `ops/trackb/gpu/` | box side: `box.env`, `bootstrap.sh`, `run.sh`, `status.sh`, `serve_vllm.sh`, `r3.sh` |
| `ops/trackb/air/` | Air side: `trackb.sh`, `remote.env.example`, `export_results.sh`, `com.sid.trackb.pull.plist` |
| `ops/trackb/pack_for_air.sh`, `ops/trackb/import_results.sh` | M5 Pro side |
| `ops/colab/` | Colab: `colab.sh` (controller, M5 Pro), `hold.py` (keep-alive cell), `com.sid.colab.pull.plist`; `vm/`: `colab.env`, `bootstrap.sh`, `run.sh`, `rows.sh` |
| `serving/lora_to_gguf.sh`, `serving/start_qwen_lora.sh` | llama.cpp scores of trained adapters (Colab VM; the M5 Pro also works) |
| `research/experiments/track-b-*.yaml` | design files (write before every launch) |

How one training step works: `sid-train` opens ART's `LocalBackend` with the arm's model, starts the
**policy proxy** on :8300 (the gateway's `qwen4b-tb*` profiles ask for `tb-policy`; the proxy maps it to ART's
newest `<model>@<step>` and overrides the temperature during evaluations), runs 8 questions x 4 team attempts
through the gateway (32 episodes in flight), scores them, builds one trajectory per episode, calls
`backend.train`, and moves the proxy to the new step. Every 20 steps it evaluates the current step on `ckpt100`.

## 1. On the M5 Pro, before the transfer

```bash
make sync && make test                      # all projects, training included
make data-trackb                            # 1st run: wiki18-v1 (11 GB download), then asks for a search-svc restart
make down && make up                        # search-svc loads wiki18-v1 only if it existed at startup
make data-trackb                            # 2nd run: opendev, opentrain and their slices
ops/trackb/pack_for_air.sh                  # -> ~/Desktop/AgenticSearch-air-<date>.tar.gz (refuses BCP/models)
```

The T-Search reference row 12 (100 questions) can start on Colab as soon as the data exists (section 8); its
design file is `research/experiments/track-b-tsearch.yaml`. The question count for rows 11-14 is still open.

## 2. On the Air, once

```bash
mkdir ~/AgenticSearch && tar -xzf AgenticSearch-air-<date>.tar.gz -C ~/AgenticSearch && cd ~/AgenticSearch
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv
brew install rsync                                  # optional; the scripts also work with macOS openrsync
ops/trackb/air/trackb.sh air-setup                  # sid-train (no ART) + sid-eval venvs
cp ops/trackb/air/remote.env.example ops/trackb/air/remote.env   # fill in after renting
```

## 3. Renting the GPU

One A100-40GB (80 GB also works), Linux (Ubuntu 22.04+), NVIDIA driver for CUDA 12.8 or newer, **at least
150 GB disk** (bootstrap refuses under 120 GB free), ssh with your key, and a persistent volume if the
provider offers one (`TB_DIR` on it). The box needs outbound internet (PyPI, Hugging Face, GitHub, the
pyserini index). Fill `TB_HOST`, `TB_PORT`, `TB_KEY`, `TB_DIR` in `remote.env`.

## 4. Runbook (each GPU launch needs the user's go)

Before every launch, the matching design file in `research/experiments/` must exist and be current
(`.cursor/rules/experiment-logging.mdc`, which applies to every agent). Record runtime decisions and their
reasons under `deviations`.

```bash
T=ops/trackb/air/trackb.sh
$T ping                      # ssh, GPU, disk
$T push                      # code + open data + track-b designs; re-run after any code change
$T bootstrap && $T follow bootstrap     # 30-60 min; ends with `sid-train check` -> "ok": true
$T up                        # search-svc (wiki18 loads in a few minutes) + gateway
$T smoke                     # ~15 min; then: $T logs smoke
$T status
```

`smoke` must print every check true: `tool_call_parsed`, `logprobs`, `episodes_scored`, `no_prompt_mismatch`,
`coordinator_recorded`, `rl_step`, `old_step_served`, `sft_step` (also in `runs/track-b/smoke/smoke.json`).
It is the first time ART, vLLM and CUDA run; anything ART-version-specific is in `art_api.py` only. If a check
fails, fix it there (or in the gateway's openai backend), `$T push`, and re-run.

```bash
$T r0                        # 4-7 h incl. above; resumable (re-run the same command)
$T pull                      # then read research/records/track-b-r0.md
```

R0 writes `runs/track-b/r0/`: `filtered_pool.json` (the training pool), `checks.json` (turn-cap share,
malformed rate, forks, gold coverage; `raise_turn_cap: true` means more than 30% of agents hit the 5-turn cap),
`eval_temperature.json` (the sweep's choice), and the reference rows in `evals.jsonl` (`ref-TB-coord`,
`ref-TB-width`, `ref-TB-single`; `sweep-t*` are the swarm). Apply the decision rule in `track-b-r0.yaml`, fill its
verdict, then:

```bash
$T warmstart r1              # 3-6 h: 500 questions x 4 fork-hinted episodes, keep 600, SFT
$T rl r2a --max-steps 200    # the first ~37 h block (about 11 min per step; R0/R1 measure it)
$T status                    # step, last eval, slope, GPU hours
$T pull                      # every few hours (or: $T autopull on)
```

Continuing R2a: `$T rl r2a --max-steps 300` resumes from ART's newest checkpoint with the same question order.
Stopping: `$T stop r2a` finishes the current step and exits; `$T kill` stops at once (the step in progress is
lost, nothing else). `--auto-stop` makes the loop stop by itself when the stop rule fires; by default a human
decides, because the stop rule is judged on dev scores together with forks and messages.

Then, in the order decided after R2a, each with its design file first (`track-b-r2b.yaml`, `track-b-r2c.yaml`;
copy `track-b-r2a.yaml`):

```bash
$T warmstart r2c-warm
$T rl r2b --max-steps <matched>     # R2b forks R1's checkpoint (fork_from) the first time it starts
$T rl r2c --max-steps <matched>
```

Matched hours: compare R2b / R2c with R2a's checkpoint at the same `gpu_hours` (each eval row has it; the
records show it). By default R2b and R2c get as many hours as R2a's chosen checkpoint.

R3 (after the last arm; 7-13 h with 3 samples). Fill `research/experiments/track-b-r3.yaml` (steps, comparisons)
first; restore any pruned step the rows need with `$T push-checkpoint tb-r2a 180`.

```bash
R2A_STEP=180 R2B_STEP=170 R2C_STEP=150 $T r3 --samples 3     # rows 1-10; --rows 1,6 for a subset
$T follow r3
$T pull
```

`r3.sh` starts a standalone vLLM 0.34.0 (base as `qwen3-4b-base`, adapters as `<model>@<step>`), restarts the
gateway per row with that row's searcher model and R0's temperature, and runs `sid-eval run` once per sample
as experiment `track-b-r3-<label>-s<k>`. `--dry-run` prints the plan. Afterwards `run.sh stage` (any later
`$T rl ...`) puts the gateway back on `tb-policy` automatically; `$T down` frees the GPU.

## 5. Checkpoint evaluation and the stop rule

Every 20 steps (about every 3.7 h) the loop scores the current adapter on the 100 fixed `ckpt100` dev
questions, 1 sample at the evaluation temperature, through the same vLLM, and never trains on them (6-12 min
each). Rows go to `runs/track-b/<arm>/evals.jsonl` with `slope_per_20` (least-squares slope of Recall@10 over
the last 4 evaluations, per 20 steps) and `stop_suggested`.

- Stop R2a when the slope is under 0.005 per 20 steps, or a log fit predicts under 0.01 gain over the next 40.
- One evaluation on 100 questions carries about +-0.05 noise: never judge a single delta.
- Stop or adjust if Recall@10 rises while forks and messages fall toward zero (collapse into independent agents).
- "Decent" is judged against R0's reference rows on the same questions and backend.

## 6. Checkpoints: storage, verification, pruning

ART keeps every step (`runs/track-b/art/sid-track-b/models/<model>/checkpoints/<step:04d>/`, about 0.15-0.3 GB
each), so a long run fills the box's disk; the box's disk is also temporary. The Air keeps the lasting copy.

`$T pull` (also what `autopull` runs every 30 min):
1. rsyncs `runs/track-b/` (no `art/`, no `candidates.jsonl`, which holds prompt text), `logs/trackb/` and the R3 experiments;
2. per arm: saves the box's `sid-train manifest` (sha256 per step, cached on the box), asks `sid-train pull-plan`
   (checkpoint-evaluated, warm-start and newest steps not yet verified), rsyncs those into
   `runs/track-b/checkpoints/<model>/<step>/`, runs `sid-train verify` and pushes `verified.json` back;
3. rebuilds `research/records/track-b-*` (`sid-eval research record --match 'track-b-*'`).

Pruning is manual: `$T prune r2a` shows what would go; `$T prune r2a --drop-unevaluated --apply` deletes the
verified steps and the never-evaluated intermediate steps. It never deletes the newest step, a warm-start step
or a step a fork depends on, and never a step whose digest differs from the Air's copy. Prune after a pull when
`$T status` shows the disk filling.

## 7. Research records

`research/experiments/track-b-<x>.yaml` designs; `research/records/track-b-<x>.{json,md}` are generated
(`rl_run_record.v1` for arms: steps, evals, warm start, GPU hours, verified copies; `experiment_record.v1` for
R3's `sid-eval run` experiments). `track-b-r3.yaml` covers every `track-b-r3-*` experiment through its
`experiments:` glob. After each arm: fill `verdict` and `findings`, then
`uv run --project evaluation --frozen sid-eval research record --match 'track-b-*'`. Records hold qids and
numbers only. Figures: `uv run --no-project --with matplotlib python research/scripts/figures.py <exp>`.

## 8. Results back to the M5 Pro; llama.cpp rows on Colab

```bash
# Air
ops/trackb/air/export_results.sh --adapters tb-r2a:180,tb-r2b:170,tb-r2c:150
# M5 Pro (copy the tarball over by hand)
ops/trackb/import_results.sh trackb-results-<date>.tar.gz
```

The llama.cpp rows run on a Colab VM, driven from the M5 Pro by `ops/colab/colab.sh`; nothing on Colab talks to
the GPU box. Rows 11-14 are the T-Search rows (`track-b-ts-*`, design `track-b-tsearch.yaml`); rows 1-10 are R3's
4B rows scored on llama.cpp (`track-b-ll-*`, design `track-b-llama.yaml`), because comparisons with T-Search rows
use llama.cpp scores on both sides. Each launch needs the user's go, like a GPU launch.

```bash
C=ops/colab/colab.sh
$C setup                      # once: Colab CLI, ~/.ssh/id_ed25519_colab, Google sign-in (paste the code)
$C new                        # A100 80 GB VM; anything else is released at once (no GPU guarantee); starts the hold
$C push                       # code, opendev, Track B designs and imported inputs (never BCP, models, runs)
$C bootstrap                  # ~30-45 min: llama.cpp CUDA build, T-Search GGUF, wiki18 (identity check), f16 base
$C follow bootstrap
$C rows --rows 12 --dry-run   # shows what would run
$C rows --rows 12             # row 12 first; then --rows 13 (13 and 14 in one run)
$C autopull on                # copies finished queries here every 15 min (a reclaimed VM loses its disk)
$C status                     # processes, GPU, stage log, hold heartbeat, compute-unit balance
R2C_STEP=150 $C rows --rows 11
R2A_STEP=180 R2B_STEP=170 R2C_STEP=150 $C rows --rows 1,2,3,6
$C stop                       # pull, end the hold, release the VM
```

- **Staying alive.** Colab keeps a VM only while a kernel execution runs; ssh doesn't count. `new` starts a hold
  cell (`hold.py` through `colab exec --timeout 0`) that Ultra's background execution keeps running when this Mac
  sleeps. It ends after `HOLD_IDLE_MIN` (60) minutes without a stage, so an idle VM stops using compute units;
  `$C hold` restarts it.
- **After a reclaim** (maximum runtime or idle): `$C new`, `push`, `bootstrap`, `restore` (pushes the pulled
  results back), then the same `rows` command; finished queries are skipped.
- **Inputs:** rows with the 4B model need `runs/track-b/r0/eval_temperature.json` and `logs/trackb/bootstrap.json`
  (the base revision); trained rows need the adapters in `runs/track-b/checkpoints/` and the warm-start rows the
  `warmstart.json` files. `push` sends whatever `import_results.sh` has unpacked; `rows` refuses what is missing.
  Rows 12-14 need none of them: rows 11 and 12 use Track A's coordinator (the Q8_0 GGUF at temperature 0 and
  seed 0; row 11 adds R2c's LoRA), so row 12 is Track A's D2-deep on open dev and can start right after bootstrap.
- **Servers on the VM:** T-Search :8000 (3 slots x 65,536, Track A's flags), the f16 4B base with the searchers'
  LoRA :8002 (16 slots), the coordinator :8003 (f16 base or Track A's Q8_0, optionally with R2c's LoRA),
  search-svc :8100, gateway :8200. The 4B rows stop T-Search first. Adapters are converted to GGUF on first use
  (`serving/lora_to_gguf.sh`).
- **Settings:** `COLAB_SESSION`, `COLAB_REQUIRE_GPU`, `HOLD_IDLE_MIN`; for `rows`: `TSEARCH_SLOTS`, `QLORA_SLOTS`,
  `COORD_SLOTS`, `DEADLINE_S` (5400), `COLAB_CONCURRENCY`, `RETRY_FAILED=1`. Slots are recorded per experiment,
  so keep one value per experiment.
- **ssh limit:** a runtime takes few concurrent ssh connections. The controller shares one, but an interactive
  `$C ssh` from another terminal can make autopull fail with HTTP 429 until it closes.

Without Colab, the same rows run on the M5 Pro with `serving/start_tsearch.sh` and `serving/start_qwen_lora.sh`
(their headers have the variables) and `sid-eval run --dataset opendev`, as `ops/colab/vm/rows.sh` does.

## 8b. Fallback: running Track B Phase 1 RL on Google Colab + Google Drive

When dedicated A100 rental inventory is unavailable, Phase 1 (`r0` -> `r1` -> `r2a`, ~50 GPU h) can run on a
Colab A100 VM driven from the Air by `ops/colab/colab_rl.sh`, with step-safe checkpointing and bootstrap
caching on Google Drive (`ops/colab/vm/drive_sync.sh`). Training stays on the VM's local NVMe (`/content`);
`stage_with_sync.sh` syncs completed steps to Drive every step (and once more before releasing `stage.pid`, so
`hold.py` never drops the VM mid-upload).

```bash
G=ops/colab/colab_rl.sh
$G setup                      # once: Colab CLI, ~/.ssh/id_ed25519_colab, sign-in, Air venvs
$G drive-setup                # once: headless Google Drive OAuth -> ops/colab/rclone.conf (git-ignored)

# Session 1 (~6-9 h): bootstrap + cache to Drive, verify wipe/restore, run R0
$G new && $G push && $G bootstrap && $G follow bootstrap
$G up && $G smoke-resume-test && $G follow smoke-resume
$G r0 && $G follow r0
$G release                    # syncs Drive, pulls + verifies on Air, releases VM (0 CU burn while reviewing R0)

# Session 2 (~4-6 h): fast restore (~5-10 min) + R1 warm start
$G new && $G push && $G bootstrap && $G follow bootstrap
$G up && $G warmstart r1 && $G follow r1
$G release

# Session 3 (~18-20 h): R2a steps 1 -> 100 (planned stop before Colab's 24h cap)
$G new && $G push && $G bootstrap && $G follow bootstrap
$G up && $G rl r2a --max-steps 100
$G status                     # check progress anytime; $G release when finished

# Session 4 (~18-20 h): R2a steps 100 -> 200
$G new && $G push && $G bootstrap && $G follow bootstrap
$G up && $G rl r2a --max-steps 200
$G release
```

If Colab reclaims a VM mid-session, run `$G new && $G push && $G bootstrap && $G up` and re-run the same command:
`r0` and `r1` skip finished `qid`s, and `r2a` resumes at the newest synced step on the same question order.
If 80 GB A100s are out of stock, set `COLAB_HIGH_MEM=0` to accept a 40 GB A100.

## 9. Known caveats (checked by smoke or worth watching)

- **ART API:** written against the cached 0.5.24 sources (`LocalBackend`, `TrainableModel`, `exact_adapter_lease`,
  `train`, `train_sft`, `_experimental_fork_checkpoint`). A different installed version warns; fix `art_api.py`.
- **Tool calls:** vLLM parses Qwen's tool calls with the `hermes` parser (ART's default and `serve_vllm.sh`'s).
- **Prompt reconstruction:** a call trains only if its prompt rebuilds exactly from the agent's final messages
  (`no_prompt_mismatch` in smoke; `skipped_calls` per step). A rising `skipped_calls` means the gateway changed
  the history between calls.
- **SFT re-trains a parent's copied turns:** in a forked child's history the parent's turns are plain assistant
  messages, and `train_sft(assistant_turns="all")` trains them again. RL does not (only each agent's own sampled
  choices train).
- **Coordinator logprobs:** TB-coord's coordinator decodes under a JSON schema (`response_format`), so its sampled
  logprobs come from the constrained distribution while ART trains on the unconstrained one. Watch the
  coordinator's share of `skipped_calls` and its KL in R2c's ART metrics.
- **Turn cap:** agents have `max_turns 5` (and 5 per child). R0's `raise_turn_cap` says whether that binds.
- **TB-coord reads 5 passages x 512 tokens** (wiki18 passages are ~100 words), not D2-deep's 5 x 16k documents.
- **GPU memory:** vLLM gets 45% of the A100 in ART's shared mode; an OOM during `train` means lowering
  `engine.gpu_memory_utilization` or `engine.max_model_len` (a new arm, since the config is frozen).
- **Gateway slots:** 128 (32 episodes x 4 agents), 40 teams in flight; TB-coord's extra teams queue (HTTP 429 waits).

## 10. Rules that always apply

- No BrowseComp-Plus data in Track B, on the box, on the Colab VM (Google is a third party), or in any tuning
  prompt; both `push` commands and both `bootstrap` scripts refuse if they find any.
- Never push `models/`, `tools/`, venvs, `runs/`, or `ops/trackb/air/remote.env` to the box (`push` doesn't).
  The Colab push sends only pulled `runs/track-b-ts-*` and `runs/track-b-ll-*` results back (`restore`).
- Each GPU or Colab launch needs the user's go. Don't interrupt a running stage without being asked.
- Warm starts are never redone or deleted; the box deletes only checkpoints the Air verified.
- `configs/trackb.yaml` changes mean a new arm name (the old run refuses to resume under a changed config).
- `make test` stays green; no production test hooks; no commits or pushes to a git remote without the user's OK.
