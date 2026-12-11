# AgenticSearch — Multi-Agent Retrieval Swarms & Team-Reward RL

End-to-end retrieval and multi-agent reinforcement-learning stack for open-weight search agents over frozen BM25 corpora:

- **Track A (Stage 1 — Multi-Agent Retrieval Ladder):** A LangGraph orchestrator fans complex queries out to `T-Search` (35B MoE) or `SearchSwarm` / `WideSeek` search agents through a slot-isolated gateway, fuses their rankings with Reciprocal Rank Fusion (RRF), and benchmarks independent replication (`C`), central decomposition + deep evidence assessment (`D1`, `D2`, `D2-deep`), shared mailboxes (`E`), and peer spawning (`F`) over BrowseComp-Plus and BEIR SciFact.
- **Track B (Team-Reward GRPO RL of 4B Search Swarms):** Trains `Qwen/Qwen3-4B-Instruct-2507` rank-32 LoRA policies with GRPO (`OpenPipe ART 0.5.24` + `vLLM`) on public multi-hop QA (`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue`) over 21M 2018 Wikipedia DPR passages (`wiki18-v1`), comparing untrained baselines (`R0`), decentralised swarms with forking + messaging (`R2a`), decentralised context-forking without messaging (`R2b`), trained central coordination (`R2c`), dedicated single-agent RL (`R2s`), and inference-time fixed-width RRF scaling (`TB-width3`, `TB-width`).

```
sid-eval (LangGraph orchestrator) ──plan/assess──► coord-llm   :8001  llama-server / vLLM, Qwen3-4B-Instruct-2507
        │
        ├──POST /v1/retrievals──► tsearch-gateway :8200 ──chat──► policy-llm  :8000 / :8300  llama-server (GGUF) or ART vLLM (LoRA)
        └──POST /v1/teams───────►  (unchanged harness,   ──search─► search-svc  :8100          Pyserini BM25, frozen corpora
                                    team runtime)
```

## Layout

| Path | What |
|---|---|
| `contracts/` | `sid_contracts`: Pydantic wire types shared by every component (`WorkerTask`, `WorkerResult`, `Plan`, `RunOutput`, `RunManifest`, …) |
| `services/search/` | `search-svc`: Pyserini Lucene BM25 over frozen indexes, 512-token snippets (`T-Search` tokenizer), corpus registry, query cache |
| `services/gateway/` | `tsearch-gateway`: the only process that imports `t-search-harness@997a0ba`; job API, generic & harness team loops, slot leases, telemetry, traces |
| `orchestrator/` | LangGraph run graph, Qwen coordinator, gateway runner, variant registry, RRF (`k=60`), SQLite checkpointing |
| `evaluation/` | dataset preparation, frozen slices, variant runner, metrics, paired bootstrap (10k resamples), reports, trajectory export, research record builder |
| `training/` | `sid-train`: Track B team-reward GRPO training, SFT warm starts, policy proxy, rollout scoring, checkpoint verification and pruning (`art_api.py` isolates OpenPipe ART) |
| `serving/` | `llama-server` and LoRA launch scripts, `serving.env`, per-model profiles (`serving/models/`), `models.lock`, slot-isolation benchmarks |
| `configs/` | harness profiles, agent profiles (`agents/`), variant registry (`variants.yaml`), Track B arm config (`trackb.yaml`), prompts, corpus definitions, frozen slices |
| `ops/` | unattended runners (`stage1.sh`, `stage1_queue.sh`), remote Linux GPU host controller (`ops/trackb/`), and Google Colab controllers (`ops/colab/`) |
| `research/` | experiment designs (`experiments/*.yaml`), schema-validated records (`records/*.{json,md}`), hypotheses, and generated paper tables (query IDs and numbers only; zero query/document text) |
| `whitepaper/` | Track B technical report (`whitepaper.md`), evidence-audited revision (`whitepaper_research_revision_2026-11-27.md`, `revision-2026-11-27/`), figure scripts, and arXiv bundle |
| `site/` | Next.js + Three.js interactive overview site |
| `docs/track-b/` | Complete Track B runbook, arm specifications, remote GPU & Colab workflows, and checkpoint verification protocol |

Each Python component is an independent `uv` project targeting Python 3.12 (`contracts` is shared as a local path dependency; `services/gateway` isolates `t-search-harness`'s `openai<2` pin).

---

## Quick Setup

Prerequisites: Python 3.12 via [`uv`](https://docs.astral.sh/uv/), a Java 21 runtime for Pyserini/Lucene (`make artifacts` fetches Temurin JDK 21 automatically on macOS arm64, and `ops/trackb/gpu/bootstrap.sh` fetches Linux JDK 21 on GPU hosts), and `process-compose` for multi-service local orchestration.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create isolated Python 3.12 virtualenvs for all 6 projects and run the offline test suite (no GPU needed)
make sync
make test
```

---

## Downloading Datasets & Model Artifacts

All corpora, evaluation datasets, and model weights live under git-ignored local directories (`data/`, `models/`, `tools/`) and are fetched at **exact pinned revisions and verified digests**.

### 1. Track B Open Datasets (`wiki18-v1`, `opendev`, `opentrain`)

Track B uses **100% open-licensed data** (requires ~40 GB free disk during extraction; ~26 GB after cleanup). No API keys or authentication tokens are needed.

#### Prerequisites for Track B data prep
`search-svc` needs Java 21 (`JAVA_HOME` or `tools/jdk`) and the pinned `T-Search` snippet tokenizer (`models/tsearch-tokenizer.json`):

```bash
mkdir -p models
curl -fL --retry 5 -o models/tsearch-tokenizer.json \
  https://huggingface.co/t-tech/T-Search/resolve/bf0b272e0f69921ec39040807336602758448099/tokenizer.json
# Expected sha256: 06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523
```

*(Running `make artifacts` or `ops/trackb/gpu/bootstrap.sh` downloads both JDK 21 and `tsearch-tokenizer.json` automatically.)*

#### Step-by-step Track B download & preparation

```bash
# Step 1: Download & extract the 2018 Wikipedia DPR 100w Lucene BM25 index (11.1 GB tar, 21,015,324 passages)
#         and build data/wiki18/{registry.tsv,titles.tsv,identity.json}
uv run --project services/search --frozen sid-search prepare-wiki18

# Step 2: Start search-svc on :8100 so gold passages can be lexically aligned against wiki18-v1
serving/start_search.sh &
until curl -sf http://127.0.0.1:8100/corpora | grep -q wiki18-v1; do sleep 2; done

# Step 3: Download open QA splits from Hugging Face and build data/eval/{opendev,opentrain} + frozen slices
uv run --project evaluation --frozen sid-eval prepare opendev opentrain
```

*(If the full stack is already running via `make up`, `make data-trackb` runs these steps directly — restart `make down && make up` once after `prepare-wiki18` finishes so `search-svc` registers `wiki18-v1`.)*

#### Exact Track B data sources & checksums

| Asset | Source / Hugging Face Repo @ Revision | Integrity / Size | License | Output Path |
|---|---|---|---|---|
| **2018 Wikipedia BM25 Index (`wiki18-v1`)** | `https://rgw.cs.uwaterloo.ca/pyserini/indexes/lucene/lucene-inverted.wikipedia-dpr-100w.20260508.deb4c7b.tar` | `11,078,635,520` bytes, MD5 `1ef94a97f2ac418577d1e6a9ecf44806`, `21,015,324` passages | CC BY-SA 3.0 | `data/wiki18/index/`, `registry.tsv`, `titles.tsv`, `identity.json` |
| **HotpotQA** (distractor train/validation) | `hotpotqa/hotpot_qa@1908d6afbbead072334abe2965f91bd2709910ab` | Verified in `dataset.json` | CC BY-SA 4.0 | `data/open/raw/hotpot/` |
| **2WikiMultiHopQA** (train/validation) | `framolfese/2WikiMultihopQA@fe713bfbd1afbca1a65246741a75890405d56a3a` | Verified in `dataset.json` | Apache-2.0 | `data/open/raw/2wiki/` |
| **MuSiQue** (`musique_ans_v1.0` train/dev) | `bdsaglam/musique@22873a405dd809893b22ada0b499299fb612d2df` | Verified in `dataset.json` | CC BY 4.0 | `data/open/raw/musique/` |

Prepared splits and frozen slices (`configs/slices/{opendev,opentrain}.json`, seed `20261123`):
- **`opendev`** (`data/eval/opendev/`, **500** held-out development questions: 200 MuSiQue, 150 2WikiMultiHopQA, 150 HotpotQA):
  - `dev500`: all 500 questions.
  - `ckpt100`: fixed 100-question checkpoint slice (first 100 of `dev500`: 44 MuSiQue, 27 2WikiMultiHopQA, 29 HotpotQA).
- **`opentrain`** (`data/eval/opentrain/`, **5,000** training candidate questions: 2,500 MuSiQue, 1,500 2WikiMultiHopQA, 1,000 HotpotQA; filtered in `R0` to 1,449 questions with 10–90% base-swarm pass rate).

---

### 2. Track A Datasets (`SciFact` & `BrowseComp-Plus`)

```bash
make data
# Equivalent individual commands:
#   uv run --project services/search sid-search prepare-scifact
#   uv run --project services/search sid-search prepare-bcp
#   uv run --project evaluation sid-eval prepare
```

| Dataset | Source @ Pinned Revision | Output Path | Notes |
|---|---|---|---|
| **BEIR SciFact** (`scifact-v1`) | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip` | `data/scifact/`, `data/eval/scifact/` | Fast end-to-end smoke test corpus (`make smoke`) |
| **BrowseComp-Plus BM25 Index** (`bcp-v1`) | HF dataset `Tevatron/browsecomp-plus-indexes@b3f37f70c33829eb09d04784a54277a31871fd63` (`bm25/`, ~2 GB, 100,195 docs) | `data/bcp/indexes/bm25/`, `data/bcp/registry.tsv` | Official prebuilt Lucene BM25 index |
| **BrowseComp-Plus Queries** | HF dataset `Tevatron/browsecomp-plus@144cff8e35b5eaef7e526346aa60774a9deb941f` | `data/eval/bcp/queries.jsonl` | Decrypted locally by `sid-eval prepare` using the public canary key |
| **BrowseComp-Plus Qrels** | `texttron/BrowseComp-Plus@046949032b0328319cc9a02663a759ec601d9402` (`topics-qrels/qrel_evidence.txt`, `qrel_golds.txt`) | `data/eval/bcp/` | Evidence and gold-document relevance judgments |

**Data hygiene invariant:** BrowseComp-Plus (`eval_only: true` in `configs/corpora.yaml`) is strictly **evaluation-only**. Decrypted queries stay under git-ignored `data/eval/bcp/` and are refused by `sid-eval export-trajectories --for-training`, remote push scripts, and all Track B workflows.

---

### 3. Model Weights & Local Serving Artifacts (`serving/models.lock`)

For local `llama.cpp` serving (Track A and local GGUF evaluation):

```bash
make artifacts     # Downloads llama.cpp b12521, Temurin JDK 21, T-Search Q5_K_M, Qwen3-4B Q8_0, and tokenizer (~30 GB)
make lock          # Verifies SHA256 digests against Hugging Face Hub -> serving/models.lock
make searchswarm   # Optional: downloads SearchSwarm-30B-A3B safetensors, verifies, quantizes Q5_K_M
make wideseek      # Optional: downloads WideSeek-R1-4b safetensors, verifies, quantizes Q8_0
```

| Role | Hugging Face Repo @ Pinned Revision | Local File (`models/`) | SHA256 |
|---|---|---|---|
| **Track B RL Base Policy** | `Qwen/Qwen3-4B-Instruct-2507` (downloaded automatically during `ops/trackb/gpu/bootstrap.sh`) | `.cache/hf/` | Recorded in `logs/trackb/bootstrap.json` |
| **T-Search Searcher** | `t-tech/T-Search-GGUF@5e5a39987b20533c6bf09ca10d3c0c6e81eae067` | `T-Search-Q5_K_M.gguf` | `57e9bbd451bdd06e20d2bd1affb8d9319cf1ff807086d64ff31dfe5b72102ea7` |
| **Qwen Coordinator** | `unsloth/Qwen3-4B-Instruct-2507-GGUF@a06e946bb6b655725eafa393f4a9745d460374c9` | `Qwen3-4B-Instruct-2507-Q8_0.gguf` | `391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068` |
| **Snippet Tokenizer** | `t-tech/T-Search@bf0b272e0f69921ec39040807336602758448099` | `tsearch-tokenizer.json` | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |

---

## Running Track B (Team-Reward GRPO RL on `Qwen3-4B`)

See [`docs/track-b/README.md`](docs/track-b/README.md) for the complete Track B runbook (either on a Linux A100 SSH host via `ops/trackb/host/trackb.sh` or on Google Colab A100 VMs with step-safe Google Drive checkpointing via `ops/colab/colab_rl.sh`).

| Arm | Variant | Description | Config (`configs/trackb.yaml`) |
|---|---|---|---|
| `R0` | `TB-single`, `TB-width`, `TB-swarm`, `TB-coord` | Untrained `Qwen3-4B` baselines, temperature sweep (`T=0.7`), and 20,000-episode pool filter | `r0` |
| `R1` | `TB-swarm-warm` → `TB-swarm` | Fork-hinted SFT warm start (hint stripped before SFT) | `r1` → `tb-r2a@1` |
| `R2a` | `TB-swarm` | Decentralised peer context-forking + live messaging (`fork`, `message`, `wait`) | `r2a` → `tb-r2a` |
| `R2b` | `TB-nomsg` | Decentralised peer context-forking **without** messaging (`fork` only, forked from `R1`) | `r2b` → `tb-r2b` |
| `R2c` | `TB-coord` | Trained central coordinator + 3+1 searchers (`r2c-warm` SFT + GRPO) | `r2c` → `tb-r2c` |
| `R2s` | `TB-single` (+ `TB-width3`, `TB-width`) | Dedicated single-agent GRPO (`--no-warm-start`) + 3×/4× independent parallel RRF ablations | `r2s` → `tb-r2s` |

All completed Track B run records, learning curves, and bootstrap tables are tracked in `research/records/track-b-*.{json,md}`, `whitepaper/whitepaper.md`, and the offline-audited report `whitepaper/whitepaper_research_revision_2026-11-27.md`.

---

## Running Track A Locally (Stage 1 Retrieval Stack)

```bash
make up          # process-compose: tsearch-llm, coord-llm, search-svc, then tsearch-gateway (readiness-ordered)
make test        # unit + contract tests for every project (no GPU needed)
make smoke       # 10 SciFact queries end to end
uv run --project evaluation sid-eval run --experiment bench-dev --dataset bcp --slice dev \
    --variants A,B,C,D1,C-matched,D2 --max-agents 3
uv run --project evaluation sid-eval report --experiment bench-dev
```

`sid-eval run` is resumable: finished queries are skipped and interrupted graph runs resume from
`runs/<experiment>/checkpoints.sqlite`, re-running only the workers that had not finished. Each
variant directory holds `manifest.json`, `results.jsonl`, `per_query.jsonl`, `metrics.json`,
`fused.trec` and per-worker TREC runs; the experiment directory holds `report.md` and `summary.json`.
Resuming refuses to continue if the model, harness, corpus, prompts or variant config changed.
Every result row is fsynced; a line torn by a power cut is skipped and rewritten on resume.

Infrastructure outages never become silent fallbacks. Coordinator, `search-svc` and gateway calls retry
for about 10 minutes; after that the query is recorded as an infrastructure failure, and
`--retry-failed` re-runs it (a finished run that lost workers is re-run under `run_id/retry{n}`).
Invalid model output (bad JSON, schema violations) keeps its recorded fallback.

## Detached & Queued Benchmark Runs

```bash
EXPERIMENT=bcp-heldout-100 SLICE=heldout:100 PUBLISH_DEV=bcp-dev make bench-start
make progress        # done/total per variant, retries, ETA, service health, disk, recent errors
make bench-status    # launcher state and the last log lines; logs/<experiment>.log has everything
make bench-stop      # interrupts the current queries; they resume on the next start
make bench-start     # with no settings: resume the last run (also after a crash or reboot)
```

`bench-start` loads a background user job (`ops/stage1.sh`, plist template `ops/com.sid.stage1.plist`)
that runs `ops/stage1_run.sh` independently of an interactive terminal. It runs preflight (`make test`, model files against
`serving/models.lock`, at least 10 GB free, all health checks), starts the services if needed, and
then runs query-major batches (`BATCH=10` by default) of every variant with `--retry-failed`,
writing `report.md` after each batch and `progress.md` after every query. At preflight it appends the launch
settings to `runs/<experiment>/launch.env` and writes `runs/<experiment>/serving.json` via `ops/serving_snapshot.py`.
Note: on macOS, `launchd` jobs cannot access TCC-protected user folders (`Desktop`, `Documents`, `Downloads`), so place the checkout outside those paths when using `bench-start`.

**Queued runs.** `ops/stage1_queue.sh start ops/queues/track-a.queue` loads `com.sid.stage1queue` to execute queue lines back to back through `ops/stage1.sh`. `ops/stage1_queue.sh status | stop`; `touch logs/launchd/stage1-queue.pause` holds starts; the log is `logs/stage1-queue.log`.

`sid-eval compare bcp-dev:B bcp-dev-v3:D1 ...` prints per-query and mean Recall@10 / nDCG@10 on the
common queries with a paired bootstrap against the first spec. Slices accept `name`, `name:N` (first
N) and `name:a-b` (positions a..b).

**Standing query set.** Every Track A experiment runs `--slice pilot` first: the first 20 BCP dev queries
(`configs/slices/bcp.json`, seed `20261119`; qids 1246, 763, 1115, 814, 1128, 1217, 976, 356, 39, 421,
898, 1095, 714, 587, 90, 464, 971, 85, 1073, 1053). Held-out slices are never used for tuning.

## Variants

| Variant | Plan | Worker query |
|---|---|---|
| `A` | BM25 only (`/rank`, depth 1000) | raw question |
| `B` | one T-Search agent | raw question |
| `C` | `max_agents` independent agents + RRF | raw question |
| `C-matched` | as `C`, with the per-query agent count `D1` chose | raw question |
| `D1` | Qwen picks 1..`max_agents` assignments + RRF | question + focus (`d-query-v1`) |
| `D2` | Qwen picks 1..`max_agents-1`, then may add one follow-up after reading the fused evidence | question + focus |
| `D2-deep` | `D2` with multi-chunk evidence reading over top fused documents | question + focus |
| `E-C` | as `C`, with the agents sharing a mailbox | raw question |
| `E-D1` | as `D1`, with the agents sharing a mailbox | question + focus |
| `F` | one T-Search root with team tools; spawns peers and messages them; RRF over every report | raw question; children get a focus brief |
| `F-tree` | the root spawns children and gets their rankings back from the spawn call; the root's ranking is final | as `F` |
| `F-ss` | SearchSwarm-30B-A3B in the peer-forking protocol (windowed document view, fork/message/wait/report) | raw question; forked children |
| `F-ss-tree` | SearchSwarm-30B-A3B in its native main/sub-agent protocol (`call_sub_agent`, `<report>`, `<answer>`) | raw question |
| `F-ws-tree` | WideSeek-R1-4B in its native lead/subagent protocol (`create_sub_agents`, `search`, `access`) | raw question; subagents get subtask |
| `TB-single` | single Track B `Qwen3-4B` searcher (`search`, `read`, `report_helpful_ids`) | raw question |
| `TB-width3` | 3 independent Track B `Qwen3-4B` searchers + RRF | raw question |
| `TB-width` | 4 independent Track B `Qwen3-4B` searchers + RRF | raw question |
| `TB-swarm` | Track B decentralised `Qwen3-4B` swarm (`fork`, `message`, `wait`, RRF) | raw question; forked context |
| `TB-nomsg` | Track B decentralised `Qwen3-4B` context-forking without `message`/`wait` + RRF | raw question; forked context |
| `TB-coord` | Track B `Qwen3-4B` central coordinator + 3+1 `Qwen3-4B` searchers + RRF | question + focus |

Variants are entries in `configs/variants.yaml`, overridable via `--set` (recorded in `manifest.json`):

```bash
uv run --project evaluation sid-eval run --experiment e-next --dataset bcp --slice dev \
    --variants E-C --set collab.delivery=next_turn --set spawn.max_agents=2
```

## Teams (E, F, and TB-swarm / TB-nomsg variants)

A team variant is one gateway job (`POST /v1/teams`). The team cap is
`min(spawn.max_agents, --max-agents)`, root included. Settings, all reachable with `--set`:

| Key | Values |
|---|---|
| `start` | `replicate` (n raw-question agents), `plan` (D1's planner foci), `root` (one agent) |
| `agent_profile` | a file in `configs/agents/` |
| `collab.delivery` | `tool_result` (appended to the recipient's next tool result), `next_turn` (a separate user message before its next model call), `round_start` (T-Search only: at the start of its next round) |
| `collab.sources` | `auto` (generated from the agent's own `share_on` events: `save`, `finalize`, `search`), `model` (the agent's message tool), `both` |
| `spawn.style` | `peer` (children run alongside and can message each other; RRF over every report), `tree` (the spawn call waits and returns the children's reports) |
| `spawn.context` | `fresh` (the query plus a focus brief) or `forked` (a copy of the parent's context) |
| `spawn.*` limits | `max_agents` (whole task, finished agents included), `max_live` (agents running at once; 0 = no extra limit), `max_depth`, `max_children`, `focus_dedup` / `focus_dedup_jaccard`, `min_turns_before_spawn`, `min_deadline_left_s` |
| stop rules | `spawn.agent_no_progress_turns`, `team_no_progress_turns`, `agent_max_turns`, `team_max_model_calls`, `team_max_tokens`, the query deadline |
| `schedule.mode` | `free`, `turn_lockstep` (no agent more than `max_turn_lead` turns ahead of the slowest), `sim_latency` (a message becomes visible once the recipient's simulated clock passes its send time) |
| `fusion` | `all` (RRF over every non-empty report) or `root` |

Team state (agents, mailbox, deliveries, document maps) is committed to `runs/gateway/teams.sqlite` before anything acts on it, so interrupted teams resume cleanly.

## Model Isolation & Alternative Serving Profiles

`TSEARCH_SLOTS` (default 3) sets `llama-server --parallel` and the gateway's slot count; the gateway refuses to start if they differ. Each slot has its own KV cache and recurrent state, pinned via `id_slot`.

```bash
make serve-model MODEL=searchswarm   # stops the stack, starts it with serving/models/searchswarm.env
make serve-model MODEL=tsearch       # back to T-Search (the default)
```

## Trajectory Export & Telemetry

```bash
uv run --project evaluation sid-eval export-trajectories bcp-dev:F [--out FILE] [--for-training]
uv run --project evaluation sid-eval telemetry [--since 2026-11-21] [--experiment E] [--out FILE]
```

## Metrics & Experiment Records (`research/`)

Recall@10 follows the T-Search protocol: truncate the ranking to 10, map chunks to documents, de-duplicate, and compute recall against relevance judgments, alongside nDCG@10 and paired bootstrap 95% CIs (10,000 resamples).

`research/` (tracked in git, unlike `runs/`) holds:
- `hypotheses.yaml`;
- one design per experiment in `experiments/<exp>.yaml`;
- schema-validated records in `records/<exp>.{json,md}` (`experiment_record.v1` and `rl_run_record.v1`);
- `ledger.jsonl`, `index.md`, and generated tables in `paper/generated/` (Markdown, CSV, LaTeX).

```bash
uv run --project evaluation sid-eval research record --experiment pilot-d   # or --all / --match 'track-b-*'
uv run --project evaluation sid-eval research index | paper | schema
uv run --no-project --with matplotlib python research/scripts/figures.py pilot-d
```


## Looped Qwen3-4B (`training/src/sid_train/looped/`)

Experiment 2 retrofits weight-tied internal recurrence onto Experiment 1's winning context-forking checkpoint (`R2b`), looping Qwen3-4B's 20 middle layers (`L08..L27`) via a lightweight `1.98M`-parameter `float32` bottleneck gate (`gate_rank=128`, `+0.05%` parameters) with pass-isolated virtual KV-cache banks in vLLM (`36 / 56 / 76` slots for `1× / 2× / 3×` passes).

- Core implementation: [`training/src/sid_train/looped/`](training/src/sid_train/looped/) (`gate.py`, `model.py`, `trainer.py`, `pipeline.py`, `_qwen3_looped_vllm.py`, `vllm_plugin.py`, `verify.py`)
- Unit tests (CPU, no GPU required): `uv run --project training --all-groups pytest -q training/tests`
- Experiment logs: [`research/experiments/track-b-looped-musique.yaml`](research/experiments/track-b-looped-musique.yaml), [`research/experiments/track-b-looped-vllm-verify.yaml`](research/experiments/track-b-looped-vllm-verify.yaml)
- Hugging Face articles & weights: [jain98aayush](https://huggingface.co/jain98aayush)

## Release licensing

Original project code is licensed under [Apache License 2.0](LICENSE). See [NOTICE](NOTICE). Third-party components, model weights, tokenizers, and datasets retain their respective licenses. The research manuscript and its original figures are distributed under CC BY 4.0 in the Hugging Face research release.
