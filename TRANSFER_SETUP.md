# Transfer to another laptop: read this first

For the coding agent on the receiving laptop (planned: the MacBook Air, Track B's controller). The user packed
this folder on the M5 Pro Mac on Tue 24 Nov 2026 and sent it as a zip by email. Email is a third party, so the zip
holds only code, configs, docs and numbers-only research records. Everything else is listed below with its exact
source and how to get it.

Read in this order:
1. this file;
2. `AGENTS.md`: the rules for every change (it wins over this file if they ever disagree);
3. `docs/track-b/README.md`: the runbook for this laptop (machines, commands, checkpoints, caveats);
4. `research/experiment_plan.md`: the decisions behind the plan (Track B section; "Transfer to the Air").

## 1. What the zip contains and what it leaves out

Contains `contracts/`, `services/`, `orchestrator/`, `evaluation/`, `training/` (code, tests, `pyproject.toml`,
`uv.lock`), `configs/` (frozen slices hold qids only), `ops/`, `serving/` (scripts, `models.lock`, slot
benchmarks), `docs/`, `research/` (designs, records, ledger, paper; qids and numbers only), `Makefile`,
`README.md`, `process-compose.yaml`, `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/`, `.gitignore` and `.git`.

`.git` has one commit, `7aabe91` ("Track A results and Track B implementation", Mon 23 Nov). The latest Track B
and Colab work is uncommitted on top of it (`git status` lists it). Commit only with the user's OK.

| Left out | Why | Where it comes from |
|---|---|---|
| `models/` (52 GB of GGUFs and safetensors) | downloadable at pinned revisions | section 4 |
| `tools/` (macOS llama.cpp b12521, JDK 21) | downloadable | section 4 |
| `data/bcp/`, `data/eval/bcp/` | decrypted BrowseComp-Plus: never by email, git, Colab or the GPU box | rebuilt locally, Track A machine only (4.4) |
| `data/scifact/`, `data/pyserini-catalog/` | downloadable | `make data` (4.4) |
| `data/wiki18/`, `data/eval/opendev/`, `data/eval/opentrain/` | not prepared yet on the M5 Pro | section 3 |
| `runs/` (Track A results and traces) | traces contain BCP query and document text | stays on the M5 Pro; the numbers are in `research/records/` |
| `logs/`, every `.venv`, caches | machine-specific | recreated by the setup commands |
| `ops/trackb/air/remote.env` | the GPU box's host and key path; never existed on the M5 Pro | copy `remote.env.example` after renting |

## 2. State on Tue 24 Nov 2026

- **Track A** (T-Search swarms on BrowseComp-Plus, run on the M5 Pro): done and written up. Results are in
  `research/records/*.md`, `research/index.md` and `research/paper/`. Nothing in Track B touches it.
- **Track B** (team-reward RL of Qwen3-4B swarms): implemented on the M5 Pro with `make test` green. No GPU or
  Colab run has been launched, and each launch needs the user's go. Design files exist for `track-b-r0`, `-r2a`,
  `-r3`, `-tsearch` and `-llama`, all with empty verdicts.
- **Machines** (`AGENTS.md`):
  - the M5 Pro does implementation and data prep, and controls the Colab VM;
  - this laptop (the Air, 16 GB) controls the GPU box over ssh and runs no model;
  - the rented A100-40GB Linux box runs RL and every vLLM evaluation;
  - the Colab VM runs the llama.cpp rows and is driven from the M5 Pro, not from here.
- **Open decision, not this laptop's:** the question count for the T-Search rows 11-14, which run on Colab.
- **Blocker:** the open datasets are not prepared yet (section 3).

## 3. Blocker before `trackb.sh push`: the open datasets

`trackb.sh push` refuses until `data/eval/opendev/dataset.json` and `data/eval/opentrain/dataset.json` exist.
On the box, `sid-train check` then compares the box's `data/wiki18/identity.json` with the index the gold
passages were computed on.

**Planned path: prepare on the M5 Pro**, which also needs the same files for Colab row 12, and send them as a
second, small zip. They are open-licence question sets (HotpotQA CC BY-SA 4.0, 2WikiMultiHopQA Apache-2.0,
MuSiQue CC BY 4.0) with no BCP data, so email is fine. On the M5 Pro, when no benchmark run is active:

```bash
make data-trackb        # 1st run: wiki18-v1 (11 GB download, ~25 GB extracted), then asks for a restart
make down && make up    # search-svc loads wiki18-v1 only if it existed at startup
make data-trackb        # 2nd run: opendev, opentrain and their slices
cd .. && zip -r ~/Desktop/AgenticSearch-trackb-data.zip AgenticSearch/data/eval/opendev \
  AgenticSearch/data/eval/opentrain AgenticSearch/data/wiki18/identity.json \
  AgenticSearch/configs/slices/opendev.json AgenticSearch/configs/slices/opentrain.json
```

On this laptop, unpack it over the folder: `unzip -o AgenticSearch-trackb-data.zip -d ~`.

**Fallback: prepare on this laptop.** This needs about 40 GB free disk and the JDK and tokenizer from 4.1. Send
the resulting files back to the M5 Pro, so Colab and the GPU box use identical datasets.

```bash
make sync
uv run --project services/search --frozen sid-search prepare-wiki18
serving/start_search.sh &        # search-svc alone on :8100; it skips corpora whose index is missing
uv run --project evaluation --frozen sid-eval prepare opendev opentrain
```

## 4. Downloads, by machine

### 4.1 This laptop (controller)

| What | Source | How |
|---|---|---|
| uv | astral.sh | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Python 3.12 | uv-managed | automatic on the first `uv sync` |
| Python dependencies of `evaluation` and `training` | PyPI, pinned in each `uv.lock` | `ops/trackb/air/trackb.sh air-setup` |
| All projects (for `make test`) | PyPI; the harness from GitHub `turbo-llm/t-search-harness@997a0ba` (public) | `make sync` |
| rsync (optional) | Homebrew | `brew install rsync`; the scripts also work with macOS openrsync |
| ssh key registered with the GPU provider | the user | path goes into `TB_KEY` in `remote.env` |

Only for the section 3 fallback:

| What | Source | Destination |
|---|---|---|
| Temurin JDK 21, macOS aarch64 | `https://api.adoptium.net/v3/binary/latest/21/ga/mac/aarch64/jdk/hotspot/normal/eclipse` | extract to `tools/jdk/` (so `tools/jdk/Contents/Home/bin/java` exists) |
| T-Search tokenizer | `https://huggingface.co/t-tech/T-Search/resolve/bf0b272e0f69921ec39040807336602758448099/tokenizer.json`, sha256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` | `models/tsearch-tokenizer.json` |
| wiki18-v1 index and the open question sets | see 4.2 and 4.5 | downloaded by the commands in section 3 |

No GGUF models, no llama.cpp and no BCP data belong on this laptop.

### 4.2 GPU box: downloaded by its own bootstrap (`trackb.sh bootstrap`)

Listed for checking; don't download these on this laptop. The box needs at least 150 GB of disk and outbound
internet.

| What | Source |
|---|---|
| uv, Temurin JDK 21 (Linux) | astral.sh, adoptium.net |
| T-Search tokenizer | as in 4.1 (sha256-checked) |
| project environments | the `uv.lock` files in this zip |
| `openpipe-art[backend]==0.5.24` with CUDA 12.8 torch | PyPI and the PyTorch index, into `training/.venv` |
| wiki18-v1 (BM25, 21,015,324 passages) | `https://rgw.cs.uwaterloo.ca/pyserini/indexes/lucene/lucene-inverted.wikipedia-dpr-100w.20260508.deb4c7b.tar`, 11,078,635,520 bytes, md5 `1ef94a97f2ac418577d1e6a9ecf44806` |
| `Qwen/Qwen3-4B-Instruct-2507` weights | HF snapshot at bootstrap time; the revision is recorded as `base_revision` in `logs/trackb/bootstrap.json` |
| vLLM 0.34.0 (R3 only) | `uvx` in `ops/trackb/gpu/serve_vllm.sh` |

### 4.3 Colab VM: downloaded by `ops/colab/vm/bootstrap.sh`

The Colab VM is driven from the M5 Pro, not from this laptop. Its bootstrap downloads:
- the llama.cpp b12521 source, built for CUDA;
- the T-Search Q5_K_M and Qwen3-4B Q8_0 GGUFs from `serving/models.lock`;
- the tokenizer, JDK 21 and wiki18-v1 (identity-checked);
- an f16 Qwen3-4B base built at the GPU box's `base_revision`.

### 4.4 A machine that runs Track A locally

This means Apple Silicon with 64 GB of unified memory, like the M5 Pro; not the Air. Setup is `make artifacts sync lock data`;
add `make searchswarm` or `make wideseek` only for those variants. Keep the folder outside `~/Desktop`,
`~/Documents` and `~/Downloads`, because launchd jobs can't read them.

Models (`serving/models.lock`):

| Role | Repo@revision | File (in `models/`) | Bytes | sha256 |
|---|---|---|---|---|
| T-Search searcher | `t-tech/T-Search-GGUF@5e5a39987b20533c6bf09ca10d3c0c6e81eae067` | `T-Search-Q5_K_M.gguf` | 25,346,484,064 | `57e9bbd451bdd06e20d2bd1affb8d9319cf1ff807086d64ff31dfe5b72102ea7` |
| Qwen coordinator | `unsloth/Qwen3-4B-Instruct-2507-GGUF@a06e946bb6b655725eafa393f4a9745d460374c9` | `Qwen3-4B-Instruct-2507-Q8_0.gguf` | 4,280,405,600 | `391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068` |
| snippet tokenizer | `t-tech/T-Search@bf0b272e0f69921ec39040807336602758448099` | `tsearch-tokenizer.json` (from `tokenizer.json`) | 19,989,325 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| SearchSwarm (F-ss variants; optional) | built from `SearchSwarm/SearchSwarm-30B-A3B@3d9b3b649d89bf6ef901ef0a0b7a9b97e990cb22` by `make searchswarm` | `SearchSwarm-30B-A3B-Q5_K_M.gguf` | 21,725,581,312 | `c1192cb26846136d8fc5a99b5b161c9496424d51b9a51d6ccc5792dc1902ba05` |
| WideSeek (F-ws-tree; optional) | built from `WideSeek-R1/WideSeek-R1-4b@e32921455e24cfb2f57d85160b5254ce057eda7e` by `make wideseek` | `WideSeek-R1-4B-Q8_0.gguf` | 4,280,405,376 | `1c99671dcb2ee84cc6c24dbbc39e8313db6460d087ced591f19939aab6d985e0` |

The two built GGUFs come from llama.cpp b12521: `convert_hf_to_gguf.py --outtype bf16`, then `llama-quantize`.
Their sha256 can differ if the build differs; `models.lock` also pins every source safetensors file.

Tools:
- llama.cpp b12521, from `https://github.com/ggml-org/llama.cpp/releases/download/b12521/llama-b12521-bin-macos-arm64.tar.gz`;
- Temurin JDK 21, macOS aarch64 (URL in 4.1);
- process-compose (`brew install f1bonacc1/tap/process-compose`);
- uv.

`make artifacts` fetches llama.cpp, the JDK, the T-Search and coordinator GGUFs and the tokenizer.

Data (`make data`):

| What | Source | Destination |
|---|---|---|
| BCP BM25 index (eval only) | HF dataset `Tevatron/browsecomp-plus-indexes@b3f37f70c33829eb09d04784a54277a31871fd63`, `bm25/` (~2 GB) | `data/bcp/indexes/bm25` |
| BCP queries (eval only) | HF dataset `Tevatron/browsecomp-plus@144cff8e35b5eaef7e526346aa60774a9deb941f`, decrypted locally by `sid-eval prepare` | `data/eval/bcp/` |
| BCP qrels | `texttron/BrowseComp-Plus@046949032b0328319cc9a02663a759ec601d9402`, `topics-qrels/qrel_evidence.txt` and `qrel_golds.txt` | `data/eval/bcp/` |
| SciFact (smoke tests) | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip` | `data/scifact/`, `data/eval/scifact/` |

Decrypted BCP data stays on that machine: never in git, email, Colab, the GPU box or any tuning prompt.

### 4.5 Open Track B question sources (fetched by `sid-eval prepare opendev opentrain`)

| Source | HF dataset@revision | Licence |
|---|---|---|
| HotpotQA (distractor) | `hotpotqa/hotpot_qa@1908d6afbbead072334abe2965f91bd2709910ab` | CC BY-SA 4.0 |
| 2WikiMultiHopQA | `framolfese/2WikiMultihopQA@fe713bfbd1afbca1a65246741a75890405d56a3a` | Apache-2.0 |
| MuSiQue (answerable) | `bdsaglam/musique@22873a405dd809893b22ada0b499299fb612d2df` | CC BY 4.0 |

## 5. First steps on this laptop

```bash
unzip AgenticSearch-transfer-<date>.zip -d ~    # creates ~/AgenticSearch
cd ~/AgenticSearch
curl -LsSf https://astral.sh/uv/install.sh | sh
ops/trackb/air/trackb.sh air-setup              # sid-train (no ART) and sid-eval
uv run --project training --all-groups pytest -q training/tests   # no ART, no GPU needed
cp ops/trackb/air/remote.env.example ops/trackb/air/remote.env    # fill in after renting the GPU
```

Keep the folder at `~/AgenticSearch`, not under `~/Desktop`, `~/Documents` or `~/Downloads`: `trackb.sh autopull`
is a launchd job, and launchd can't read those folders. Run `make sync && make test` before changing code outside
`training/`.

Then unpack the dataset zip (section 3), rent the GPU and follow `docs/track-b/README.md` from section 3
("Renting the GPU"). Before every GPU launch, the matching `research/experiments/track-b-*.yaml` must be current,
and the user must say go.

## 6. Moving work back to the M5 Pro

- The Air's copy is authoritative for training code and Track B results. The M5 Pro's copy is authoritative for
  the Colab rows (`track-b-ts-*`, `track-b-ll-*`).
- Results: run `ops/trackb/air/export_results.sh --adapters tb-r2a:<step>,...` here, copy the tarball by hand,
  then run `ops/trackb/import_results.sh` on the M5 Pro.
- Code changes: with the user's OK, make a local commit right after unpacking ("as transferred"), so later changes
  can be sent back as a patch (`git format-patch`).

## 7. Rules that matter most here

The full list is in `AGENTS.md`.

- No BrowseComp-Plus data on this laptop, on the GPU box or on Colab, and never in email.
- Every GPU or Colab launch needs the user's go; write or update the design file first.
- Never push `models/`, `tools/`, venvs, `runs/` or `ops/trackb/air/remote.env` to the box.
- On the box, call `training/.venv/bin/sid-train`, never `uv run --project training`.
- `configs/trackb.yaml` is frozen per arm; a changed value needs a new arm name.
- Warm starts are never redone or deleted; prune only checkpoints the Air has verified.
- Commit or push only when the user asks.
