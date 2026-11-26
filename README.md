# AgenticSearch — Multi-Agent Retrieval Swarms (Stage 1)

Fully local retrieval stack: a LangGraph orchestrator fans one question out to T-Search agents
through a single gateway, fuses their rankings with RRF, and (for the D variants) lets a Qwen
coordinator decide how many agents to use and what each should focus on. The E and F variants run
the agents as one team inside the gateway: a shared mailbox, and agents that start their own
teammates.

```
sid-eval (LangGraph orchestrator) ──plan/assess──► coord-llm   :8001  llama-server, Qwen3-4B-Instruct-2507 Q8_0
        │
        ├──POST /v1/retrievals──► tsearch-gateway :8200 ──chat──► tsearch-llm :8000  llama-server, SERVE_MODEL (T-Search Q5_K_M)
        └──POST /v1/teams───────►  (unchanged harness,   ──search─► search-svc  :8100  Pyserini BM25, frozen corpora
                                    team runtime)
```

## Layout

| Path | What |
|---|---|
| `contracts/` | `sid_contracts`: pydantic wire types shared by every component (`WorkerTask`, `WorkerResult`, `Plan`, `RunOutput`, `RunManifest`, …) |
| `services/search/` | search-svc: BM25 over frozen indexes, 512-token snippets (T-Search tokenizer), corpus registry, query cache |
| `services/gateway/` | tsearch-gateway: the only process that imports `t-search-harness@997a0ba`; job API, team runtime, slot leases, telemetry, traces |
| `orchestrator/` | LangGraph run graph, Qwen coordinator, gateway runner, variant registry, RRF, SQLite checkpointing |
| `evaluation/` | dataset preparation, frozen slices, variant runner, metrics, paired bootstrap, reports, trajectory export |
| `serving/` | llama-server launch scripts, `serving.env`, per-model profiles (`serving/models/`), `models.lock`, S0 benchmarks |
| `configs/` | harness profiles, agent profiles (`agents/`), variant registry (`variants.yaml`), prompts, corpus definitions, frozen slices |
| `ops/` | unattended runs: `stage1.sh` (one run as a launchd job), `stage1_queue.sh` with `queues/*.queue` (runs back to back) |
| `research/` | experiment designs, generated records and paper tables, hypotheses, paper sections and figures (no query text) |

Each component is its own uv project (Python 3.12); `contracts` is a path dependency. The gateway has
its own environment because the harness pins `openai<2`.

## Setup

```bash
brew install uv f1bonacc1/tap/process-compose
make artifacts   # llama.cpp b12521, Temurin JDK 21, GGUFs at pinned revisions (~30 GB)
make sync        # uv venvs for every project
make lock        # sha256 of every artifact, verified against the Hub -> serving/models.lock
make data        # SciFact + BrowseComp-Plus indexes, registries, decrypted queries, qrels, frozen slices
```

Decrypted BrowseComp-Plus queries live under `data/` (gitignored) and never enter git or prompts.

## Run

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

Infrastructure outages never become silent fallbacks. Coordinator, search-svc and gateway calls retry
for about 10 minutes; after that the query is recorded as an infrastructure failure, and
`--retry-failed` re-runs it (a finished run that lost workers is re-run under `run_id/retry{n}`).
Invalid model output (bad JSON, schema violations) keeps its recorded fallback.

## Long runs (detached)

```bash
EXPERIMENT=bcp-heldout-100 SLICE=heldout:100 PUBLISH_DEV=bcp-dev make bench-start
make progress        # done/total per variant, retries, ETA, service health, disk, recent errors
make bench-status    # launcher state and the last log lines; logs/<experiment>.log has everything
make bench-stop      # interrupts the current queries; they resume on the next start
make bench-start     # with no settings: resume the last run (also after a crash or reboot)
```

`bench-start` loads a launchd user job (`ops/stage1.sh`, plist template `ops/com.sid.stage1.plist`)
that runs `ops/stage1_run.sh`, so the run does not depend on Cursor or a terminal. The job keeps the
Mac awake (`caffeinate`), works offline, runs preflight (`make test`, model files against
`serving/models.lock`, at least 10 GB free, all health checks), starts the services if needed, and
then runs query-major batches (`BATCH=10` by default) of every variant with `--retry-failed`,
writing `report.md` after each batch and `progress.md` after every query. It sends macOS
notifications when a batch finishes, on failure and at the end, and runs `sid-eval publish` at the
end when `PUBLISH_DEV` is set. It never restarts itself; after a crash run `make bench-start` again.
Services keep running after the job ends (`make down` stops them). At preflight it appends the launch
settings to `runs/<experiment>/launch.env` (sourcing it gives the latest) and writes
`runs/<experiment>/serving.json`, which holds llama-server `/props` (chat templates replaced by hashes)
and command lines, captured by `ops/serving_snapshot.py`. Research records read it as provenance.

macOS does not let launchd jobs read `~/Desktop`, `~/Documents` or `~/Downloads`, so the repo must
live elsewhere (a symlink may stay at the old path). Keep the Mac on power with the lid open.

**Queued runs.** `ops/stage1_queue.sh start ops/queues/track-a.queue` loads a second launchd job
(`com.sid.stage1queue`) that runs the queue file's lines (one run's settings each) back to back through
`ops/stage1.sh`. It waits for the active run and starts the next one when the previous run's
launcher reports `done`. It restarts a run that stopped early or made no progress for 3 h, waiting
10 minutes first, at most 6 times per run. `ops/stage1_queue.sh status | stop`; `touch
logs/launchd/stage1-queue.pause` holds all starts; the log is `logs/stage1-queue.log`.

`sid-eval compare bcp-dev:B bcp-dev-v3:D1 ...` prints per-query and mean Recall@10 / nDCG@10 on the
common queries with a paired bootstrap against the first spec. Slices accept `name`, `name:N` (first
N) and `name:a-b` (positions a..b).

**Standing query set.** Every experiment runs `--slice pilot` first: the first 20 BCP dev queries
(`configs/slices/bcp.json`, seed 20261119; qids 1246, 763, 1115, 814, 1128, 1217, 976, 356, 39, 421,
898, 1095, 714, 587, 90, 464, 971, 85, 1073, 1053). It is the same set across experiments, so
results compare directly with `sid-eval compare`. Because choices are tuned on it, confirm a winner
on the rest of dev; the held-out slice is never used for tuning.

## Variants

| Variant | Plan | Worker query |
|---|---|---|
| A | BM25 only (`/rank`, depth 1000) | raw question |
| B | one T-Search agent | raw question |
| C | `max_agents` independent agents + RRF | raw question |
| C-matched | as C, with the per-query agent count D1 chose | raw question |
| D1 | Qwen picks 1..`max_agents` assignments + RRF | question + focus (`d-query-v1`) |
| D2 | Qwen picks 1..`max_agents-1`, then may add one follow-up after reading the fused evidence | question + focus |
| E-C | as C, with the agents sharing a mailbox (messages generated from saves and final rankings) | raw question |
| E-D1 | as D1, with the agents sharing a mailbox | question + focus |
| F | one T-Search root with team tools; it spawns peers and messages them; RRF over every report | raw question; children get a focus brief |
| F-tree | the root spawns children and gets their rankings back from the spawn call; the root's ranking is final | as F |
| F-ss | SearchSwarm-30B-A3B in the peer-forking protocol (windowed document view, fork/message/wait/report) | raw question; forked children |
| F-ss-tree | SearchSwarm-30B-A3B in its native main/sub-agent protocol (`call_sub_agent`, `<report>`, `<answer>`) | raw question |
| F-ws-tree | WideSeek-R1-4B in its native lead/subagent protocol: the lead only calls `create_sub_agents` (up to 10 per call, over up to 10 turns); subagents `search` and `access` | raw question; subagents get the lead's subtask |

Variants are entries in `configs/variants.yaml`, so a new experiment is a new entry or a `--set`
override, not a code change. `--set` takes dotted keys into the team settings and repeats:

```bash
uv run --project evaluation sid-eval run --experiment e-next --dataset bcp --slice dev \
    --variants E-C --set collab.delivery=next_turn --set spawn.max_agents=2
```

Overrides are recorded in the manifest's `variant_config`, so changing a setting under an existing
experiment id is refused; use a new id.

`--max-agents N` sets the cap. The coordinator prompt states it and the JSON schema passed to
llama-server sets `maxItems = N` (N-1 for D2's first wave), so Qwen cannot exceed it; the graph
checks it again.

D2's assessor sees the foci already used, the clues the agents left unresolved, and the first
1,200 characters of each of the top 5 fused documents (coordinator prompts `coord-v2`).

## Teams (E and F variants)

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

Spawn admission is atomic: a request over the cap, the depth or child limit, too close to the
deadline, or with a focus too similar to an existing one is refused, and the model is told why.

An agent profile is the whole model-specific layer: the loop (`tsearch` drives the unchanged harness;
`generic` drives any OpenAI-compatible chat model), endpoint, document view (`native`, or `sid`:
six-digit ids, snippet windows, already-seen masking, ranged reads), tool format (`openai` or
`hermes` text calls), tool names, schemas and descriptions, prompt files under
`configs/prompts/team/`, sampling, turn messages, report mode (tool or text, padding, forced final
prompt) and context limit. An agent that reaches its context limit has its newest tool output cut to
fit and gets one forced call to report or answer, so a long rollout is not lost. Trying another
model is a new profile plus a serving profile, not a code change. `qwen4b-generic` runs the peer-forking protocol on the coordinator model, which is a quick check of
the generic loop without swapping models:
`--variants F-ss --set agent_profile=qwen4b-generic`.

Team state (agents, mailbox, deliveries, document maps) is committed to
`runs/gateway/teams.sqlite` before anything acts on it. After a gateway crash, unfinished teams
resume. Finished agents are never re-run, and unfinished ones restart as a new attempt under the same
agent ids. A spawn issued again maps onto the child that already exists. Messages are delivered at
least once.

The report adds a collaboration and spawning table: messages, delivered rate, delivery lag, uptake,
useful messages, duplicate queries, pairwise overlap, team documents, spawns and refusals, documents
only children found, abstentions, admission violations and team stop reasons. `compare` adds
agents, model calls, tokens and messages per query, so equal-compute comparisons are visible.
`C-matched:<variant>` (for example `C-matched:F`) runs C with the agent count the team used on each
query.

## External baseline (Astra: GPT via Codex, BM25 only)

```bash
uv run --project evaluation sid-eval astra --experiment astra-dev --dataset bcp --slice dev:6-10
uv run --project evaluation sid-eval compare bcp-dev:B bcp-dev-v3:D1 astra-dev:astra-1 astra-dev:astra-n
```

`codex exec` runs the model (default `gpt-6.1-sol`, effort `high`) with one tool, `search_corpus`,
served by `sid_eval.bm25_mcp`: the same search-svc endpoint and 512-token snippets as T-Search, on a
separate search-svc instance (:8101) so the ladder run is not slowed. Modes: `astra-1` (one agent),
`astra-n` (spawns sub-agents, at most `--max-agents` in total counting the root) and `astra-closed`
(no tools; how much the model already knows). Each agent may make at most `--max-searches` searches
(default 70, about the 90th percentile of T-Search sessions on dev). Codex starts one BM25 server per
agent, so the budget is per agent, and a registry shared by a run's servers refuses searches from
agents beyond the cap.

Only the model calls leave the machine. The user's Codex config is ignored (no personal MCP servers,
plugins or memories), web search is disabled (it runs on OpenAI's side, so only config can turn it
off), there is no shell, the sandbox is read-only, the working directory is an empty temp directory,
and sessions are ephemeral. The built-in tools that remain (a JavaScript sandbox without network or
file APIs, sub-agent tools, goals, image viewing) cannot reach files or the internet; sub-agents get
the same tool set. Every run's event log is audited and a run that used anything else is recorded as
invalid. Codex streams only the root agent's events; sub-agents' searches are in the BM25 server log
(`runs/<exp>/<mode>/traces/<query>/searches.jsonl`). Answers are matched against the gold answer
heuristically (normalized equality or containment).

## Model isolation

`TSEARCH_SLOTS` (default 3) sets llama-server `--parallel` and the gateway's slot count; the gateway
refuses to start if they differ. Each slot has its own KV cache and recurrent state. A T-Search
session leases one slot for its whole `retrieve()` call and every request is pinned to it with
`id_slot`, so no other agent can evict or interleave with its context. Extra sessions wait in the
gateway's FIFO queue (429 when full). Deadlines and cancellation take effect only between model
calls; nothing aborts an in-flight generation.

With one slot, exactly one agent uses the model at a time. More slots give more aggregate throughput
(about 12% for two), but batched kernels change floating-point reduction order, so a temperature-0
session run next to another one diverges from the same session run alone
(`serving/bench_slots_mtp_*.json`). The default is 3 slots so a team of 3 runs its agents at the same
time (about 28 GB for T-Search). The slot count is recorded in the manifest: resume an experiment
started on one slot (`bcp-dev`, `bcp-dev-v3`) with `TSEARCH_SLOTS=1 make up`.

Teams need one slot per agent running at once (`min(max_live, team cap)`; a tree team started from
one root needs one fewer, because the root gives its slot back while its children run). Team runs
default to `slots // team slots` teams in flight (1 with 3 slots), and preflight refuses a higher
`--concurrency`. On one slot, `TSEARCH_SLOTS=1
SID_GATEWAY_TEAM_RELAY=1 make up` runs a team's agents one at a time (relay; `wait` is disabled);
without the flag a single-slot gateway refuses multi-agent teams. While an agent is blocked in
`wait` or a tree spawn, it lends its slot to the queue.

## Serving another model

```bash
make serve-model MODEL=searchswarm   # stops the stack, starts it with serving/models/searchswarm.env
make serve-model MODEL=tsearch       # back to T-Search (the default)
make searchswarm                     # download at a pinned revision, verify, convert, quantize Q5_K_M, lock
```

`serving/models/<name>.env` holds the GGUF path, served alias, context per slot, KV cache type and MTP
setting; `SERVE_MODEL` selects one (default `tsearch`). A run never silently uses the wrong model.
Preflight refuses a variant whose harness or agent profile expects a different model alias. The
gateway answers 503 to such a job (recorded as an infrastructure failure, so `--retry-failed`
re-runs it), and a team left unfinished under another model waits in the store until that model is
served again. SearchSwarm (Qwen3-MoE 30B-A3B, Q5_K_M, q8_0 KV, 3 x 64k slots)
needs about 32 GB. `serving/models.lock` pins the downloaded safetensors (git blob sha1 / LFS sha256
checked against the Hub) and the sha256 of the GGUF built from them.

WideSeek-R1-4B (`make wideseek`; Qwen3-4B dense, thinking, Q8_0, q8_0 KV, 10 x 32k slots) needs about
31 GB, so it is served alone: the coordinator is not needed (`start: root`), so start only
`SERVE_MODEL=wideseek process-compose up --detached --tui=false tsearch-llm search-svc tsearch-gateway`.
Run F-ws-tree with `--max-agents 101`: the lead plus up to 10 subagents per batch and 10 batches,
at most 10 subagents running at once, one query at a time. The `wideseek-native` profile copies the
upstream prompts, tool schemas and message formats, with these differences: `access` returns the
first 5,000 characters of the document instead of an LLM summary of the page; an agent out of turns
gets one forced final turn instead of failing; each model call is capped at 4,096 tokens; and the
prompts ask subagents to cite document ids and the lead to list its sources (see Metrics).

## Trajectory export

```bash
uv run --project evaluation sid-eval export-trajectories bcp-dev:F [--out FILE] [--for-training]
```

Writes one JSON line per agent per query (default `runs/<exp>/<variant>/trajectories.jsonl`):
lineage, every model call (prompt as message count plus tool set, raw output, parsed calls, usage,
timing), messages sent and received, the final ranking, and rewards (team recall@10, the agent's own
recall@10, and documents only this agent contributed to the top 10). Each call's prompt is checked
against the hash the gateway recorded (`prefix_ok`). Datasets marked `eval_only` in
`configs/corpora.yaml` (BrowseComp-Plus) are refused with `--for-training`; training data comes from
open datasets only.

A `request_id` (`run_id/task_id/a{attempt}`) is an idempotency key: resubmitting the same task
returns the existing job, and reusing the key for a different task is rejected with 409.

## Telemetry (sizing context, slots and memory)

The gateway appends local JSONL to `runs/telemetry/<stream>-YYYY-MM-DD.jsonl` while it runs:

| Stream | One record per |
|---|---|
| `llm_calls` | chat request: owner, profile, slot, `max_tokens`, usage, finish reason, server timings (prefill, decode, cached tokens, draft acceptance), requests in flight |
| `slot_leases` | slot lease or abandoned wait: queue wait, hold time, queue depth |
| `agents` | finished session or team agent: status, termination, peak context, usage |
| `samples` | 5 s tick (`SID_GATEWAY_TELEMETRY_SAMPLE_S`, 0 = off): each llama-server's `/slots` and `/metrics`, process RSS, system memory and swap, the gateway's slot pool and queues |
| `gateway` | gateway start/stop with settings, llama-server props and the serving env |

Samples take about 70 MB a day. Summarize with:

```bash
uv run --project evaluation sid-eval telemetry [--since 2026-11-21] [--experiment E] [--out FILE]
```

It reports per model and profile the context agents needed against the slot's `n_ctx` (with a "fit"
size covering 99% of agents), how agents ended, Recall@10 of queries where an agent hit its context
limit against the rest (joined on `run_id`), output length against `max_tokens`, prefill/decode
speed and time to first token by concurrency, server throughput by busy slots, slot utilization and
waits, and memory.

## Metrics

Recall@10 follows the T-Search protocol: truncate the ranking to 10, map chunks to documents,
de-duplicate, compute recall against `qrel_evidence`. Also reported: nDCG@10, Recall@20 (when the
ranking is deep enough), gold-document recall, trajectory recall, invalid IDs, finalized and
fallback rates, latency and token cost, and paired bootstrap 95% CIs (10k resamples). Failed or
missing queries score zero and are never dropped.

Agents that answer in text (`report.mode: plain`, such as WideSeek's lead) have no ranking of their
own. Their ranking is the documents their final answer cites, padded to the cutoff from the
`report.pad` tiers: documents the subagents cited, then ones they read, then ones they saw. Two
Recall@10 values are reported for such a team: `recall@10` (team, padded) and `recall@10_lead`
(only the documents the lead cited, with no padding).

## Experiment records (`research/`)

`research/` (tracked in git, unlike `runs/`) holds what the paper needs:
- `hypotheses.yaml`;
- one hand-written design per experiment in `experiments/<exp>.yaml`: hypotheses, rationale, constraints, setup, launch commands, comparisons, and the verdict once the run is done;
- auto-generated records in `records/<exp>.json` and `.md`, validated by a pydantic schema exported to `schema/`;
- `ledger.jsonl`, `index.md`, and paper tables in `paper/generated/` (Markdown, CSV, LaTeX).

`sid-eval report` rebuilds the record after every batch. `sid-eval progress` appends a ledger line when an experiment's finished-query counts change. Both hooks are best-effort and never fail a run.

Records hold query IDs and numbers only, never query, answer or document text.

```bash
uv run --project evaluation sid-eval research record --experiment pilot-d   # or --all
uv run --project evaluation sid-eval research index | paper | schema
uv run --no-project --with matplotlib python research/scripts/figures.py pilot-d
```

`.cursor/rules/experiment-logging.mdc` makes agents write the design file before launching a run and fill in the verdict after it finishes.
