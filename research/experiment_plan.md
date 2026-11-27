# Swarm paper: experiment plan

Maintained copy of Part 2 and the appendix of the Cursor plan "Swarm paper logging + experiment plan" (copied 2026-11-23 18:10). Track A is done and written up. Track B's implementation was approved on Mon 23 Nov; no GPU run is launched yet.


**Main hypothesis:** complex multi-constraint queries need more search paths and evidence than one agent's context and budget hold. A swarm should find more gold evidence than one agent, and more than the same number of independent agents, at comparable compute. The swarm means:
- divided focus;
- a reader that checks the evidence and sends follow-ups;
- later, peers that fork and message each other.

**Sub-hypotheses:**
- H1: decomposition beats independent sampling (D1 vs C-matched and C).
- H2: a coordinator with deep evidence reading and one follow-up agent (D2-deep) beats one agent (B) and independent agents (C, C-matched).
- H3: messaging adds unique relevant evidence (E-D1 vs D1).
- H4: self-organised spawning needs training; prompt-only models don't spawn.
- H5: with the same model size, agent cap and RL budget, a decentralised swarm (peers fork and message each other) trained with a shared team reward beats a central coordinator trained the same way, and the gap widens with training.

## Track A: focused directional pass (no RL, the local host)
**Goal:** a quick directional answer before more runs: do a central coordinator, deep reading and one follow-up agent beat B, C and C-matched?

**Shared setup for all three runs:**
- **Queries:** the 20-query `pilot` slice, identical to bcp-dev's `dev:20` (slice sha `8ae97353…`).
- **Models:** Qwen3-4B-Instruct-2507 Q8_0 as coordinator; T-Search Q5_K_M (35B MoE) as search agents; BM25 over BCP.
- **Run settings:** 3 T-Search slots × 65,536 context, deadline 5400 s, `BATCH=5`.

```mermaid
flowchart LR
  phase1["pilot-d phase 1: D1, D2-deep, ends about 21:15"] --> phase2["pilot-d phase 2: B, C, C-matched, about 8 h"]
  phase2 --> d4["pilot-d4: D1, D2-deep with 4+1 agents, about 7 h"]
  d4 --> verdict["Track A verdict and Track B go/no-go"]
```

**Unattended scheduling (set up Saturday 20:28):**
- `ops/stage1_queue.sh` runs as its own launchd job (`com.sid.stage1queue`), so it keeps going without Cursor.
  - It reads [ops/queues/track-a.queue](ops/queues/track-a.queue): one line of settings per run, matching the three runs below.
  - It waits for the active run, starts the next one with `ops/stage1.sh start` once the previous run's launcher reports `done`, and restarts a run that stopped early. Restarts resume where the run stopped, wait 10 minutes first, and are capped at 6 per run.
  - It also restarts a run with no progress for 3 h (twice the deadline).
- **Controls:**
  - `ops/stage1_queue.sh status | stop`;
  - `touch logs/launchd/stage1-queue.pause` holds all starts;
  - log in `logs/stage1-queue.log`.
- **A 30-minute health check** from the agent session diagnoses and fixes anything the queue can't, such as services that stay down or failing tests.
- **Every stage start runs `make test`** (preflight), so code changes made while the runs proceed must keep the test suite green.

1. **pilot-d, phase 1 (done Sat 21:03, 20/20, no failures): D1 vs D2-deep, 3+1 agents.**
   - D2-deep reuses D1's plan and 3 agents, then adds deep reading and at most one follow-up agent.
   - Measured: D1 904 s per query, D2-deep 324 s per query on top of that.
   - **Result, a tie under the decision rule:**
     - Recall@10: D1 0.511, D2-deep 0.532 (+0.022, 95% CI [-0.008, +0.069], 2 wins / 1 loss).
     - nDCG@10: D1 0.470, D2-deep 0.509 (+0.039, [-0.001, +0.092], 6 wins / 2 losses).
   - **Cost:** D2-deep uses 3.85 agents and 2.12M tokens per query against D1's 2.95 and 1.67M (+27%).
   - **Follow-up and reading:** follow-up on 18/20 queries; reading covered 7.4 clues and 18.7 chunks per query, with 5% of clues unsupported.
2. **pilot-d, phase 2 (done Sun 01:56, 20/20 each, no failures): B, C and C-matched.**
   - **Recall@10 / nDCG@10:** B 0.406 / 0.425, C 0.493 / 0.452, C-matched 0.493 / 0.434, D1 0.511 / 0.470, D2-deep 0.532 / 0.509.
   - **Verdict: several agents beat one, but coordination does not yet beat independent agents.**
     - D2-deep vs B: +0.126 (CI [+0.022, +0.259], 8 wins / 1 loss).
     - D2-deep vs C and C-matched: +0.039, a tie.
     - D1 vs C-matched: +0.018, a tie.
     - So H2 holds against B only, and H1 is not supported at 3 agents.
   - **Deep reading reorders rather than adds:** against D1, it changed Recall@10 on 3 queries and only reordered gold on 5 more.
   - **Noise:** the B rerun is 0.062 below bcp-dev's B on the same queries.
   - **Recall@10 per 1M tokens:** B 0.77, C 0.29, D1 0.31, D2-deep 0.25.
   - **Same experiment and same services:** the configuration pins match and every comparison is paired.
   - **Why not extend bcp-dev's C:** the queries are the same, but bcp-dev ran with 1 slot and an 1800 s deadline. C's query 763 took 2083 s, so C there had less room than D. Resuming bcp-dev is also blocked by pin drift: the models lock has grown, and bcp-dev used 1 slot instead of 3.
   - **The B rerun does double duty:** it serves as C's first worker (`w0`), and it gives an approximate noise check against bcp-dev's B (0.468).
   - **Queued** (starts once phase 1 is done): `EXPERIMENT=pilot-d SLICE=pilot VARIANTS=B,C,C-matched MAX_AGENTS=3 DEADLINE_S=5400 BATCH=5`. Concurrency is the runner default of 2 queries for single-agent and replicate variants.
3. **pilot-d4 (done Sun 08:59, 20/20 each, no failures): D1 vs D2-deep with 4+1 agents.**
   - **Results (Recall@10 / nDCG@10):**
     - D1: 0.544 / 0.533, at 3.70 agents and 1.97M tokens per query.
     - D2-deep: 0.557 / 0.558, at 4.65 agents and 2.39M tokens per query.
   - **Width doesn't help:** both are ties against their 3-agent versions, with even win/loss counts. D1 +0.034; D2-deep +0.025.
   - **D2-deep vs D1:** nDCG@10 +0.025 (CI [+0.005, +0.050]); Recall@10 +0.013. A small but consistent ranking gain.
   - **Against pilot-d's controls, at unequal agent counts:**
     - vs B: Recall@10 +0.152 (CI excludes zero).
     - vs C: Recall@10 +0.065, a tie; nDCG@10 +0.106 (CI [+0.006, +0.234]).
   - **Launched by the queue:** `EXPERIMENT=pilot-d4 SLICE=pilot VARIANTS=D1,D2-deep MAX_AGENTS=4 DEADLINE_S=5400 BATCH=5 CONCURRENCY=1`
   - **Why a new experiment:** `reuse_wave` reads D1 rows from the same experiment, so D1 with 4 agents can't share pilot-d.
   - **Slots:** with 3 slots the 4th agent waits for a free one. That makes the run slower but leaves the quality budget unchanged.

Total after pilot-d phase 1: about 15 h, ending around midday Sunday. In practice all three runs finished at 08:59 Sunday.

4. **pilot-d4 phase 2, equal-agent controls (done Sun 15:15, 20/20, no failures).**
   - **Results (Recall@10 / nDCG@10):**
     - C4: 0.508 / 0.491.
     - C-matched: 0.498 / 0.485, at 3.70 agents.
   - **At equal agents:**
     - D1 vs C-matched: Recall@10 +0.046 ([-0.037, +0.155], 5 wins / 3 losses).
     - D2-deep vs C4: Recall@10 +0.050 ([-0.048, +0.177], 5/2); nDCG@10 +0.067, CI includes zero.
     - Both are ties, but they lead in the same direction as pilot-d.
   - **Saturation:** C4 vs C3 is +0.015, so more independent agents saturate.
   - **What:** C4 (4 independent agents, all fresh rollouts) and C-matched (C4 cut to D1's per-query agent count).
   - **Queue:** `ops/queues/track-a-controls.queue`.
   - **Why:** it gives an exact equal-agent control for D1 at 4 agents, and the nearest control for D2-deep 4+1 (4.65 agents).
   - **Why not C5:** pilot-d4 pins `max_agents=4`, so the launch was refused before any query ran. An exact C5 would need a new experiment with D1, D2-deep and C all at `max_agents=5`.

**Measured wall time (used for the Track B local runtime estimates):** per query, p50: B 510 s; C (3 agents) 973 s; C4 1,813 s; D1 (4 agents) 1,011 s, plus 252 s for D2-deep on top. Per 20 queries, elapsed: B with C3 4.9 h; D1 with D2-deep 4+1 7.0 h; C4 6.2 h.

**Track A verdict (pilot, 20 queries):**
- **Several T-Search agents beat one:** D2-deep vs B is +0.126 at 3+1 and +0.152 at 4+1, with both CIs excluding zero.
- **Coordination does not beat independent agents on Recall@10 by the pre-set 0.1 margin:**
  - D1 vs C-matched: +0.018 at 3 agents and +0.046 at 4.
  - D2-deep vs C: +0.039 at 3+1; +0.050 vs C4 at 4+1.
  - So H1 is not supported, and H2 holds against B only.
  - The lead is consistent in direction (+0.02 to +0.05) but within noise on 20 queries.
- **Deep reading and the follow-up mostly improve ranking:** nDCG@10 +0.039 and +0.025 over D1; Recall@10 changes on only 2–3 queries.
- **Width (4+1 vs 3+1) is a tie.**
- **Run-to-run noise:** about 0.06 Recall@10 between two B runs.

**Decision (Sun 21:00):** stop runs and write up Track A as-is; Track B is not approved. The write-up is in `research/paper/sections/`, built into `research/paper/build/paper.md`.

**Mon 23 Nov:** Track B's design was refined in discussion; the result is the Track B section and the appendix below. Track B is still not approved.

**Track B go/no-go (background):** The rule above ("If D2-deep doesn't beat C … rethink before spending on Track B") is triggered.
- **Reading for go:** Track A shows that prompt-only central coordination gives small gains. That matches Track B's premise that training is the missing lever.
- **Caveat:** R2c reuses the D2-deep design, whose follow-up mostly reorders documents rather than finding new ones.
- **C4 result:** the tie holds at equal agents.
- **What would resolve the 0.02–0.05 gaps:** more dev queries. Paired CIs on 20 queries are about ±0.1; about 100 queries would bring that to about ±0.045.

**Reading the results:**
- **H2, directional yes:** D2-deep beats B, C and C-matched on R@10 (nDCG@10 alongside) by at least 0.1. On 20 queries, smaller gaps count as ties.
- **H1:** D1 vs C-matched, where C-matched uses the same number of agents per query as D1.
- **Width:** pilot-d4 vs pilot-d shows whether one more agent helps.
- **Caveat on compute:** D2-deep uses up to 4 agents and pilot-d4 up to 5, while C uses 3. Report tokens and R@10 per 1M tokens; the paper needs equal-agent C runs (C4 and C5).
- **If D2-deep doesn't beat C:** deep reading plus follow-up isn't the lever. Rethink before spending on Track B.
- **If D2-deep still ties D1 on all 20 queries:** deep reading adds nothing at 3+1, and pilot-d4 then mainly tests width (one more agent).

**Deferred (later, for the paper):**
- D2 with the brief assessor on the reused D1 wave, to isolate deep reading.
- C5, the exact equal-agent control for pilot-d4 (C4 is done).
- A dedicated B noise run (a second B inside one experiment).
- E-D1 (messaging, next-turn delivery) vs D1, which tests H3.
- A larger local coordinator (Qwen3-30B-A3B Q4; check memory first).
- The best configuration vs B vs C on the 100 held-out queries: about 5 days, and it needs your explicit approval.
- Qwen + T-Search D2-deep on Track B's open dev questions: now Track B evaluation row 12, the T-Search reference line. Its question count is an open decision (see Track B).
- Optional local reference rows from pre-trained orchestrators (MATPO-14B as coordinator, through a protocol adapter); see the appendix.
- Documented negatives, not rerun: F and F-ss prompt-only (no model spawns), and ws-pilot (team R@10 0.041). Both motivate H5.

**Reference numbers already measured:**
- bcp-dev, 20 queries: B R@10 0.468.
- bcp-dev, 5 queries: A 0.000, B 0.349, C 0.549, D1 0.492, D2 0.692.
- astra-dev (gpt-6.1-sol, dev:6–10): one agent 0.889, up to 3 agents 0.911. This is a frontier reference, not comparable compute.

## Track B: RL-trained decentralised swarm against its controls (Qwen3-4B, one A100-40GB, R2a first, open data only)
**Status:** implementation approved and completed on the local host on Mon 23 Nov 2026 (`make test` green; uncommitted); no GPU run is launched, and each launch needs your go. This section includes every decision from that day's discussion. Still open: the question count for the T-Search rows.

**Update Tue 24 Nov: Colab replaces the local host for the llama.cpp rows.** RL and every vLLM evaluation stay on the rented GPU box (controlled from the controller host). The work planned for the local host's GPU, the T-Search rows 11–14 and the llama.cpp scores of the 4B rows, runs on a Google Colab VM (Google AI Ultra, A100 80 GB) controlled from the local host with `ops/colab/colab.sh`. The two paths are independent. Rows 11 and 12 use Track A's coordinator (the Q8_0 GGUF at temperature 0 and seed 0; row 11 adds R2c's LoRA), so row 12 is Track A's D2-deep on open dev and needs nothing from the GPU box. No BCP data goes to Colab. Runbook: `docs/track-b/README.md`, section 8; designs `track-b-tsearch.yaml` (`track-b-ts-*`) and `track-b-llama.yaml` (`track-b-ll-*`). Where this section still says "the local host" or "laptop" for those rows, read "the Colab VM".

**Questions.** Every arm uses the same base model, reward, data, caps and evaluation, and trained arms are compared at matched GPU hours:
- **Messaging:** does a swarm trained with messaging beat one trained without it? R2a vs R2b.
- **Decentralisation:** does decentralised spawning with messaging beat a trained central coordinator? R2a vs R2c.
- **Coordination vs width:** does the swarm beat the same number of independent agents? R2a vs the width control.
- **RL gain:** does RL add over the starting points? R2a vs its warm start and the untrained swarm; R2c vs the untrained all-4B D2-deep.
- **Reference:** how close does the trained 4B swarm get to Qwen + T-Search, whose searchers are a 35B search-trained model?
- **Not isolated:** trained spawning against a trained arm that doesn't spawn. s3's main control, a solo agent trained with the same budget and run as best-of-N, was offered and not added.

**Terms:**
- **Team reward** (the same thing as "collective reward"): every agent in an episode gets the same reward, the quality of the team's fused result. All arms use it.
- **LoRA:** the base weights stay frozen. Beside each attention and MLP weight matrix W, LoRA adds two thin matrices A and B of rank r, so the layer computes `W·x + B·A·x`; only A and B train.
  - For Qwen3-4B that is about 65M parameters at r=32 and 130M at r=64, about 1.6–3% of the model. After training, B·A can be merged into W.
  - RL (GRPO) updates the LoRA, so a LoRA-trained arm is still fully RL-trained. LoRA is not the same as fine-tuning without RL.
  - Full fine-tuning would need about 56–64 GB for weights, gradients and Adam states, which doesn't fit an A100-40GB next to vLLM. This applies to every arm equally.
- **Warm start:** a LoRA fine-tune (supervised, no RL) so that RL starts from a model that already uses its protocol.
  - Untrained Qwen3-4B can call `fork` but doesn't choose to unless forced or prompted, so GRPO would see no reward difference between forking and not forking.
  - There are two warm starts. R2a's, shared with R2b, is trained on the best forced-fork swarm episodes. R2c gets its own, trained on the best untrained all-4B D2-deep episodes (decided Mon 23 Nov), so that it starts on par with R2a.
- **Width:** the number of agents working on one query in parallel. In Track A, width alone gave most of the gain over one agent: D2-deep beat B by +0.126 and +0.152, while coordination added only 0.02–0.05. Every swarm claim therefore needs a same-width control.
- **Open dev questions:** a fixed set of 500 questions held out from the dev splits of HotpotQA, MuSiQue and 2WikiMultiHopQA, each with its gold passages. They are searched over the same 2018 Wikipedia corpus as training. "Open" means public and licensed for training, unlike BCP, which is evaluation-only. They are used only for evaluation: no RL or fine-tuning ever sees them.

**Model:**
- **Base:** Qwen3-4B-Instruct-2507 (also Track A's coordinator), bf16 LoRA r=32–64, non-thinking mode. Fallback: Qwen3-1.7B (used by s3).
- **Non-thinking matters for ART:** ART notes that Qwen 3 chat templates drop earlier turns' thinking tokens, which complicates multi-turn training. Instruct-2507 emits no thinking tokens.
- **Dropped (Mon 23 Nov):** WideSeek-R1-4B, both as a comparison row and as a backup initialisation, because it is a different model with its own training.
- **MATPO:** the published model is 14B, too big for 40 GB; used as a method reference only.
- **GPU memory:** the vLLM rollout server (about 18 GB with KV) and the trainer (15–20 GB) share the GPU.

**The three trained arms** (all start from Qwen3-4B-Instruct-2507 and train on the same data and reward):
- **R2a, decentralised swarm with messaging (the proposed architecture):**
  - The query goes to one root agent. Any agent can fork teammates, giving each a name and a task. A forked agent starts from a copy of the forker's conversation plus its task. The cap is 4 agents including the root.
  - Tools, matching the existing [configs/agents/qwen4b-generic.yaml](configs/agents/qwen4b-generic.yaml): `search`, `read`, `fork`, `message`, `wait`, `list_agents`, `report_helpful_ids`.
  - Agents don't report to their parent. Each one ends with `report_helpful_ids`, and the harness fuses every non-empty report with RRF (k=60, top 10).
  - Starts from R2a's warm start.
- **R2b, decentralised swarm without messaging:**
  - R2a with `message` and `wait` removed and the messaging text taken out of the prompt. `fork` stays, so information passes only at fork time, when the child inherits the parent's conversation.
  - Same warm-start checkpoint as R2a (forked in ART), same RL and same caps. This mirrors s3's no-communication control, which started from the same fine-tuned team policy.
  - Known confound: the shared warm-start data contains messages. A cleaner but costlier version would warm-start R2b on fork-only episodes.
- **R2c, trained central coordinator:**
  - The D2-deep design with every role played by Qwen3-4B: the coordinator plans up to 3 foci with one searcher each, reads the evidence, and may launch 1 follow-up searcher (3+1).
  - Searchers don't message each other. Their results go back to the coordinator, which decides on the follow-up. The final ranking is the harness RRF over all searchers' rankings, as in Track A's D2-deep; the coordinator doesn't merge.
  - One LoRA plays both roles, chosen by prompt, and every call in an episode gets the same team reward.
  - Has its own warm start, about 3–6 GPU hours.
  - Deep reading is lighter during training: for example 3 documents × 2k tokens instead of 5 × 16k, with a 12k coordinator context. R0 builds a rollout wrapper around the D-pipeline that records exact tokens for both roles.
  - Role-confusion risk: fixed "stem" and "fork" role harnesses can cause models to confuse roles. Log invalid tool calls per role.

**Fusion:** `fusion: all` (RRF over every non-empty report) for every multi-agent row: R2a, R2b, R2c, the width control and the 4 independent T-Search agents. `fusion: root` (the root's ranking is final) exists only for Track A's tree variants `F-tree`, `F-ss-tree` and `F-ws-tree`. Checked in [orchestrator/src/sid_orchestrator/variants.py](orchestrator/src/sid_orchestrator/variants.py) and [configs/variants.yaml](configs/variants.yaml).

**Agent counts:** 4 search agents is the cap everywhere, not a fixed count.
- **Fixed at 4:** the width control and the 4 independent T-Search agents.
- **R2a and R2b:** 1–4 including the root; the swarm chooses how many to fork.
- **R2c and the coordinator rows:** up to 3+1 searchers plus the coordinator, which doesn't search. Its tokens are logged as extra compute.
- **Single-agent rows:** 1. **BM25:** none.
- **Reporting:** mean agents and tokens per query for every row. Equal-agent comparisons are derived like Track A's C-matched: keep the first k of the width control's 4 agents, where k is R2a's agent count on that query. That needs no extra runs.

**Fairness:**
- same base model;
- same reward, data, caps and evaluation;
- matched GPU hours, with steps reported alongside;
- a warm start for every trained arm;
- the same cap of 4 searchers.

The coordinator is extra compute on R2c's side, so a swarm win over R2c is conservative.

**Caps (all trained arms):**
- 4 turns per agent, 8k context per searcher, 512 tokens per turn.
- **Relaxed deadline:** an agent at its cap gets one forced "report now" turn, and documents it already saved still count. Not finishing isn't penalised.
- **R0 check:** if more than 30% of baseline agents hit the turn cap, raise the cap to 6 turns with 12k context. Spare GPU time goes to more training steps, not longer episodes.
- The existing `qwen4b-generic` profile uses 20 turns, 16k context and 2,048 tokens per turn, so training needs its own profile with these caps.

**Reward:**
- **Single stage, quality only:** fused team Recall@10 against gold supporting passages, with nDCG@10 logged.
- **No token or time cost:** the hard caps bound runaway behaviour.
- **Malformed output:** a small penalty for malformed tool calls or output is the only other term.
- **Advantage (GRPO):** each question gets a group of 4 team attempts. Each attempt's advantage is applied equally to all its agents. The loss is averaged per team, then across teams.

**Exploration and evaluation temperature:**
- **Training:** temperature 1.0 throughout. If entropy drops, turn up an ADAPO-style entropy knob (e.g., target entropy of 0.5).
- **Messaging collapse (R2a):** as randomness drops, agents can stop messaging, and the team degenerates into independent agents fused by RRF. Forks and messages per episode are logged at every step.
- **Evaluation:** choose the temperature on the open dev set (sweep 0.3, 0.7 and 1.0; likely 0.6–0.7) and average 2–3 samples per query. Confirm that forks and messages persist at that temperature.

**Framework: OpenPipe ART** (checked against the ART docs on Mon 23 Nov):
- **Backend:** ART's `LocalBackend` runs the training script, vLLM and the trainer on one machine, so the training script, search-svc and the gateway all run on the GPU box. The gateway's `base_url` points at ART's vLLM. ART's other backend, `ServerlessBackend`, trains on W&B-managed GPUs and is not used.
  - With one GPU, ART pauses inference while it trains (shared mode), so a step's rollouts and its training alternate.
  - The gateway sends `tool_choice: auto`, so vLLM needs `enable_auto_tool_choice` and the `hermes` tool-call parser, set through ART's engine arguments. R0 checks this.
- **One ART `Trajectory` per team episode:**
  - the root's conversation is the main history, and each forked agent's conversation is an `additional_histories` entry;
  - the trajectory's reward is the team reward;
  - ART tokenises each history separately and spreads the trajectory's training weight across them, so each team counts once, as in s3 and peer-forking swarm RL;
  - a `TrajectoryGroup` holds the 4 team attempts at one question (GRPO).
- **What trains:** only each agent's own sampled tokens. Received messages, tool results and notifications stay in context but out of the loss.
- **Warm start:** `art.utils.sft.train_sft_from_file` on a JSONL of chat episodes with tools. RL then continues on the same LoRA.
- **R2b's start:** R2a's warm-start checkpoint, via `backend._experimental_fork_checkpoint(model, from_model=..., not_after_step=...)`. ART marks this API experimental.
- **Checkpoints:**
  - ART saves each step's LoRA adapter to the GPU machine's disk under `.art/`, not to GPU memory. ART puts a LoRA checkpoint at about 80–150 MB.
  - The 4B base weights do stay in GPU memory for the whole run; RL needs them there.
  - `model.delete_checkpoints()` keeps only the best and the latest checkpoint. Never call it on the warm-start models, and only call it after the controller host holds a verified copy.
- **Fallback:** TRL GRPOTrainer with a custom rollout function. TRL assumes one conversation per prompt, whereas a team episode is several agents exchanging messages.
- **Required either way:**
  - exact tokens and log-probabilities from vLLM;
  - fresh document IDs per episode;
  - received messages and context masked out of the loss.

**Machines** (decided Mon 23 Nov):

```mermaid
flowchart LR
  air["SSH controller host: controller and checkpoint store"] -->|"ssh: push code, start, stop"| gpuBox
  gpuBox -->|"rsync pull: checkpoints, steps and evals logs"| air
  subgraph gpuBox [GPU box: rented A100-40GB, Linux]
    train["sid-train with ART: vLLM and trainer"]
    gw["gateway"]
    ss["search-svc with wiki18"]
    train --> gw --> ss
  end
  macPro["The local host, local development host: all implementation, data prep, Colab controller"] -.->|"one-time folder transfer"| air
  air -.->|"manual copy: final adapters, Track B results"| macPro
  macPro -->|"colab ssh: push, start, pull results"| colab["Colab VM, A100 80 GB: T-Search rows 11-14, llama.cpp scores"]
```

The local host never connects to the GPU box. Dotted lines are manual copies (archive transfer), not live links. The Colab VM is reached through Google's Colab CLI (ssh over its WebSocket) and never talks to the GPU box or the controller host (added Tue 24 Nov).

- **GPU box (rented A100-40GB, Linux):** everything that runs the 4B model. That means ART (vLLM plus the trainer), search-svc with the 2018 Wikipedia index, the gateway, warm starts, RL, checkpoint evaluations, the 4B reference rows and R3. Runs continue in `tmux` whether or not the controller host is connected.
- **SSH controller host:** the controller only, and it runs no model.
  - It pushes code to the GPU box, starts and stops runs over SSH, pulls checkpoints and logs, stores the checkpoints, and builds the research records.
  - Its 16 GB doesn't matter, because the compute is on the GPU. It couldn't hold T-Search (24 GB), and it would take about 3–6 h to score one checkpoint with the 4B model.
  - A coding agent operates it (any agent, not only Cursor), using `AGENTS.md` and `docs/track-b/README.md`.
- **The local host (local development host):**
  - all implementation and testing;
  - dataset preparation before the GPU is rented, which saves rental hours;
  - ~~the T-Search rows~~ and ~~local GGUF scores~~: since Tue 24 Nov these run on the Colab VM, which the local host controls (`ops/colab/colab.sh`); the Colab VM downloads its own models and Wikipedia index and checks the index fingerprint against the one recorded here.

  It needs the Wikipedia index too (for data prep), and it never connects to the GPU box.
- **Colab VM (Google AI Ultra, A100 80 GB, Linux; added Tue 24 Nov):** the T-Search rows 11–14 and the llama.cpp scores of the 4B rows, with llama.cpp built for CUDA at the same tag as the local host's. Kept alive by a keep-alive cell (Ultra's background execution); its disk is lost when Colab reclaims it, so results are pulled to the local host every 15 minutes and pushed back after a reclaim, and finished queries are skipped.
- **How code reaches the controller host** (decided Mon 23 Nov): all implementation and preparation happen on the local host, inside the AgenticSearch folder. The folder is then copied to the controller host once. See "Controller bundle workflow" below.

**Controller bundle workflow (the local host never talks to the GPU).** The plan works with this setup once the changes in this section are made; checked Mon 23 Nov.
1. **On the local host, before the transfer:**
   - implement everything, with `make test` green;
   - download the Wikipedia index and prepare `opendev`, `opentrain` and the slices; the dataset manifest records the index fingerprint;
   - write the design files.

   The Qwen + T-Search reference row (row 12, 100 questions) can start on Colab as soon as the data is ready, independently of the GPU.
2. **Pack:** `ops/trackb/pack_bundle.sh` builds a tarball, roughly 50–100 MB, of everything the controller host and the GPU box need.
   - **Included:** code, configs, `research/`, `docs/`, `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/`, the open dataset files, the slices, and `models/tsearch-tokenizer.json`, which search-svc needs to start.
   - **Excluded:**
     - the GGUF models (52 GB) and `models/hf`;
     - `tools/` (macOS llama.cpp and JDK, 1.3 GB);
     - all BrowseComp-Plus data (`data/bcp`, `data/eval/bcp`);
     - the Wikipedia index;
     - `runs/`, `logs/`, every `.venv` and `__pycache__`.
   - Copying the whole folder also works. The push to the GPU box applies the same exclusions either way, so BCP data and models never reach the rented machine.
3. **On the controller host:**
   - Install uv, and Homebrew `rsync`, because macOS ships `openrsync`; the scripts also work with `openrsync` using basic flags.
   - Unpack the folder and run `uv sync --project evaluation`, which is only needed for the research records.
   - Fill in `ops/trackb/host/remote.env` and rent the GPU.
   - Run `trackb.sh push`, then `bootstrap`, then `smoke`, then R0, R1 and R2a.
4. **Bootstrap checks on the GPU box:**
   - **Index:** it downloads the same prebuilt Wikipedia index from the internet. The download is about 10–20 GB, so the controller host doesn't upload it. Bootstrap refuses to continue if the index fingerprint differs from the one recorded on the local host, because the gold passage ids would not match.
   - **Harness:** the gateway's pinned `t-search-harness` is a public GitHub repo, and it resolved without credentials (checked Mon 23 Nov).
5. **GPU smoke test first:** ART, vLLM and CUDA can't run on the local host, so the GPU code is tested here only against fakes.
   - `sid-train smoke` (2 questions, 1 step, 1 checkpoint evaluation) is the first real run. The controller host's agent fixes anything it finds there.
   - All ART calls sit in one module (`sid_train/art_api.py`), so a version mismatch is fixed in one place.
   - `training/uv.lock` is built here. `bootstrap` re-locks on the box if the Linux-only ART/vLLM dependencies fail to resolve.
6. **After the transfer:**
   - **Which copy is authoritative:** the controller host's copy for training code and Track B results; the local host's copy for the T-Search rows.
   - **Optional:** an initial local git commit before packing, with your OK, so code changes made on the controller host can be diffed and brought back as a patch.
7. **Bringing results back** (manual copies):
   - The controller host's `ops/trackb/host/export_results.sh` bundles three things, and the local host's `ops/trackb/import_results.sh` unpacks them:
     - `research/experiments/track-b-*` and `research/records/track-b-*`;
     - `steps.jsonl` and `evals.jsonl`;
     - the final adapters, needed for row 11 and the local host scores.
   - The local host's T-Search reference record goes to the controller host the same way (one small file), or you compare the numbers yourself.
8. **Research files merge without clashes:**
   - Experiment ids differ per machine: `track-b-r0`, `track-b-r2a`, `track-b-r2b`, `track-b-r2c` and `track-b-r3` on the controller host; `track-b-ts-*` (rows 11–14) and `track-b-ll-*` (llama.cpp scores of the 4B rows) on the local host, pulled from Colab.
   - `research/ledger.jsonl` merges by appending, and `index.md` is rebuilt with `sid-eval research index`.
9. **The controller host's agent won't have this chat,** so `docs/track-b/README.md` and `research/experiment_plan.md` must hold every decision. Both are inside the folder.

**Checkpoint evaluation** (on the GPU box, inside the training loop; decided Mon 23 Nov):
- every 20 steps, about every 3.7 h at 11 minutes per step;
- scores the current adapter on the 100 fixed `ckpt100` dev questions, 1 sample, at the evaluation temperature, and never trains on them;
- about 6–12 minutes of GPU time each, so about 1–2 GPU hours over 200 steps;
- it uses the same backend as the 4B reference rows and R3, so the stop decision compares like with like;
- results go to `runs/track-b/<arm>/evals.jsonl`, with qids and numbers only;
- optionally 200–300 questions, which cuts the noise to about ±0.03 at about 2–3× the time.

**Checkpoint storage (Air):**
- **Pulling checkpoints:** the rented GPU's disk is temporary, so the controller host holds the lasting copy.
  - The controller host pulls each new checkpoint over SSH with `rsync` into `runs/track-b/checkpoints/<arm>/<step>/`, which is git-ignored like the rest of `runs/`. The controller host starts the connection, because a client host usually can't accept incoming connections.
  - **Kept on the controller host:**
    - both warm starts;
    - every 20-step checkpoint;
    - each arm's final checkpoint;
    - the warm-start data manifests;
    - `steps.jsonl` and `evals.jsonl`.

    That is about 4–5 GB in total.
  - **Freeing the GPU disk:** each copy gets a sha256 manifest. The controller host writes back a list of the copies it has verified, and the GPU box deletes only checkpoints on that list, keeping the latest few. Warm starts are never deleted.

**Local GGUF scoring on the local host** (final checkpoints and row 11 only):
- **Converting:** each adapter becomes a small GGUF through llama.cpp's `convert_lora_to_gguf.py`. The bundled `tools/llama.cpp` has binaries only, so the script comes from the llama.cpp source at the same build tag.
- **Serving:** one f16 base GGUF of Qwen3-4B-Instruct-2507 plus `--lora <adapter>.gguf`, so no 8 GB merged model is built per checkpoint.
  - The bundled llama-server supports `--lora`, `--lora-scaled`, and `--lora-init-without-apply` with `POST /lora-adapters` to switch adapters without a restart (checked with `--help`).
  - Use the f16 base rather than Track A's Q8_0, so local GGUF scores match the trained weights more closely. Exception (Tue 24 Nov): row 11's coordinator puts R2c's LoRA on Track A's Q8_0 at temperature 0 and seed 0, so it differs from row 12 only in the LoRA.
- **Mixed-role rows:** row 11 (R2c's coordinator with T-Search) runs its two roles on separate servers. On the GPU, row 8 (base coordinator with R2c-LoRA searchers) uses one vLLM serving the base model and the adapter under different names.

**Data (open only; BCP is not used in Track B):**
- **Train:** HotpotQA, MuSiQue and 2WikiMultiHopQA train splits over 2018 Wikipedia passages with BM25 (pyserini prebuilt index). Gold means the passages from the supporting-fact titles; R0 checks how many questions have gold passages in the index.
- **Pool:** about 5k questions, weighted toward MuSiQue 3–4 hop. Keep those with 10–90% base team success, leaving about 1.5–2k.
- **Saturation risk:** HotpotQA is largely saturated for multi-agent retrieval, yielding small marginal nDCG gains over a single agent. The MuSiQue weighting matters, and dev results are reported per dataset.
- **Warm starts:**
  - R2a's: 500 questions × 4 episodes with a forced or prompted fork; keep the best 300–600 episodes.
  - R2c's: the same recipe on untrained all-4B D2-deep episodes.
- **RL steps:** about 11 minutes per step, an estimate that R0 measures. Each step is 8 questions × 4 team attempts.
  - R2a's 37–40 h is about 190–215 steps, because checkpoint evaluations take about 1–2 h of it. That is about 1,500–1,700 training questions, roughly one pass over the filtered pool.
  - That is about 6,400–7,000 team episodes and up to about 26,000–28,000 agent trajectories.
- **Held out:** the 500 open dev questions; the 100-question checkpoint subset is drawn from them. There is no BCP transfer check (decided Mon 23 Nov).
- **Optional:** ASearcher synthetic questions (answers only).

**Order and budget (R2a first):**
- **Before renting:** dataset preparation on the local host (0 GPU h).
- **First 50 h:**
  - R0 on the GPU, 4–7 h: bring-up, throughput and cap checks, and the 4B reference rows;
  - R1, R2a's warm start, 3–6 h;
  - R2a RL, about 37 h, including its checkpoint evaluations.
- **R2a keeps training while it improves;** you add the hours. GPU hours are recorded at each checkpoint.
- **Stop R2a when** the slope over the last 3–4 checkpoints is under about 0.005 Recall@10 per 20 steps, or a log fit predicts under 0.01 gain over the next 40 steps.
  - Judge on dev scores, not training reward.
  - One checkpoint on 100 questions carries about ±0.05 noise, so never judge on a single delta.
- **Stop or adjust if** Recall@10 rises while forks and messages fall toward zero: the swarm is collapsing into independent agents fused by RRF.
- **"Decent" is judged at runtime** against reference rows measured before RL, on the same questions and backend. Each runtime decision and its reason go into the design file when it is made.
- **Then, with added hours:** R2c's warm start (3–6 h), then R2b RL and R2c RL. Their order is decided after R2a.
- **Matched hours:** each comparison uses R2a's checkpoint at the same GPU hours as the R2b or R2c run it is compared with. How many hours R2b and R2c get is decided once R2a's curve is known; by default, as many as R2a's chosen checkpoint.
- **R3, final evaluation on the GPU,** after the last arm: the ten 4B rows on 500 questions take about 7–13 h with 3 samples each, or 5–9 h with 2. The earlier 3–4 h figure was optimistic; see the next section. If Track B stops after R2a, R3 still needs its hours, fewer with fewer rows.
- **Rough total if R2b and R2c each match R2a's 37 h:** 4–7 + 3–6 + 37 + 3–6 + 37 + 37 + 5–13 ≈ 126–143 GPU hours, about $126–285 at $1.00–1.99/h.

**Where each run goes and how long it takes** (estimates for prioritising; R0 measures real throughput).

Assumptions:
- On the GPU box, 100 questions use 1 sample each and 500 questions use 3 samples each.
- On the local host, every row uses 1 sample.
- The GPU figures assume vLLM on an A100 with about 32–64 episodes in parallel.
- The T-Search figures run from Track A's BrowseComp-Plus speed (the upper end) down to 2–4× faster on open dev (the lower end).
- The controller host runs no compute in any phase.

*Setup and training (GPU, independent of the dev question count):*
- **Dataset and index preparation:** the local host, about 2–4 h, 0 GPU h. The GPU box downloads the index again during R0.
- **Pack and transfer to the controller host:** minutes, for a tarball of roughly 50–100 MB.
- **Push, bootstrap and smoke test:** GPU, part of R0's 4–7 h. Bootstrap's index download is about 10–20 GB, made from the GPU box itself.
- **R0:** GPU, 4–7 h. It covers installs, the index download, throughput, the cap check, the vLLM tool-call check, and the 4B reference rows on 100 questions.
- **R1, R2a's warm start:** GPU, 3–6 h. Sampling 2,000 episodes takes about 1 h; fine-tuning 1–2 h; checks the rest.
- **R2a RL:** GPU, about 37 h in its first block: about 190–200 steps, including about 10 checkpoint evaluations at 6–12 minutes each. Every further step adds about 11 minutes.
- **R2c's warm start:** GPU, 3–6 h.
- **R2b RL:** GPU, matched to the hours of R2a's chosen checkpoint (37 h by default).
- **R2c RL:** GPU, matched in the same way. It gets fewer steps per hour, because each episode adds coordinator calls and deep reading.

*Evaluation rows, 100 questions / 500 questions:*
- **GPU, swarm-type 4B rows** (1 R2a, 2 R2b, 4 R2a's warm start, 6 untrained swarm, 9 width control): 0.1–0.2 h / 0.5–1 h each.
- **GPU, single 4B agent** (row 10): under 0.1 h / 0.2–0.4 h.
- **GPU, coordinator 4B rows** (3 R2c, 5 R2c's warm start, 7 untrained all-4B D2-deep, 8 base coordinator with R2c searchers): 0.2–0.3 h / 1–2 h each.
- **GPU, R3 total for rows 1–10:** about 1.5–2.5 h / 7–13 h.
- **The local host, row 11** (R2c's coordinator with T-Search): 9–35 h / 44–175 h.
- **The local host, row 12** (base coordinator with T-Search, D2-deep): 9–35 h / 44–175 h. At 100 questions it is also R0's T-Search reference line, so it runs once.
- **The local host, row 13** (4 T-Search agents, C4): 8–31 h / 39–155 h.
- **The local host, row 14** (single T-Search agent, B): 2–7 h / 9–35 h.
- **The local host, rows 11–14 together:** 27–108 h / 135–540 h.
- **The local host, local GGUF scores of the final R2a, R2b and R2c** (needed only for comparisons with rows 11–14): R2a and R2b take 1–1.5 h / 5–8 h each, and R2c takes 1.5–2.5 h / 7–12 h. Together: 3.5–5.5 h / 17–28 h.
- **BM25** (row 15): minutes, on any machine with the index.

*What this means for priority:*
- **The GPU is the critical path:** data preparation, then R0, R1 and R2a.
  - With checkpoint evaluations on the GPU, the local host is free during R2a, so the T-Search rows run there in parallel at no GPU cost.
  - Order on the local host during R2a's 50 h: row 12 at 100 questions first (9–35 h), because "decent" is judged against it; then row 14 (2–7 h); then row 13 (8–31 h). Row 11 waits for R2c.
- **The T-Search rows at 500 questions** (135–540 h) don't fit alongside R2a; that is the open decision below.
- **The controller host needs to be online only** to start runs and pull checkpoints. The GPU box keeps every checkpoint until the controller host has verified its copy.

**Reference rows measured before RL** (on the 100 checkpoint questions):
- **On the GPU in R0** (vLLM, the same backend as the checkpoint evaluations), about 0.5–1 GPU h for all four:
  - the untrained prompted swarm;
  - the untrained all-4B D2-deep;
  - a single base 4B agent;
  - the width control.
- **On the local host:** Qwen + T-Search D2-deep, row 12.
  - It takes about 35 h at Track A's BrowseComp-Plus speed (7.0 h per 20 queries), and probably 9–18 h on the easier open-dev questions.
  - Start it as soon as the data is ready, so it is done before R2a's first checkpoints.
  - Its scores come from llama.cpp, so comparing it with GPU checkpoint scores mixes backends. It is a reference line, and the final T-Search comparisons use local GGUF scores on both sides.

Track A has none of these numbers: its agents were T-Search, its queries were BrowseComp-Plus, and Qwen3-4B ran the peer protocol only in smoke runs, where it never spawned on its own.

**Behaviour logged during RL** (free, because it comes from the rollouts):
- forks and messages per episode;
- the share of final documents that arrived through a message;
- relevant documents found only through a message;
- entropy and cap hits;
- invalid tool calls per role (R2c);
- GPU hours per step.

**Messaging switched off at inference:** dropped as a reported row (Mon 23 Nov), because R2a vs R2b measures messaging.
- It shows dependence, not benefit, and can overstate messaging, because the trained model behaves unusually without it.
- It stays only as an optional diagnostic on 2–3 checkpoints, run on the GPU box (about 0.1–0.2 h each), if a collapse is suspected.

**Evaluation rows** (500 open dev questions unless noted; no BCP):
- **Trained arms (GPU):**
  1. R2a: decentralised swarm with messaging.
  2. R2b: decentralised swarm without messaging.
  3. R2c: trained central coordinator, 3+1 searchers, all 4B.
- **Inference-only 4B rows (no training):**
  4. R2a's warm start. The weights are stored; it is evaluated when you prioritise it.
  5. R2c's warm start, stored the same way.
  6. Untrained Qwen swarm, prompted: decentralised with messaging, base model.
  7. Base Qwen coordinator + base Qwen searchers: the untrained all-4B D2-deep, R2c's starting point.
  8. Base Qwen coordinator + Qwen searchers with R2c's LoRA, applied on searcher calls only.
  9. Width control: 4 independent base Qwen agents on the raw question, no forking or messaging, fused with RRF, plus the derived equal-agent version.
  10. Single base Qwen agent.
- **T-Search rows (Colab VM since Tue 24 Nov; question count open, see below):**
  11. R2c's coordinator (LoRA on Track A's Q8_0, temperature 0) + T-Search searchers. Inference only; the coordinator, trained with 4B searchers, moves to stronger ones it never trained with.
  12. Track A's Qwen coordinator (Q8_0, temperature 0) + T-Search searchers (D2-deep): the T-Search reference line.
  13. 4 independent T-Search agents fused with RRF (C4).
  14. Single T-Search agent (B).
- **Baseline:**
  15. BM25 one-shot (A). There is no vector search in the stack.
- **Dropped (Mon 23 Nov):**
  - WideSeek-R1-4B, a different model;
  - R2a with messaging off, now an optional diagnostic only;
  - the BCP rows and the BCP transfer check;
  - a trained solo agent run as best-of-N;
  - an RL-trained coordinator with T-Search searchers during training, because T-Search rollouts plus the trainer exceed 40 GB.
- **Backends:**
  - Comparisons among 4B rows use R3's GPU (vLLM) scores. The stop decision compares GPU checkpoint evaluations with the GPU reference rows.
  - Comparisons with T-Search rows use llama.cpp scores for both sides, on the same questions. So the final checkpoints of R2a, R2b and R2c are also scored on llama.cpp (Colab since Tue 24 Nov).

**Open decision: question count for the T-Search rows (11–14), kept open on Mon 23 Nov.** Decided the same day: they run on the local host, so the rented 80 GB GPU option is dropped; only the count is open. Superseded Tue 24 Nov: they run on a Colab A100 80 GB (Google AI Ultra) with llama.cpp, which should be faster than the local host (row 12's first batch measures it) and costs compute units instead of local runtime days; the count is still open.
- **Corrected estimate:** an earlier "10–25 h per row at 500 questions" was wrong; 10–25 h was the figure for 50–100 questions.
  - At Track A's BrowseComp-Plus speed (per 20 queries: 7.0 h for D2-deep 4+1 including its D1 wave, 6.2 h for C4, 1–1.5 h for B), the four rows at 500 questions take about 540 local wall-clock hours, about 22 days.
  - If open-dev questions run 2–4× faster, that is about 135–270 h, 6–11 days. R0 measures the real speed.
- **Options:**
  - 100 questions first (about 27–108 h for all four rows), then 500 only for rows within about 0.05 Recall@10 of R2a;
  - 100 questions only, with about ±0.045 noise against the 4B rows on the same 100;
  - all 500 on the local host: 6–22 days. Checkpoint evaluations moved to the GPU, so these rows no longer compete with them;
  - ~~all 500 on a rented 80 GB GPU with vLLM~~ (dropped Mon 23 Nov: the T-Search rows stay on the local host).
- **Memory on the local host:** T-Search (24 GB) plus the f16 4B base with an adapter (about 8 GB), the KV caches and search-svc fit in 64 GB. R0 checks this with the Wikipedia index loaded.
- **Memory on the Colab A100 80 GB:** T-Search (24 GB) with 3 x 65,536 context plus the Q8_0 coordinator fit; the 4B rows (f16 base, 16 slots, plus a coordinator) run after T-Search is stopped.

**What each comparison shows:**
- R2a vs R2b: the value of trained messaging.
- R2a vs R2c: decentralised spawning with messaging vs a trained central coordinator.
- R2a vs the width control and its equal-agent version: coordination vs width.
- R2a vs rows 4 and 6: what RL added for the swarm. R2c vs row 7: what RL added for the coordinator.
- Row 8 vs row 7, and row 11 vs row 12: whether R2c's gain sits in its coordinator or its searchers.
- R2a vs row 12: the stretch claim against Qwen + T-Search.

**Hypotheses:** H5 is R2a vs R2c. Track B also tests H3 (R2a vs R2b) and H1 (R2a vs the width control). `research/hypotheses.yaml` gets these tests when Track B is approved.

**Claims, strongest first:**
1. The swarm beats Qwen + T-Search D2-deep on the same dev questions (a stretch).
2. **The fair claims:** at matched hours, the swarm beats R2c (decentralisation) and R2b (messaging), and it beats the width control (coordination, not width).
3. **Weak:** the swarm beats only the untrained baselines. That shows RL helps, not that decentralising or messaging helps.

**Directional signal (500 dev questions; paired standard error about 0.01).** These thresholds are proposals; they get fixed in the design file before R2a starts.
- R2a beats R2c, R2b and the width control, each by at least 0.03 Recall@10 with a confidence interval excluding zero (nDCG@10 alongside). If R2a is behind, the gap must shrink across checkpoints.
- The R2a–R2c and R2a–R2b gaps are larger at the last matched checkpoint than at the midpoint.
- Forks and messages stay non-zero at the evaluation temperature.
- A single checkpoint on 100 questions carries about ±0.05 noise, so judge trends over at least 3 checkpoints.
- **Caveat:** one model size and one seed per arm can support "decentralised beats centralised, with the gap widening during training", but can't prove the result holds at larger scale.

**Extension (beyond R2a, R2b and R2c at matched hours):**
- a second seed for every arm;
- then the larger-model options below.
- **Realistic expectation:** beating a 35B search-trained model is a stretch. The likelier "it works" result is that the swarm beats the trained central coordinator and its no-messaging twin, and closes part of the gap to T-Search.

**Implementation for all runs combined** (approved Mon 23 Nov; checked against the code that day). About 35 new files and 20 edited ones, all inside the AgenticSearch folder, so the folder can be transferred as is. All of it is built and tested on the local host. Every new behaviour sits behind a default that is off, so Track A's variants run unchanged.

*Already exists, reused as is:*
- **Generic team loop** for Qwen3-4B, with fork, message, wait, list, report, caps, a report-only last turn and recovery.
- **Fresh document ids:** six-digit ids seeded by each team's `request_id`.
- **Per-agent traces** (`runs/gateway/traces/...json.gz`) with full message lists and per-call raw output.
- **Trajectory export** (`sid-eval export-trajectories`), with team Recall@10 and nDCG@10, the per-agent prompt-prefix check, and the BrowseComp-Plus refusal for training.
- **D-pipeline:** planner, RRF (`fusion.rrf`), deep reading and follow-up.
- **`TeamSettings`** with `start`, `n_agents` and `fusion`.
- **The `research.py` record pipeline.**

*A. Data and corpus.* Preparation runs on the local host; the GPU box downloads the index.
- [services/search/src/sid_search/cli.py](services/search/src/sid_search/cli.py) gets `prepare-wiki18`. It fetches Pyserini's prebuilt BM25 index of 2018 Wikipedia (`wikipedia-dpr-100w`, 21M passages of 100 words) and writes the registry by streaming, because the existing per-document Python path is too slow at 21M.
- [configs/corpora.yaml](configs/corpora.yaml): a `wiki18-v1` entry, allowed for training.
- `services/gateway/.../team/docview.py`: `parse_doc` reads the DPR `"Title"` plus text layout, so agents see passage titles. Multi-hop questions turn on titles.
- `services/search/.../backend.py`: only if R0 shows the single lock per corpus limiting rollouts, a small pool of searchers per corpus.
- [evaluation/src/sid_eval/datasets.py](evaluation/src/sid_eval/datasets.py): `prepare_hotpotqa`, `prepare_musique` and `prepare_2wiki`.
  - They write queries and gold-passage qrels: supporting-fact titles mapped to `wiki18-v1` passage ids.
  - Questions without a gold passage in the index are dropped, because `recall_at` raises on them.
  - They feed two datasets, `opendev` (dev splits) and `opentrain` (train splits), with `CORPUS_OF` entries. No answers are stored, because the reward is retrieval only.
- [evaluation/src/sid_eval/slices.py](evaluation/src/sid_eval/slices.py): `opendev` gets `dev500` and `ckpt100` (the first 100 of `dev500`); `opentrain` gets the training pool. They are frozen like the existing slices.
- `sid-eval` `choices` lists, `astra.CORPUS_OF_DATASET`, and the Makefile `data` target.

*B. Gateway.* It runs on the GPU box for training and GPU evaluation, and on the local host for the T-Search rows.
- `settings.py`, `app.py`, `instrumentation.py`: a new setting, `SID_GATEWAY_LLM_BACKEND=llamacpp|openai`.
  - `openai` skips the `/props` slot check, doesn't add `id_slot` or `cache_prompt`, and doesn't poll `/slots`.
  - The default stays `llamacpp`.
- `team/loops/generic.py` (`OpenAIChat`): when a profile sets `sampling.record_logprobs`, the gateway requests log-probabilities and keeps the raw choice, with token ids and log-probabilities, in the trace's `calls[].raw`. ART turns these into trainable `Choice` objects.
- `team/profiles.py`: `${VAR}` expansion in `endpoint.base_url` and `endpoint.model`. The training script uses it to inject ART's vLLM address and served adapter name, since profiles load once at gateway start.
- **New profiles** in [configs/agents/](configs/agents/) and prompts in `configs/prompts/team/`. Gateway tests load every profile, so each must validate.
  - `qwen4b-tb.yaml` (R2a): 7 tools, 4 turns, 8k context, 512 tokens per turn, temperature from the run.
  - `qwen4b-tb-nomsg.yaml` (R2b): no `message` or `wait`, and no messaging text in the prompt.
  - `qwen4b-tb-searcher.yaml`: `search`, `read` and `report_helpful_ids`, for R2c's searchers and the width and single-agent rows.
- **On the GPU box:** `SID_GATEWAY_SLOTS` and `SID_GATEWAY_MAX_TEAMS` at 64 or more, and `SID_GATEWAY_VERIFY_SLOTS=false`.

*C. Orchestrator.*
- **New variants** in [configs/variants.yaml](configs/variants.yaml):
  - `TB-swarm`: root start, peer fork with forked context, cap 4, model-written messages, `fusion: all`. It serves R2a, the untrained swarm and R2a's warm start; only the served model changes.
  - `TB-nomsg`: R2b.
  - `TB-width`: replicate 4 agents, no spawning, no messaging, `fusion: all`.
  - `TB-single`: one agent.
  - `TB-coord`: R2c and its baselines. It is D2-deep with Qwen searchers, deep reading of 3 documents × 2k tokens, and a 12k coordinator context.
- [orchestrator/src/sid_orchestrator/variants.py](orchestrator/src/sid_orchestrator/variants.py) and [graph.py](orchestrator/src/sid_orchestrator/graph.py): an optional `worker_profile`. When set, D-pipeline searchers (the wave and the follow-up) run as single-agent gateway teams with that profile instead of the T-Search harness. When unset, B, C and D are unchanged.
- [orchestrator/src/sid_orchestrator/coordinator.py](orchestrator/src/sid_orchestrator/coordinator.py): optional capture of each coordinator call's prompt and raw choice, with log-probabilities, written as a trace beside the searchers'. R2c needs it to train both roles; it is off by default.
- Which model a row uses is set by the served model name. Each checkpoint is its own experiment id, as the existing manifest pins already require.

*D. New package `training/` (`sid-train`).* Runs on the GPU box only, and is written and tested against fakes on the local host.
- **Dependencies:** ART (`openpipe-art`) is an optional `gpu` extra, so `make test` locally never installs vLLM or CUDA.
- **`art_api.py`:** the only module that imports ART, so an API or version mismatch found on the GPU box is fixed in one place.
- **`smoke`:** 2 questions, 1 RL step and 1 checkpoint evaluation. It is the first real run on the GPU box.
- **`rollout.py`:** one team episode, through the gateway HTTP API for R2a, R2b, width and single, or through the orchestrator D-pipeline in process for R2c.
  - Each episode gets a fresh `request_id`, so fresh document ids.
  - RRF fusion and the team Recall@10 and nDCG@10 reward come from the existing `fusion` and `metrics` code.
  - It applies the malformed-call penalty.
- **`trajectory.py`:** turns traces into an `art.Trajectory`.
  - The root is the main history. Other agents, and for R2c each coordinator call, become `additional_histories`.
  - An agent's own sampled turns become `Choice` objects. Inherited parent turns, tool results and received messages stay plain context, so they don't train.
- **`warmstart.py`:**
  - R2a: sample 500 questions × 4 episodes with a forced fork, keep the best 300–600, write the SFT JSONL, and run `train_sft_from_file`.
  - R2c: the same on base all-4B D2-deep episodes.
  - R2b: `_experimental_fork_checkpoint` from R2a's warm start.
- **`train.py`:** the ART `LocalBackend` loop.
  - 8 questions × 4 team attempts per step, at temperature 1.0.
  - Metrics: entropy; forks, messages and documents that arrived through a message; cap hits; invalid calls per role; GPU hours per step.
  - A checkpoint evaluation on `ckpt100` every 20 steps.
  - Logs: `steps.jsonl` and `evals.jsonl` (qids and numbers only), plus a sha256 manifest per checkpoint.
  - It starts and stops search-svc and the gateway around ART's vLLM.
- **`evaluate.py`:** R3 and the GPU reference rows. A standalone vLLM serves the base model and the stored adapters (`--enable-lora --lora-modules`), and the rows run through `sid-eval run`.
- **`prune.py`:** deletes checkpoints on the GPU box only when they are on the controller host's verified list, and never deletes warm starts.
- **Tests that need no ART and run on any local host:**
  - trajectory building from fake traces, including the masking of inherited turns and messages;
  - the reward;
  - warm-start filtering;
  - the manifest and pruning rules.

*E. GPU box scripts, `ops/trackb/gpu/` (Linux bash):*
- `bootstrap.sh`:
  - installs uv and a Linux JDK 21;
  - runs `uv sync` for search, gateway, orchestrator, evaluation and training (`--extra gpu`), re-locking `training/` if the Linux-only dependencies don't resolve;
  - downloads the index and refuses to continue if its fingerprint differs from the one recorded on the local host;
  - checks the dataset files and that the public `t-search-harness` repo is reachable.
- `run.sh <phase> <arm>`: runs `sid-train` in `tmux`, logging to `runs/track-b/<arm>/`.
- `status.sh`: GPU memory, current step, latest checkpoint evaluation, free disk.

*F. Air controller scripts, `ops/trackb/host/` (macOS bash):*
- `remote.env.example`: host, port, user, key and remote directory. The real `remote.env` is git-ignored.
- `trackb.sh push | bootstrap | start <phase> <arm> | status | logs | stop | pull`.
- `pull`:
  - rsyncs checkpoints into `runs/track-b/checkpoints/<arm>/<step>/`, plus `steps.jsonl` and `evals.jsonl`;
  - checks each checkpoint's sha256;
  - writes the verified list back to the GPU box.

  An optional launchd job pulls every 30 minutes.
- `push` sends code, configs, the open dataset files and the tokenizer. It never sends BCP data, models, `tools/`, `.venv` or `runs/` history, even from a full copy of the folder.
- `export_results.sh`: bundles Track B design files, records, `steps.jsonl`, `evals.jsonl` and the final adapters for the manual copy back to the local host.
- The scripts use only flags that macOS's `openrsync` supports, and `shasum -a 256` on the controller host (`sha256sum` on the GPU box).

*J. Transfer scripts (the local host):*
- `ops/trackb/pack_bundle.sh`: builds the tarball for the controller host, with the exclusions listed under "Controller bundle workflow".
- `ops/trackb/import_results.sh`: unpacks the controller host's results bundle and rebuilds `research/index.md`.

*G. The local host: T-Search rows and local GGUF scores.*
- `serving/lora_to_gguf.sh`: runs llama.cpp's `convert_lora_to_gguf.py` from source at the bundled build tag, and builds the f16 base GGUF.
- `serving/start_qwen_lora.sh`: llama-server with the f16 base and `--lora`; a second instance for row 11.
- Rows 11–14 and the final local GGUF scores run through `sid-eval run --dataset opendev`.

*H. Records and design files:*
- [evaluation/src/sid_eval/research.py](evaluation/src/sid_eval/research.py) gets a `kind: rl_run` record built from `steps.jsonl` and `evals.jsonl`. Per checkpoint it holds:
  - the arm and its warm-start source;
  - step and GPU hours;
  - dev Recall@10 and nDCG@10;
  - forks, messages and entropy;
  - the controller host path and sha256;
  - runtime decisions.

  `SCHEMA_VERSION` is bumped and v1 records still load. [evaluation/tests/test_research.py](evaluation/tests/test_research.py) changes with it, then `sid-eval research schema` runs.
- `research/experiments/track-b-r0.yaml` and `track-b-r2a.yaml` (later r2b, r2c and r3), plus the H1, H3 and H5 tests in `research/hypotheses.yaml`, all written before any launch.

*I. Verification:*
- The Makefile test loop gains `training`, and `make test` stays green.
- An offline smoke test runs a fake-model team episode through to an ART `Trajectory`.
- The Track A variant configs are unchanged.

**Implementation deviations (as built, Mon 23 Nov).** Where the list above and the code differ, the code and
[docs/track-b/README.md](docs/track-b/README.md) are current:
- Prompts live in `configs/prompts/trackb/`. Agents get 5 turns (`max_turns 5`, 5 per child), not 4. R1 samples with a fork hint in the root's prompt (`TB-swarm-warm`, profile `qwen4b-tb-warm`), stripped before fine-tuning, instead of a forced fork; it keeps up to 600 episodes with at least one fork, at most 2 per question, and fine-tunes with ART's `train_sft` in memory.
- `TB-coord` reads 5 passages x 512 tokens (wiki18 passages are about 100 words), not 3 documents x 2k.
- Gateway on the box: 128 slots (32 episodes x 4 agents) and 40 teams in flight.
- ART is installed into `training/.venv` by `bootstrap.sh` (`openpipe-art[backend]==0.5.24`, CUDA 12.8 torch), not through a `gpu` extra or a re-lock; on the box `training/.venv/bin/sid-train` is called directly.
- A policy proxy on :8300 maps the fixed name `tb-policy` to ART's `<model>@<step>` and sets the temperature for evaluations; older steps are served under ART's `exact_adapter_lease`.
- `train.py` does not start the services: `ops/trackb/gpu/run.sh up` supervises search-svc and the gateway, and stages run detached with `setsid` (not `tmux`), logging to `logs/trackb/`. A `STOP` file is consumed when obeyed.
- R0 runs its reference rows itself (sid-train, ckpt100, the same backend as checkpoint evaluations).
- Checkpoint copies on the controller host are per model, `runs/track-b/checkpoints/<model>/<step>/` (R1 and R2a share `tb-r2a`). Digests come from `sid-train manifest | pull-plan | verify` on both sides instead of `shasum`; the box caches digests of finished steps.
- The box downloads the T-Search snippet tokenizer itself (pinned revision and sha256) instead of the pack and push carrying it.
- R3 runs through `ops/trackb/gpu/r3.sh` and `serve_vllm.sh` (vLLM 0.34.0 via `uvx`), not `evaluate.py`. Experiment ids are `track-b-r3-<label>-s<k>` with the checkpoint step in the label, all under one design (`track-b-r3.yaml`, `experiments: [track-b-r3-*]`). `sid-eval run` gained `--coordinator-backend openai` for TB-coord on vLLM.
- Records: a separate `rl_run_record.v1` kind instead of a bump of `experiment_record.v1`, which is unchanged, so every existing record validates as it is. `sid-eval research record --match 'track-b-*'` rebuilds only Track B records.
- The base revision the box trains on is recorded in `logs/trackb/bootstrap.json`; the local host's f16 base for local GGUF scores is converted from the same revision.

**Docs and comments for the controller host's coding agent** (requested Mon 23 Nov; any agent, not only Cursor). The controller host's agent won't see this chat, so the docs must stand on their own.
- **`docs/track-b/README.md`:**
  - the machine roles and the diagram above, including that the local host never connects to the GPU box;
  - prerequisites on the controller host: uv, Homebrew `rsync` (optional), an SSH key, and `remote.env`;
  - the transfer steps and how results come back to the local host;
  - the runbook from data preparation through R0, R1, R2a, R2b, R2c and R3, with exact commands;
  - reading `status` and `evals.jsonl`, and applying the stop and collapse rules;
  - checkpoint storage and pruning;
  - recovery after a dropped SSH session, a killed run, or a full disk;
  - the constraints: BCP is never used; no query text under `research/`; warm starts are never deleted; each GPU launch needs your go; `make test` stays green.
- **`AGENTS.md`** (read by Codex, Cursor, Gemini CLI and most other agents; `CLAUDE.md` imports it for Claude Code): the repo-wide rules and a Track B section that points the agent to the README and lists the constraints.
- **Header comments:** every new script and module starts with one saying which machine runs it and what it must not do. In-code comments cover the non-obvious constraints, for example why inherited turns are masked and why pruning waits for the controller host's list.

**Unchanged:**
- Track A's code paths and variant configs;
- the pinned harness (`t-search-harness@997a0ba`);
- old manifests and records, which still validate.

**Release (if results justify it):**
- **Licences:**
  - Qwen3-4B is Apache 2.0.
  - The data needs attribution: HotpotQA (CC BY-SA), MuSiQue (CC BY), Wikipedia (CC BY-SA).
  - BCP is not used in training.
- **Artifacts on HF:** LoRA adapter or merged weights, GGUF, harness, model card.
- **Approval:** needs company open-source approval.

**Larger model later (outside this budget):**
- **Candidates:** T-Search (Qwen3.6-35B-A3B base) or SearchSwarm-30B-A3B; fallback plain Qwen3-30B-A3B instruct. GLM-4.5-Air (106B MoE, 12B active, trained for agentic use) is a further candidate. Its 4-bit GGUF is about 68–73 GB, so it doesn't fit an A100-40GB.
- **Cheapest experimental option:** one H200 with QLoRA for about 50 h, $150–300.
- **Reliable option:** 4–8×H100 for 1–3 days, $1–5K.

**References:**
- **s3 (arXiv 2611.08615),** checked Mon 23 Nov:
  - a fixed team of N equal peers, all on the same task; no leader, no roles, no spawning;
  - the team succeeds if any agent's answer is right, and no rankings are fused;
  - team reward = best team outcome × (1 − 0.25·token fraction), G=8 team attempts per problem;
  - fine-tuning on demonstrations is critical: without it, the swarm had no advantage over a solo-trained best-of-four;
  - the no-communication control removes the message tools and prompt text and starts from the same fine-tuned team policy. Removing communication cost 19 points;
  - individual reward fails when information must be shared;
  - the main control is a solo agent trained with the same budget, run as best-of-N;
  - Qwen3-0.6B and 1.7B, 200 RL updates.
- **Peer-forking swarm design notes** (checked Mon 23 Nov):
  - the query goes to one root agent; any agent can fork agents with forked context, up to a global cap;
  - tools: search, `fork`, `message`, `wait`, `list`, `report_helpful_ids`;
  - the harness fuses all reports with RRF, and agents don't report to their parent;
  - the episode advantage is applied evenly to all agents;
  - the fixed stem/fork-role harness was dropped because of role confusion;
  - messaging collapses as entropy falls; ADAPO with a target entropy of 0.5;
  - simulated-latency scheduling; fresh document IDs;
  - no coordinator agent emerged;
  - the swarm beats RRF over independent runs of the same model, per FLOP;
  - HotpotQA is largely saturated.
- **OpenPipe ART docs,** checked Mon 23 Nov: SFT training, additional histories, checkpoint forking, checkpoint deletion and supported models.
- **WideSeek-R1 (arXiv 2602.04634):** about 3,000 H100-hours for the 4B model.
- **MATPO (arXiv 2510.04678).**

## Corrected cost estimate
- **Earlier $15–20K estimate:** multi-agent RL on T-Search (35B MoE) with 32k contexts, on 8×H100 for 3–5 weeks including reruns.
- **First 50 h (R0, R2a's warm start and R2a RL):** 50 h × $1.00–1.99/h = **$50–100** on one A100-40GB.
- **All three arms at matched hours:** about 126–143 GPU hours, about **$126–285**. More if R2a keeps improving past 37 h and R2b and R2c are matched to it.
- **Local GGUF evaluation** (the local host) costs no GPU time: about 27–108 h for the T-Search rows at 100 questions, and 135–540 h at 500.
- ~~**No GPU cost for the T-Search rows:** they run on the local host (decided Mon 23 Nov).~~ Since Tue 24 Nov they run on Colab: compute units from the Google AI Ultra plan (about 8 CU per hour on an A100 80 GB; Ultra includes 1,000 or 2,000 CU a month), no extra rental. The A100 should be faster than the local host's local wall-clock hours above; row 12's first batch measures it.
- **For scale:** WideSeek-R1-4B used about 3,000 H100-hours (roughly $6–9K). 50–134 A100-hours is about 2–4% of that, so expect proof of learning, not a state-of-the-art model.
- **Hardware limit:** a 40 GB GPU cannot RL-train T-Search, or run T-Search rollouts next to the trainer.

## Appendix: discussion notes (Sun 22 and Mon 23 Nov 2026)
These came up while refining Track B. Some don't change a plan step, but they are recorded so nothing is lost.

**How the reference systems combine results** (checked against both sources on Mon 23 Nov):
- **Peer-Forking Swarm:** one root agent receives the query and may fork more agents; children may fork too, up to a global cap. A forked agent starts from a copy of the forker's context. Agents message each other's inboxes, and messages arrive with the next tool result. Each agent ends with `report_helpful_ids`, and the harness fuses every report with RRF. Children don't report to their parent, though they often message their ID lists before reporting. Single-agent runs report one ranked list, so there is nothing to fuse.
- **s3:** no parent agent and no spawning. N equal peers start together on the same task; each has its own copy of the task, and in the number task each also holds a private number. Each agent submits its own answer, and the team scores if any answer is right. In the number task, agents learned to broadcast their piece once, and every agent collected the pieces and submitted. No leader emerged.
- **Our plan uses:** harness RRF over every agent's report (`fusion: all`).

**Pre-trained spawning models considered instead of RL:**
- **WideSeek-R1-4B:** an RL-trained lead that spawns subagents, which is a centralised design. In ws-pilot it scored 0.041 Recall@10, against 0.41–0.47 for B and 0.006 for BM25 alone. The run report points to a task mismatch:
  - the lead ends with a text answer (45 of 45 terminations) and cites only 2.7 documents per query;
  - it was trained for wide, table-filling web searches;
  - it made about 12 model calls per query and sent no messages;
  - only 11 of 20 queries finished.

  So 0.041 shows WideSeek doesn't transfer as is. It doesn't show that a trained central orchestrator can't work. It was dropped from Track B as a different model.
- **SearchSwarm-30B-A3B:** tested prompt-only; it spawned once, with 2 children, in one tree run.
- **MATPO:** one model plays both planner and worker; the published model is 14B. Untested; it could be a local-only reference row through a protocol adapter.
- **Conclusion:** none of these replaces RL. No open model spawns peers on its own, so the swarm needs RL. A pre-trained orchestrator differs in size, data, reward and training compute, so it can't stand in for R2c. The cheaper path of training only R2a and comparing it with MATPO and WideSeek was declined, because it gives up the fair claim.

**GLM** (asked about on Sun 22 Nov): Track B stays on Qwen3-4B. It fits the budget, it is in the same family as T-Search, and it fits the existing harness.
- **GLM-4-9B-0414:** the only GLM that fits the budget. It roughly halves the RL steps per hour, and it would need harness changes for its chat and tool format.
- **GLM-4.5-Air:** a larger-model candidate, listed above.
- **GLM-4.6 and 5.2:** far outside the budget.
- **Possible cheap uses:** a prompt-only H4 spawning check with GLM-4-9B on the local host, and a second model family for H5 in a later extension.

**Why R2c needs RL too:** if only the swarm is trained, a swarm win shows only that RL helps. Training both on the same data, reward and hours is what isolates decentralised against centralised control.

**Central setup:** no messaging between searchers. All results go back to the coordinator, which decides whether to launch the follow-up.

**What the arms don't isolate:** spawning against no spawning under training. The width control is untrained, and the trained solo best-of-N control was not added.

**Earlier budget rule, replaced:** "R2a and R2c get about 17–18 h each; stop R2a early if agents never message; R2b only in the extension". It is replaced by R2a first, continuing while it improves, with R2b and R2c later at matched hours.

**Machine notes (Mon 23 Nov):**
- **The GPU runs:** controlled from a SSH controller host, not the local host. Its memory doesn't matter, because it runs no model.
- **The controller host can't be an evaluation machine:** it can't hold T-Search (24 GB), and it would take about 3–6 h to score one checkpoint with the 4B model.
- **ART's `LocalBackend`:** the training script, vLLM and the trainer must share one machine, so the gateway and search-svc live on the GPU box too. ART's docs list one other backend, `ServerlessBackend`, which trains on W&B-managed GPUs rather than our A100.
- **Repo state:** no commits and no remote yet. The folder goes to the controller host as a one-time copy, and the local host never talks to the GPU. The rented box gets the code by rsync from the controller host, so no git credentials are needed there.
- **Gateway dependency:** building the gateway's environment needs the pinned `t-search-harness` from GitHub. It is public and resolved without credentials (checked Mon 23 Nov).
- **macOS `rsync`:** it is `openrsync` (protocol 29) on the local host and likely on the controller host, so the scripts avoid GNU-only flags.
- **Folder sizes on the local host (Mon 23 Nov):** `models/` 52 GB, `tools/` 1.3 GB, `data/` 2.1 GB (2.0 GB of it BCP), `runs/` 469 MB. The Wikipedia index will add about 10–20 GB.
- **Throughput risk:** search-svc holds one lock per corpus, which may limit rollout speed on 21M passages. R0 measures it, and a searcher pool is the fix.

**Corrections made during the discussion:**
- The T-Search local runtime estimate at 500 questions; see the open decision.
- R3 takes about 7–13 GPU h for the ten 4B rows at 500 questions × 3 samples, not 3–4 h. That makes the total about 126–143 GPU h instead of 129–134, partly offset by a shorter R0 and R1.
- Checkpoint evaluations moved from the local host (about 30–60 minutes each, which was optimistic for the f16 base) to the GPU box (6–12 minutes each).
- Messaging switched off at inference is not R2b: it shows how much a trained swarm relies on messaging, not whether training with messaging helps.
- RL never uses the dev questions; all arms train on the train splits.
- In R2a and R2b no agent combines the results; the harness does.
- The one-shot baseline is BM25, not vector search, which doesn't exist in the stack.
- Checkpoints are written to disk, not kept in GPU memory, and are adapters of about 80–150 MB, not 4B parameters.
- A LoRA-trained arm is still fully RL-trained.
- Untrained Qwen3-4B swarm numbers don't exist from Track A; R0 measures them.
- Qwen + T-Search numbers exist only on BrowseComp-Plus (D2-deep 0.532 and 0.557), which isn't comparable with open-dev checkpoints.

**Constraints still in force:**
- BCP is evaluation-only and is not used in Track B. Decrypted BCP stays out of git and tuning prompts.
- Nothing under `research/` contains query, answer or document text.
- Track B implementation is approved (Mon 23 Nov), but each GPU launch needs your go.
- The 100-query held-out BCP run needs your explicit approval.
- Track A's B/C/D harness stays pinned.
- `make test` stays green.
- Record-schema changes go with their tests and a schema bump.
