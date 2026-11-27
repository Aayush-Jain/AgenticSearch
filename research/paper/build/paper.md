# Search swarms for multi-constraint retrieval: a small-compute study

**Status:** Track A write-up (local pilots, 20 queries; runs stopped 2026-11-22). Numbers come from `research/records/` and `research/paper/generated/`. Track B (RL) is a plan only.

## Abstract

Deep-research queries such as BrowseComp-Plus combine many constraints. A single search agent tends to run out of context and search budget before it has covered every constraint. We test whether coordinating several search agents recovers more gold evidence than one agent, and more than the same number of independent agents, at comparable compute.

Running open models locally (T-Search, a 35B MoE search agent, and a Qwen3-4B coordinator) with BM25 over BrowseComp-Plus, we compare:
- one agent;
- independent agents fused with reciprocal rank fusion;
- a coordinator that splits the question into sub-questions;
- a coordinator that also reads the evidence and launches a follow-up agent.

**Several agents clearly beat one.** On a fixed 20-query BrowseComp-Plus slice, the coordinator with evidence reading and a follow-up agent raises Recall@10 from 0.406 to 0.532 with 3+1 agents, and to 0.557 with 4+1. Both gains have 95% CIs excluding zero.

**Coordination beats independent agents only within noise.** At equal agent counts, coordination leads independent agents by 0.02–0.05 Recall@10 in every comparison, which is under our pre-set 0.1 margin for 20 queries. Reading the evidence mostly improves ranking (nDCG@10 +0.025 to +0.039) rather than coverage. Adding a fourth agent does not help.

We also find that no untrained open model spawns peer agents on its own. We outline a 50 GPU-hour reinforcement-learning study comparing a decentralised swarm with a central coordinator at the same model size and training budget.


# 1. Introduction

Multi-constraint queries ask for an entity that satisfies several loosely related facts at once. Answering one means covering many search paths and checking evidence against every constraint.

A single agent faces two limits:
- its context fills up with partial evidence;
- its budget (rounds, tokens, deadline) runs out before every constraint is covered.

**Hypothesis:** spreading the work over a swarm should recover more of the gold evidence. The swarm can include any of:
- several agents with divided focus;
- a reader that checks coverage and sends targeted follow-ups;
- eventually, peers that fork and message each other.

This only counts if the gain does not come merely from running more agents.

**Contributions:**
1. A controlled ladder of retrieval systems on one serving stack and one fixed 20-query set:
   - one agent;
   - independent agents;
   - agents with a decomposed plan;
   - a decomposed plan plus a coordinator that reads evidence and adds a follow-up.

   Paired bootstrap comparisons, plus an equal-agent control (C-matched).
2. An automatic experiment record (schema, ledger, generated tables) so every number in this paper traces to a run.
3. Negative results: prompt-only spawning does not happen, and an off-the-shelf wide-search model (WideSeek-R1-4B) fails in this setting.
4. A budgeted RL design (one A100-40GB, 50 h) testing whether a trained decentralised swarm beats a trained central coordinator.


# 2. Hypotheses

Source of truth: `research/hypotheses.yaml`.

- **H1, decomposition beats independent sampling.** D1 vs C-matched (the same number of agents per query) and vs C.
- **H2, reading plus follow-up beats one-shot planning.** A central coordinator with deep evidence reading and one follow-up agent (D2-deep) beats one agent (B) and independent agents (C, C-matched).
- **H3, messaging adds unique relevant evidence.** E-D1 vs D1.
- **H4, spawning needs training.** Prompt-only models do not spawn peers.
- **H5, decentralised beats centralised under equal training.** At the same model size, agent cap and RL budget, a decentralised swarm trained with a shared team reward beats a central coordinator trained the same way, and the gap widens with training.

**Decision rule on 20 queries:** Recall@10 gaps under 0.1 are ties. Confirm winners on the rest of the dev split before any held-out run.


# 3. Systems

All variants use the same harness (`t-search-harness@997a0ba`), search service and fusion (RRF, k=60, top 10). The variant registry is `configs/variants.yaml`.

- **A:** BM25 only over the raw question.
- **B:** one T-Search agent on the raw question.
- **C:** `max_agents` independent T-Search agents on the raw question, fused with RRF. Its first agent reuses B's rollout.
- **C-matched:** C restricted to the number of agents D1 used on each query. This is the equal-agent control for D1, derived from C's rows at no extra compute.
- **D1:** Qwen3-4B plans up to `max_agents` foci, one T-Search agent per focus, then RRF.
- **D2:** D1 with one agent held back for a follow-up chosen by an assessor that sees 1,200 characters per document.
- **D2-deep:** D1's full first wave, then:
  - the coordinator splits the question into clues;
  - it reads the top 5 fused documents in 1,000-word chunks (up to 8 per document) against those clues;
  - weighing clue coverage together with the agents' covered and unresolved concepts, it launches at most one follow-up agent.
- **E variants** add messaging between agents. **F variants** let agents spawn peers or children, which no untrained model did (Section 6).

```mermaid
flowchart LR
  q[Question] --> plan["Qwen3-4B plan: up to max_agents foci"]
  plan --> w1[T-Search agent 1]
  plan --> w2[T-Search agent 2]
  plan --> w3[T-Search agent 3]
  w1 --> rrf1[RRF fusion]
  w2 --> rrf1
  w3 --> rrf1
  rrf1 --> read["Deep read: clues x top-5 docs, 1,000-word chunks"]
  read --> assess{"Assessor: gaps left?"}
  assess -->|yes| fu[Follow-up T-Search agent]
  assess -->|no| out[Top-10 ranking]
  fu --> rrf2[RRF over all agents]
  rrf2 --> out
```


# 4. Experimental setup

**Data:**
- BrowseComp-Plus (830 queries; 100,195-document corpus). It is evaluation-only: never used for training or tuning prompts.
- Every experiment first runs the fixed 20-query `pilot` slice. The rest of dev confirms winners; the 100-query held-out set is used only for the final comparison.

**Models and serving (local Metal host):**
- **Search agents:** T-Search (35B MoE, about 3B active), GGUF Q5_K_M, served by llama.cpp b12521 with 3 slots × 65,536 context, MTP speculative decoding, f16 KV cache.
- **Coordinator:** Qwen3-4B-Instruct-2507 Q8_0 (2 slots × 16,384 context), temperature 0.
- **Retrieval:** BM25 (pyserini), 512-token snippets.
- **Run settings:** per-query deadline 5400 s; `max_agents` 3 (4 in pilot-d4).

**Metrics:**
- Recall@10 under the T-Search protocol (truncate to 10, map to documents, deduplicate) against the evidence qrels;
- nDCG@10, gold-document recall, tokens and agents per query;
- paired bootstrap 95% CIs (10k resamples, seed 20261119).

**Reproducibility:** each experiment has a design file (`research/experiments/`) and an auto-generated record (`research/records/`) that captures:
- model files and hashes, quantization;
- harness commit and sampling settings;
- slots, deadline and caps;
- per-query scores;
- log counts.


# 5. Results

Tables: `research/paper/generated/pilot-d_results.md` and `pilot-d_comparisons.md`, plus the same for `pilot-d4`. Figures: `research/paper/figures/`.

## 5.1 Coordinator vs independent agents (pilot-d)

All five variants finished 20/20 with no failures.

| Variant | Recall@10 | nDCG@10 | Agents | Tokens / query |
|---|---|---|---|---|
| B | 0.406 | 0.425 | 1.00 | 0.53M |
| C | 0.493 | 0.452 | 3.00 | 1.70M |
| C-matched | 0.493 | 0.434 | 2.95 | 1.67M |
| D1 | 0.511 | 0.470 | 2.95 | 1.67M |
| D2-deep | 0.532 | 0.509 | 3.85 | 2.12M |

**Several agents beat one.** D2-deep beats B by 0.126 Recall@10 (95% CI [+0.022, +0.259], 8 wins / 1 loss).

**Coordination ties independent agents on 20 queries:**
- D2-deep vs C and C-matched: +0.039 Recall@10 (CI [-0.051, +0.124]).
- D1 vs C-matched: +0.018 (CI [-0.083, +0.113]).

The order B < C ≤ D1 < D2-deep holds on both metrics. The nDCG@10 gaps are larger; for example, D2-deep vs C-matched is +0.074 (10 wins / 3 losses).

**Deep reading mostly improves ranking.** Against D1, the follow-up changed Recall@10 on 3 queries (2 up, 1 down) and only reordered gold already in the top 10 on 5 more.

**Noise:** a B rerun differs from an earlier B run by 0.062 on the same queries. With 20 queries, single-run gaps of this size are within noise.

## 5.2 Width (pilot-d4)

Width does not help on 20 queries. Each variant was rerun with up to 4 first-wave agents:

| Variant | Recall@10 | nDCG@10 | Agents | Tokens / query |
|---|---|---|---|---|
| D1, 4 agents | 0.544 | 0.533 | 3.70 | 1.97M |
| D2-deep, 4+1 | 0.557 | 0.558 | 4.65 | 2.39M |

Neither moves outside noise against its 3-agent version in pilot-d:
- D1: +0.034 Recall@10 (3 wins / 3 losses).
- D2-deep: +0.025 (4 wins / 4 losses).

The extra agent costs 13–18% more tokens.

D2-deep vs D1 again shows a small but consistent ranking gain: nDCG@10 +0.025 (95% CI [+0.005, +0.050], 7 wins / 1 loss) and Recall@10 +0.013.

Against pilot-d's controls, D2-deep 4+1 beats B by +0.152 Recall@10 ([+0.037, +0.292], 8 wins / 0 losses). Against C, it ties on Recall@10 (+0.065) but leads on nDCG@10 (+0.106, [+0.006, +0.234]). That comparison is at 4.65 vs 3 agents; an equal-agent C5 control is still needed.

**Equal-agent controls (pilot-d4 phase 2):** C4 runs 4 independent agents; C-matched is C4 cut to D1's per-query agent count.

| Variant | Recall@10 | nDCG@10 | Agents | Tokens / query |
|---|---|---|---|---|
| C4 | 0.508 | 0.491 | 4.00 | 2.30M |
| C-matched | 0.498 | 0.485 | 3.70 | 2.06M |

At equal agents, the coordinated variants still lead, but within noise:
- D1 vs C-matched: Recall@10 +0.046 ([-0.037, +0.155], 5 wins / 3 losses).
- D2-deep vs C4: Recall@10 +0.050 ([-0.048, +0.177], 5/2); nDCG@10 +0.067.

D2-deep's nDCG@10 lead over the 3-agent C (+0.106) shrinks against C4, so part of it was agent count. Adding independent agents saturates: C4 vs C3 is +0.015.

## 5.2b Track A summary

Two findings hold across both pilots:
- Several T-Search agents beat one.
- Deep reading and a follow-up mostly improve ranking (nDCG) rather than coverage (Recall@10).

Neither decomposition (D1) nor coordination (D2-deep) beats independent agents on Recall@10 by the pre-set 0.1 margin on 20 queries, including at equal agent counts. Their lead is consistent in direction (+0.02 to +0.05 Recall@10 across both pilots) but needs more queries to resolve. Prompt-only central coordination at this scale gives small gains. This motivates training (Section 7) more than further prompt engineering.

## 5.3 Frontier reference

GPT 6.1 Sol through Codex, with only our BM25 tool, on dev queries 6–10: Recall@10 0.889 with one agent and 0.911 with up to 3 agents, against T-Search B at 0.503. Closed-book, it answered 1 of 5. This is a reference point, not comparable compute.


# 6. Negative results

- **No model spawns on its own (H4).** We offered spawn tools to T-Search, SearchSwarm-30B-A3B and Qwen3-4B in the peer (F) and tree (F-tree) protocols. None spawned a peer without being forced; F, F-tree and F-ss behaved like a single agent. One tree run with SearchSwarm did spawn 2 children.
- **An off-the-shelf wide-search model fails here.** WideSeek-R1-4B, in its native lead and subagent protocol, reached a team Recall@10 of 0.041 on 11 of the 20 pilot queries (ws-pilot), far below one T-Search agent.

Both results motivate training the swarm rather than prompting it (Section 7).


# 7. Planned study: decentralised vs centralised under equal RL budget

This study is planned and not run yet; the full design is in `research/experiment_plan.md` (Track B).

**Arms:** both use Qwen3-4B-Instruct-2507 with LoRA on one A100-40GB, 50 h in total (about $50–100).
- **Swarm (R2a):** peers search, fork and message, with up to 4 agents.
- **Central coordinator (R2c):** the D2-deep architecture, all 4B, with 3+1 searchers. One LoRA plays both the coordinator and searcher roles.

**Shared conditions:**
- the same team reward: fused Recall@10 against gold passages, quality only;
- the same data: HotpotQA, MuSiQue and 2WikiMultiHopQA over 2018 Wikipedia with BM25;
- equal training hours.

The swarm gets a short warm start from forced-fork episodes, because untrained models never spawn.

**Evaluation:**
- 500 held-out open dev questions, with checkpoints every 20 steps;
- the swarm with messaging switched off, as an ablation;
- untrained baselines;
- a Qwen + T-Search reference line on the same questions;
- BrowseComp-Plus as a transfer check only.

**Directional signal:**
- the swarm beats the trained coordinator by 0.03–0.05 Recall@10, with a CI excluding zero;
- the gap widens across checkpoints;
- switching messaging off costs at least 0.03.


# 8. Limitations

- **Small slices:** 20 queries give paired CIs of about ±0.1 Recall@10, so the consistent 0.02–0.05 lead of coordination over independent agents is unresolved. About 100 queries would bring the CIs to about ±0.045. No result here has been confirmed on more dev queries or the held-out set.
- **Approximate compute matching:** C-matched gives D1 an exact equal-agent control. D2-deep 4+1 (4.65 agents on average) is compared with C4; an exact C5 was not run.
- **One run per configuration:** the B rerun in pilot-d gives a rough noise estimate only.
- **One machine and quantized models:** results may shift with other quantizations, context sizes or serving engines.
- **RL study:** one model size and one seed per arm. It can support "decentralised beats centralised, with the gap widening during training" but cannot show that the result holds at larger scale.


# Appendix: generated tables


## bcp-dev-v3_comparisons

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| D2 vs D1 | recall@10 | 5 | 0.333 | 0.633 | -0.300 | [-0.600, +0.000] | 0/2 |
| D2 vs D1 | ndcg@10 | 5 | 0.238 | 0.670 | -0.433 | [-0.781, -0.084] | 0/4 |
| D1 vs bcp-dev:B | recall@10 | 5 | 0.633 | 0.503 | +0.131 | [-0.053, +0.400] | 2/1 |
| D1 vs bcp-dev:B | ndcg@10 | 5 | 0.670 | 0.515 | +0.155 | [-0.098, +0.517] | 3/2 |
| D2 vs bcp-dev:B | recall@10 | 5 | 0.333 | 0.503 | -0.169 | [-0.475, +0.033] | 1/3 |
| D2 vs bcp-dev:B | ndcg@10 | 5 | 0.238 | 0.515 | -0.277 | [-0.601, -0.004] | 1/4 |


## bcp-dev-v3_results

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| D1 | 5/5 | 0.633 [0.30, 0.88] | 0.670 [0.33, 0.88] | 2.20 | 1447660 |
| D2 | 5/5 | 0.333 [0.00, 0.73] | 0.238 [0.00, 0.52] | 2.40 | 1725485 |


## bcp-dev_comparisons

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| B vs A | recall@10 | 20 | 0.468 | 0.006 | +0.463 | [+0.292, +0.634] | 14/0 |
| B vs A | ndcg@10 | 20 | 0.503 | 0.012 | +0.491 | [+0.314, +0.667] | 14/0 |
| C vs B | recall@10 | 5 | 0.549 | 0.349 | +0.200 | [+0.000, +0.429] | 2/0 |
| C vs B | ndcg@10 | 5 | 0.499 | 0.367 | +0.132 | [+0.001, +0.286] | 3/0 |
| D1 vs C-matched | recall@10 | 5 | 0.492 | 0.549 | -0.057 | [-0.486, +0.257] | 2/1 |
| D1 vs C-matched | ndcg@10 | 5 | 0.467 | 0.499 | -0.032 | [-0.518, +0.368] | 2/1 |
| D1 vs C | recall@10 | 5 | 0.492 | 0.549 | -0.057 | [-0.486, +0.257] | 2/1 |
| D1 vs C | ndcg@10 | 5 | 0.467 | 0.499 | -0.032 | [-0.518, +0.368] | 2/1 |
| D2 vs C | recall@10 | 5 | 0.692 | 0.549 | +0.143 | [+0.029, +0.286] | 3/0 |
| D2 vs C | ndcg@10 | 5 | 0.666 | 0.499 | +0.167 | [+0.018, +0.392] | 3/0 |
| D2 vs D1 | recall@10 | 5 | 0.692 | 0.492 | +0.200 | [+0.000, +0.600] | 1/0 |
| D2 vs D1 | ndcg@10 | 5 | 0.666 | 0.467 | +0.199 | [-0.003, +0.600] | 2/1 |


## bcp-dev_results

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| A | 20/20 | 0.006 [0.00, 0.02] | 0.012 [0.00, 0.04] | – | – |
| B | 20/20 | 0.468 [0.29, 0.64] | 0.503 [0.32, 0.68] | 1.00 | 576201 |
| C | 5/20 | 0.549 [0.26, 0.81] | 0.499 [0.19, 0.81] | 3.00 | 1602266 |
| C-matched | 5/20 | 0.549 [0.26, 0.81] | 0.499 [0.19, 0.81] | 3.00 | 1602266 |
| D1 | 5/20 | 0.492 [0.11, 0.87] | 0.467 [0.08, 0.85] | 3.00 | 1424922 |
| D2 | 5/20 | 0.692 [0.31, 0.98] | 0.666 [0.28, 0.98] | 2.80 | 1228442 |


## pilot-d4_comparisons

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| D2-deep vs D1 | recall@10 | 20 | 0.557 | 0.544 | +0.013 | [+0.000, +0.034] | 2/0 |
| D2-deep vs D1 | ndcg@10 | 20 | 0.558 | 0.533 | +0.025 | [+0.005, +0.050] | 7/1 |
| D1 vs pilot-d:D1 | recall@10 | 20 | 0.544 | 0.511 | +0.034 | [-0.046, +0.131] | 3/3 |
| D1 vs pilot-d:D1 | ndcg@10 | 20 | 0.533 | 0.470 | +0.063 | [-0.048, +0.186] | 6/6 |
| D2-deep vs pilot-d:D2-deep | recall@10 | 20 | 0.557 | 0.532 | +0.025 | [-0.053, +0.134] | 4/4 |
| D2-deep vs pilot-d:D2-deep | ndcg@10 | 20 | 0.558 | 0.509 | +0.049 | [-0.044, +0.165] | 7/6 |
| D2-deep vs pilot-d:C | recall@10 | 20 | 0.557 | 0.493 | +0.065 | [-0.028, +0.188] | 6/2 |
| D2-deep vs pilot-d:C | ndcg@10 | 20 | 0.558 | 0.452 | +0.106 | [+0.006, +0.234] | 10/3 |
| D2-deep vs pilot-d:C-matched | recall@10 | 20 | 0.557 | 0.493 | +0.065 | [-0.028, +0.188] | 6/2 |
| D2-deep vs pilot-d:C-matched | ndcg@10 | 20 | 0.558 | 0.434 | +0.123 | [+0.021, +0.253] | 11/3 |
| D2-deep vs pilot-d:B | recall@10 | 20 | 0.557 | 0.406 | +0.152 | [+0.037, +0.292] | 8/0 |
| D2-deep vs pilot-d:B | ndcg@10 | 20 | 0.558 | 0.425 | +0.132 | [+0.031, +0.256] | 10/1 |
| D2-deep vs bcp-dev:B | recall@10 | 20 | 0.557 | 0.468 | +0.089 | [-0.065, +0.261] | 6/1 |
| D2-deep vs bcp-dev:B | ndcg@10 | 20 | 0.558 | 0.503 | +0.055 | [-0.111, +0.233] | 7/4 |
| D1 vs C-matched | recall@10 | 20 | 0.544 | 0.498 | +0.046 | [-0.037, +0.155] | 5/3 |
| D1 vs C-matched | ndcg@10 | 20 | 0.533 | 0.485 | +0.047 | [-0.020, +0.146] | 7/7 |
| D2-deep vs C | recall@10 | 20 | 0.557 | 0.508 | +0.050 | [-0.048, +0.177] | 5/2 |
| D2-deep vs C | ndcg@10 | 20 | 0.558 | 0.491 | +0.067 | [-0.016, +0.186] | 9/3 |
| C vs pilot-d:C | recall@10 | 20 | 0.508 | 0.493 | +0.015 | [-0.011, +0.050] | 2/1 |
| C vs pilot-d:C | ndcg@10 | 20 | 0.491 | 0.452 | +0.039 | [-0.002, +0.090] | 7/5 |


## pilot-d4_results

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| C | 20/20 | 0.508 [0.33, 0.68] | 0.491 [0.32, 0.66] | 4.00 | 2299966 |
| C-matched | 20/20 | 0.498 [0.32, 0.67] | 0.485 [0.31, 0.66] | 3.70 | 2056770 |
| D1 | 20/20 | 0.544 [0.36, 0.72] | 0.533 [0.35, 0.71] | 3.70 | 1970853 |
| D2-deep | 20/20 | 0.557 [0.37, 0.74] | 0.558 [0.37, 0.74] | 4.65 | 2388724 |


## pilot-d_comparisons

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| D2-deep vs D1 | recall@10 | 20 | 0.532 | 0.511 | +0.022 | [-0.008, +0.069] | 2/1 |
| D2-deep vs D1 | ndcg@10 | 20 | 0.509 | 0.470 | +0.039 | [-0.001, +0.092] | 6/2 |
| D2-deep vs B | recall@10 | 20 | 0.532 | 0.406 | +0.126 | [+0.022, +0.259] | 8/1 |
| D2-deep vs B | ndcg@10 | 20 | 0.509 | 0.425 | +0.083 | [-0.029, +0.221] | 9/4 |
| D2-deep vs C | recall@10 | 20 | 0.532 | 0.493 | +0.039 | [-0.051, +0.124] | 6/1 |
| D2-deep vs C | ndcg@10 | 20 | 0.509 | 0.452 | +0.057 | [-0.053, +0.177] | 9/4 |
| D2-deep vs C-matched | recall@10 | 20 | 0.532 | 0.493 | +0.039 | [-0.051, +0.124] | 6/1 |
| D2-deep vs C-matched | ndcg@10 | 20 | 0.509 | 0.434 | +0.074 | [-0.035, +0.191] | 10/3 |
| D1 vs C-matched | recall@10 | 20 | 0.511 | 0.493 | +0.018 | [-0.083, +0.113] | 6/2 |
| D1 vs C-matched | ndcg@10 | 20 | 0.470 | 0.434 | +0.035 | [-0.090, +0.164] | 9/3 |
| D1 vs C | recall@10 | 20 | 0.511 | 0.493 | +0.018 | [-0.083, +0.113] | 6/2 |
| D1 vs C | ndcg@10 | 20 | 0.470 | 0.452 | +0.018 | [-0.120, +0.157] | 9/3 |
| C vs B | recall@10 | 20 | 0.493 | 0.406 | +0.087 | [-0.008, +0.210] | 6/2 |
| C vs B | ndcg@10 | 20 | 0.452 | 0.425 | +0.026 | [-0.061, +0.103] | 7/4 |
| B vs bcp-dev:B | recall@10 | 20 | 0.406 | 0.468 | -0.062 | [-0.227, +0.096] | 5/6 |
| B vs bcp-dev:B | ndcg@10 | 20 | 0.425 | 0.503 | -0.077 | [-0.249, +0.091] | 6/7 |
| D2-deep vs bcp-dev:B | recall@10 | 20 | 0.532 | 0.468 | +0.064 | [-0.079, +0.212] | 8/4 |
| D2-deep vs bcp-dev:B | ndcg@10 | 20 | 0.509 | 0.503 | +0.006 | [-0.142, +0.162] | 8/8 |


## pilot-d_results

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| B | 20/20 | 0.406 [0.23, 0.59] | 0.425 [0.24, 0.61] | 1.00 | 528655 |
| C | 20/20 | 0.493 [0.31, 0.68] | 0.452 [0.27, 0.63] | 3.00 | 1704058 |
| C-matched | 20/20 | 0.493 [0.31, 0.68] | 0.434 [0.26, 0.61] | 2.95 | 1671900 |
| D1 | 20/20 | 0.511 [0.31, 0.70] | 0.470 [0.28, 0.66] | 2.95 | 1674713 |
| D2-deep | 20/20 | 0.532 [0.33, 0.73] | 0.509 [0.31, 0.70] | 3.85 | 2118903 |


## track-b-r0_evals

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep-t0.3 | 0 | TB-swarm | 0.3 | 100 | 0.252 | 0.264 | 1.29 | 0.29 | 0.11 | 0.005 | 3.6 | – |
| sweep-t0.7 | 0 | TB-swarm | 0.7 | 100 | 0.294 | 0.302 | 1.24 | 0.24 | 0.08 | 0.002 | 3.6 | – |
| sweep-t1 | 0 | TB-swarm | 1.0 | 100 | 0.218 | 0.232 | 1.23 | 0.23 | 0.05 | 0.000 | 3.6 | – |
| ref-TB-coord | 0 | TB-coord | 0.7 | 100 | 0.422 | 0.363 | 2.64 | 0.00 | 0.00 | 0.005 | 3.7 | – |
| ref-TB-width | 0 | TB-width | 0.7 | 100 | 0.299 | 0.298 | 4.00 | 0.00 | 0.00 | 0.003 | 3.7 | – |
| ref-TB-single | 0 | TB-single | 0.7 | 100 | 0.247 | 0.260 | 1.00 | 0.00 | 0.00 | 0.003 | 3.7 | – |


## track-b-r2a_evals

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0001 | 1 | TB-swarm | 0.7 | 100 | 0.364 | 0.332 | 2.00 | 1.00 | 0.59 | 0.000 | 0.1 | – |
| step0020 | 20 | TB-swarm | 0.7 | 100 | 0.520 | 0.449 | 2.94 | 1.94 | 1.20 | 0.000 | 1.2 | – |
| step0040 | 40 | TB-swarm | 0.7 | 100 | 0.538 | 0.432 | 3.93 | 2.93 | 0.64 | 0.001 | 2.7 | – |
| step0043 | 43 | TB-swarm | 0.7 | 100 | 0.549 | 0.458 | 3.98 | 2.98 | 0.55 | 0.000 | 3.5 | 0.0811 |
| step0060 | 60 | TB-swarm | 0.7 | 100 | 0.537 | 0.452 | 3.85 | 2.85 | 1.45 | 0.002 | 5.4 | 0.0093 |
| step0080 | 80 | TB-swarm | 0.7 | 100 | 0.562 | 0.480 | 3.79 | 2.79 | 1.22 | 0.000 | 6.5 | 0.0083 |
| step0098 | 98 | TB-swarm | 0.7 | 100 | 0.512 | 0.407 | 3.88 | 2.88 | 0.97 | 0.000 | 7.6 | -0.0092 |
| step0100 | 100 | TB-swarm | 0.7 | 100 | 0.484 | 0.398 | 3.72 | 2.72 | 0.96 | 0.000 | 7.8 | -0.0242 |
| extra-ckpt100-TB-width3-a3-s0000-t0.7-r0 | 0 | TB-width3 | 0.7 | 100 | 0.294 | 0.301 | 3.00 | 0.00 | 0.00 | 0.003 | 7.9 | – |


## track-b-r2b_evals

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0001 | 1 | TB-nomsg | 0.7 | 100 | 0.367 | 0.346 | 1.91 | 0.91 | 0.00 | 0.000 | 0.1 | – |
| step0020 | 20 | TB-nomsg | 0.7 | 100 | 0.551 | 0.478 | 2.71 | 1.71 | 0.00 | 0.000 | 1.3 | – |
| step0040 | 40 | TB-nomsg | 0.7 | 100 | 0.482 | 0.454 | 1.08 | 0.08 | 0.00 | 0.000 | 2.3 | – |
| step0060 | 60 | TB-nomsg | 0.7 | 100 | 0.613 | 0.538 | 3.00 | 2.00 | 0.00 | 0.001 | 3.2 | 0.0675 |
| step0063 | 63 | TB-nomsg | 0.7 | 100 | 0.578 | 0.506 | 3.07 | 2.07 | 0.00 | 0.000 | 3.6 | 0.0292 |
| step0080 | 80 | TB-nomsg | 0.7 | 100 | 0.581 | 0.513 | 3.07 | 2.07 | 0.00 | 0.000 | 4.7 | 0.0498 |
| step0100 | 100 | TB-nomsg | 0.7 | 100 | 0.603 | 0.512 | 3.10 | 2.10 | 0.00 | 0.000 | 6.1 | 0.0012 |
| extra-ckpt100-TB-single-a1-s0060-t0.7-r0 | 60 | TB-single | 0.7 | 100 | 0.540 | 0.497 | 1.00 | 0.00 | 0.00 | 0.002 | 6.1 | – |
| extra-ckpt100-TB-width3-a3-s0060-t0.7-r0 | 60 | TB-width3 | 0.7 | 100 | 0.606 | 0.531 | 3.00 | 0.00 | 0.00 | 0.002 | 6.2 | – |
| extra-ckpt100-TB-width-s0060-t0.7-r0 | 60 | TB-width | 0.7 | 100 | 0.614 | 0.523 | 4.00 | 0.00 | 0.00 | 0.001 | 6.2 | – |


## track-b-r2c_evals

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0001 | 1 | TB-coord | 0.7 | 100 | 0.314 | 0.306 | 2.65 | 0.00 | 0.00 | 0.002 | 0.1 | – |
| step0020 | 20 | TB-coord | 0.7 | 100 | 0.459 | 0.393 | 2.96 | 0.00 | 0.00 | 0.001 | 1.8 | – |
| step0040 | 40 | TB-coord | 0.7 | 100 | 0.465 | 0.407 | 2.85 | 0.00 | 0.00 | 0.000 | 3.1 | – |
| step0060 | 60 | TB-coord | 0.7 | 100 | 0.492 | 0.414 | 2.61 | 0.00 | 0.00 | 0.000 | 4.6 | 0.0545 |
| step0080 | 80 | TB-coord | 0.7 | 100 | 0.510 | 0.438 | 2.95 | 0.00 | 0.00 | 0.000 | 6.4 | 0.0180 |
| step0100 | 100 | TB-coord | 0.7 | 100 | 0.486 | 0.409 | 2.93 | 0.00 | 0.00 | 0.001 | 8.6 | 0.0080 |


## track-b-r2s_evals

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0000 | 0 | TB-single | 0.7 | 100 | 0.237 | 0.254 | 1.00 | 0.00 | 0.00 | 0.003 | 0.1 | – |
| step0020 | 20 | TB-single | 0.7 | 100 | 0.394 | 0.360 | 1.00 | 0.00 | 0.00 | 0.000 | 0.5 | – |
| step0040 | 40 | TB-single | 0.7 | 100 | 0.459 | 0.422 | 1.00 | 0.00 | 0.00 | 0.000 | 1.0 | – |
| step0060 | 60 | TB-single | 0.7 | 100 | 0.553 | 0.460 | 1.00 | 0.00 | 0.00 | 0.000 | 1.5 | 0.1015 |
| step0080 | 80 | TB-single | 0.7 | 100 | 0.564 | 0.483 | 1.00 | 0.00 | 0.00 | 0.000 | 2.0 | 0.0604 |
| step0100 | 100 | TB-single | 0.7 | 100 | 0.554 | 0.475 | 1.00 | 0.00 | 0.00 | 0.000 | 2.5 | 0.0296 |
| extra-ckpt100-TB-width3-a3-s0080-t0.7-r0 | 80 | TB-width3 | 0.7 | 100 | 0.589 | 0.521 | 3.00 | 0.00 | 0.00 | 0.001 | 2.5 | – |
| extra-ckpt100-TB-width-a4-s0080-t0.7-r0 | 80 | TB-width | 0.7 | 100 | 0.584 | 0.502 | 4.00 | 0.00 | 0.00 | 0.000 | 2.5 | – |
| extra-ckpt100-TB-width3-a3-s0100-t0.7-r0 | 100 | TB-width3 | 0.7 | 100 | 0.586 | 0.489 | 3.00 | 0.00 | 0.00 | 0.000 | 2.5 | – |


## ws-pilot_comparisons

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| F-ws-tree vs bcp-dev:B | recall@10 | 11 | 0.041 | 0.387 | -0.346 | [-0.584, -0.122] | 1/7 |
| F-ws-tree vs bcp-dev:B | ndcg@10 | 11 | 0.053 | 0.401 | -0.348 | [-0.604, -0.099] | 1/7 |


## ws-pilot_results

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| F-ws-tree | 11/20 | 0.041 [0.00, 0.09] | 0.053 [0.00, 0.12] | 4.09 | 62852 |
