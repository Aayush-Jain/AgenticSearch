# pilot-d: D2-deep vs D1 (3+1 agents), with B, C and C-matched on the same serving config

Status **done**. Dataset `bcp`, slice `pilot` (20 queries). Updated 2026-11-22T15:32:41+00:00. Generated from runs/pilot-d; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H1, H2

**Rationale:** Directional test of the central-coordinator design before spending on more runs. D2-deep keeps D1's decomposition (Qwen3-4B plans up to 3 foci, one T-Search agent each, RRF), then the coordinator splits the question into clues, reads the top 5 fused documents in 1,000-word chunks, and launches at most one follow-up agent. Phase 2 runs the controls (one agent B; three independent agents C; C cut to D1's agent count, C-matched) on the same queries, serving config and deadline, so every comparison is paired and fair.

**Constraints:**
- BrowseComp-Plus is evaluation-only; decrypted queries stay out of git and out of any tuning prompts.
- B/C/D harness unchanged (t-search-harness@997a0ba); variants from configs/variants.yaml.
- Records hold query IDs and numbers only.

**Deviations:**
- Deadline 5400 s and 3 slots; bcp-dev used 1800 s and 1 slot.
- D2-deep reuses D1's first wave on the same query, so it uses up to 4 agents against C's 3 (unequal compute).
- serving.json was captured on 2026-11-22 at 09:03 from the llama-server processes that served both phases (started 2026-11-21 14:26).

**Phases:**
- phase 1: D1 vs D2-deep: D1, D2-deep — `EXPERIMENT=pilot-d SLICE=pilot VARIANTS=D1,D2-deep BATCH=5 MAX_AGENTS=3 DEADLINE_S=5400 CONCURRENCY=1 make bench-start`
- phase 2: controls: B, C, C-matched — `queued by ops/stage1_queue.sh (ops/queues/track-a.queue) - EXPERIMENT=pilot-d SLICE=pilot VARIANTS=B,C,C-matched BATCH=5 MAX_AGENTS=3 DEADLINE_S=5400`

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|
| B | t-tech/T-Search-GGUF | Q5_K_M | – | 3 | 3 | 5400.0 | 997a0ba |
| C | t-tech/T-Search-GGUF | Q5_K_M | – | 3 | 3 | 5400.0 | 997a0ba |
| C-matched | t-tech/T-Search-GGUF | Q5_K_M | – | 3 | 3 | 5400.0 | 997a0ba |
| D1 | t-tech/T-Search-GGUF | Q5_K_M | qwen3-4b-instruct-2507 | 3 | 3 | 5400.0 | 997a0ba |
| D2-deep | t-tech/T-Search-GGUF | Q5_K_M | qwen3-4b-instruct-2507 | 3 | 3 | 5400.0 | 997a0ba |

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| B | 20/20 | 0.406 [0.23, 0.59] | 0.425 [0.24, 0.61] | 1.00 | 528655 |
| C | 20/20 | 0.493 [0.31, 0.68] | 0.452 [0.27, 0.63] | 3.00 | 1704058 |
| C-matched | 20/20 | 0.493 [0.31, 0.68] | 0.434 [0.26, 0.61] | 2.95 | 1671900 |
| D1 | 20/20 | 0.511 [0.31, 0.70] | 0.470 [0.28, 0.66] | 2.95 | 1674713 |
| D2-deep | 20/20 | 0.532 [0.33, 0.73] | 0.509 [0.31, 0.70] | 3.85 | 2118903 |

## Paired comparisons (bootstrap 95% CI, 10k resamples)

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

On 20 queries, differences under 0.1 are read as ties.

## Deep reading

| Variant | Queries | Clues | Chunks read | Unsupported share | Read failures |
|---|---|---|---|---|---|
| D2-deep | 20 | 7.4 | 18.7 | 0.05 | 0 |

## Operations

- First / last finished query: 2026-11-21T09:23:06+00:00 / 2026-11-21T20:26:40+00:00
- Wall hours: 11.06; summed query hours: 27.21
- Log counts: {'errors': 0, 'batch_failures': 0, 'batch_retries': 0, 'service_restarts': 0}
- Launcher: {'state': 'done', 'batch_limit': 20, 'total': 20, 'variants': 'B,C,C-matched', 'pid': 23729, 'updated': '2026-11-22 01:56:42'}

## Verdict

Several agents beat one, but coordination does not yet beat independent agents. D2-deep beats B by 0.126 Recall@10 (95% CI [+0.022, +0.259], 8 wins / 1 loss). D2-deep vs C and C-matched (+0.039) and D1 vs C-matched (+0.018) are ties under the decision rule. So H2 is a yes against one agent only, and H1 is not supported at 3 agents on 20 queries. On both metrics the order is B < C <= D1 < D2-deep, but the steps from C upward are within noise.
- Recall@10 / nDCG@10 (20/20 each, no failures): B 0.406 / 0.425, C 0.493 / 0.452, C-matched 0.493 / 0.434, D1 0.511 / 0.470, D2-deep 0.532 / 0.509. Queries with zero recall: B 9, C 8, D1 6, D2-deep 6.
- D2-deep vs D1 (phase 1) is a tie: Recall@10 +0.022 ([-0.008, +0.069], 2/1); nDCG@10 +0.039 ([-0.001, +0.092], 6/2). Per query, the follow-up changed Recall@10 on 3 queries (2 up, 1 down) and only reordered gold already in the top 10 on 5 more. Deep reading mostly improves ranking, not coverage.
- nDCG@10 gaps are larger than the Recall@10 gaps: D2-deep vs C-matched +0.074 ([-0.035, +0.191], 10/3), vs C +0.057 (9/4), vs B +0.083 (9/4).
- C vs B: +0.087 Recall@10 ([-0.008, +0.210], 6/2), borderline. C-matched equals C on Recall@10 because D1 used 3 agents on 19 of 20 queries; it drops one agent on one query only.
- Cost per query: B 1 agent / 0.53M tokens, C 3 / 1.70M, D1 2.95 / 1.67M, D2-deep 3.85 / 2.12M. Recall@10 per 1M tokens: B 0.77, C 0.29, D1 0.31, D2-deep 0.25. D2-deep adds about 324 s per query to D1's 904 s; it launched a follow-up on 18/20 queries and read 7.4 clues, 18.7 chunks and 5 documents per query (5% of clues unsupported, no read failures).
- Run-to-run noise: this B rerun scores 0.062 below bcp-dev's B on the same queries ([-0.227, +0.096], 5/6; bcp-dev used 1 slot and an 1800 s deadline). Single-run gaps under about 0.06 are not meaningful here.
- Next: pilot-d4 tests width (4+1). Equal-agent controls (C4, C5) and more dev queries are needed before any claim that coordination beats independent agents.
