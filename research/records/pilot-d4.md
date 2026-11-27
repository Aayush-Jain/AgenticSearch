# pilot-d4: Width - D1 vs D2-deep with 4+1 agents

Status **done**. Dataset `bcp`, slice `pilot` (20 queries). Updated 2026-11-22T15:32:41+00:00. Generated from runs/pilot-d4; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H2

**Rationale:** Does one more first-wave agent help the central-coordinator design? Same as pilot-d phase 1 but with up to 4 first-wave agents, plus D2-deep's optional follow-up (up to 5 T-Search agents). A new experiment because D2-deep's reuse_wave reads D1 rows from its own experiment.

**Constraints:**
- BrowseComp-Plus is evaluation-only; decrypted queries stay out of git and out of any tuning prompts.
- B/C/D harness unchanged (t-search-harness@997a0ba); variants from configs/variants.yaml.
- Records hold query IDs and numbers only.

**Deviations:**
- With 3 slots the 4th first-wave agent waits for a free slot; wall time rises, the quality budget does not change.
- Phase 1 has no equal-agent C; its comparison with pilot-d's C (3 agents) is unequal compute. Phase 2 adds the controls.
- Phase 2 runs C with 4 independent raw-question agents (C4), because the experiment pins max_agents=4; a C5 launch was refused at 09:05 before any query ran. There are no B rows in this experiment, so every C worker is a fresh rollout (in pilot-d, w0 was B's rollout). C4 is an exact equal-agent control for D1 (C-matched). For D2-deep (4.65 agents on average) it is about 0.65 agents short; an exact C5 needs a new experiment with D1, D2-deep and C at max_agents=5.
- serving.json was captured on 2026-11-22 at 09:03 from the llama-server processes that served every phase (started 2026-11-21 14:26).

**Phases:**
- D1 vs D2-deep, 4+1: D1, D2-deep — `queued by ops/stage1_queue.sh (ops/queues/track-a.queue) - EXPERIMENT=pilot-d4 SLICE=pilot VARIANTS=D1,D2-deep BATCH=5 MAX_AGENTS=4 DEADLINE_S=5400 CONCURRENCY=1`
- phase 2: equal-agent controls (C4, C-matched): C, C-matched — `queued by ops/stage1_queue.sh (ops/queues/track-a-controls.queue) - EXPERIMENT=pilot-d4 SLICE=pilot VARIANTS=C,C-matched BATCH=5 MAX_AGENTS=4 DEADLINE_S=5400`

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|
| C | t-tech/T-Search-GGUF | Q5_K_M | – | 3 | 4 | 5400.0 | 997a0ba |
| C-matched | t-tech/T-Search-GGUF | Q5_K_M | – | 3 | 4 | 5400.0 | 997a0ba |
| D1 | t-tech/T-Search-GGUF | Q5_K_M | qwen3-4b-instruct-2507 | 3 | 4 | 5400.0 | 997a0ba |
| D2-deep | t-tech/T-Search-GGUF | Q5_K_M | qwen3-4b-instruct-2507 | 3 | 4 | 5400.0 | 997a0ba |

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| C | 20/20 | 0.508 [0.33, 0.68] | 0.491 [0.32, 0.66] | 4.00 | 2299966 |
| C-matched | 20/20 | 0.498 [0.32, 0.67] | 0.485 [0.31, 0.66] | 3.70 | 2056770 |
| D1 | 20/20 | 0.544 [0.36, 0.72] | 0.533 [0.35, 0.71] | 3.70 | 1970853 |
| D2-deep | 20/20 | 0.557 [0.37, 0.74] | 0.558 [0.37, 0.74] | 4.65 | 2388724 |

## Paired comparisons (bootstrap 95% CI, 10k resamples)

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

On 20 queries, differences under 0.1 are read as ties.

## Deep reading

| Variant | Queries | Clues | Chunks read | Unsupported share | Read failures |
|---|---|---|---|---|---|
| D2-deep | 20 | 7.4 | 16.6 | 0.09 | 0 |

## Operations

- First / last finished query: 2026-11-21T21:01:58+00:00 / 2026-11-22T09:45:39+00:00
- Wall hours: 12.73; summed query hours: 34.68
- Log counts: {'errors': 0, 'batch_failures': 1, 'batch_retries': 1, 'service_restarts': 0}
- Launcher: {'state': 'done', 'batch_limit': 20, 'total': 20, 'variants': 'C,C-matched', 'pid': 87728, 'updated': '2026-11-22 15:15:41'}

## Verdict

Width does not help on 20 queries, and at equal agent counts coordination ties independent agents. D2-deep with 4+1 agents ties 3+1 (Recall@10 +0.025), and D1 with 4 agents ties D1 with 3 (+0.034), at 13-18% more tokens. With equal agents, D1 vs C-matched is +0.046 Recall@10 and D2-deep vs C4 is +0.050. Both lead, but both are under the 0.1 margin with CIs including zero. Deep reading gives a small, consistent ranking gain over D1 (nDCG@10 +0.025, CI excluding zero).
- Phase 2 controls (20/20 each, no failures): C4 0.508 / 0.491 Recall@10 / nDCG@10 (4 agents, 2.30M tokens per query); C-matched 0.498 / 0.485 (3.70 agents, 2.06M tokens). D1 at the same agent counts reaches 0.544 / 0.533 with slightly fewer tokens (1.97M).
- At equal agents, D1 vs C-matched: Recall@10 +0.046 ([-0.037, +0.155], 5 wins / 3 losses); nDCG@10 +0.047 ([-0.020, +0.146], 7/7). D2-deep vs C4 (4.65 vs 4 agents): Recall@10 +0.050 ([-0.048, +0.177], 5/2); nDCG@10 +0.067 ([-0.016, +0.186], 9/3). D2-deep's earlier nDCG@10 lead over pilot-d's 3-agent C (+0.106, CI excluding zero) shrinks to +0.067 against C4, and its CI now includes zero. Part of that lead came from agent count.
- More independent agents saturate: C4 vs pilot-d's C3 is +0.015 Recall@10 ([-0.011, +0.050]). Across both pilots the coordinated variants lead their equal-agent controls by 0.02-0.05 Recall@10 and 0.05-0.07 nDCG@10, consistently in direction but each within noise on 20 queries. More queries are needed to resolve gaps this size.
- C4 wall time was about 2,000 s per query (4 fresh agents, 2 queries in flight on 3 slots).
- Recall@10 / nDCG@10 (20/20 each, no failures): D1 0.544 / 0.533 (3.70 agents, 1.97M tokens per query); D2-deep 0.557 / 0.558 (4.65 agents, 2.39M tokens). Queries with zero recall: D1 6, D2-deep 5.
- D2-deep vs D1: Recall@10 +0.013 ([+0.000, +0.034], 2 wins / 0 losses); nDCG@10 +0.025 ([+0.005, +0.050], 7/1). The follow-up raised Recall@10 on 2 queries and only reordered gold on 6 more. It ran on 19/20 queries; reading covered 7.4 clues and 16.6 chunks per query, with 9% of clues unsupported and no read failures.
- Width vs pilot-d (3 agents): D1 +0.034 Recall@10 ([-0.046, +0.131], 3/3); D2-deep +0.025 ([-0.053, +0.134], 4/4). Both are ties with even win/loss counts. The planner used 4 foci on 15/20 queries, 3 on 4 and 2 on 1.
- Against pilot-d's controls, at unequal agent counts (4.65 vs 1 or 3): vs B, Recall@10 +0.152 ([+0.037, +0.292], 8/0); vs C, +0.065 ([-0.028, +0.188], 6/2), a tie on recall. On nDCG@10 it beats C by +0.106 ([+0.006, +0.234], 10/3) and C-matched by +0.123 ([+0.021, +0.253], 11/3). An equal-agent C5 is needed before reading the nDCG gap as a coordination effect.
- Wall time with 3 slots: D1 990 s per query (904 s at 3 agents); D2-deep adds 270 s.
