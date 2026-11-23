# bcp-dev: Stage 1 dev ladder - A, B, C, C-matched, D1, D2 (C and D on the first 5 queries only)

Status **stopped** (legacy). Dataset `bcp`, slice `dev:20` (20 queries). Updated 2026-11-22T15:32:41+00:00. Generated from runs/bcp-dev; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H1, H2

**Rationale:** First pass of the variant ladder on the 20-query dev slice. B ran on all 20 queries; C, C-matched, D1 and D2 ran on the first 5 before the plan moved to coordinator fixes and pilot-d.

**Constraints:**
- BrowseComp-Plus is evaluation-only.
- B/C/D harness t-search-harness@997a0ba.

**Deviations:**
- 1 slot and an 1800 s deadline; C's query 763 took 2083 s, so C had less room than pilot-d's variants.
- Cannot be resumed under the current stack (models lock grew; 1 vs 3 slots).

**Phases:**
- ladder: A, B, C, C-matched, D1, D2 — `EXPERIMENT=bcp-dev SLICE=dev:20 (1 slot, deadline 1800)`

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|
| A | – | – | – | – | – | – | – |
| B | – | – | – | 1 | 3 | 1800.0 | 997a0ba |
| C | – | – | – | 1 | 3 | 1800.0 | 997a0ba |
| C-matched | – | – | – | 1 | 3 | 1800.0 | 997a0ba |
| D1 | – | – | qwen3-4b-instruct-2507 | 1 | 3 | 1800.0 | 997a0ba |
| D2 | – | – | qwen3-4b-instruct-2507 | 1 | 3 | 1800.0 | 997a0ba |

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| A | 20/20 | 0.006 [0.00, 0.02] | 0.012 [0.00, 0.04] | – | – |
| B | 20/20 | 0.468 [0.29, 0.64] | 0.503 [0.32, 0.68] | 1.00 | 576201 |
| C | 5/20 | 0.549 [0.26, 0.81] | 0.499 [0.19, 0.81] | 3.00 | 1602266 |
| C-matched | 5/20 | 0.549 [0.26, 0.81] | 0.499 [0.19, 0.81] | 3.00 | 1602266 |
| D1 | 5/20 | 0.492 [0.11, 0.87] | 0.467 [0.08, 0.85] | 3.00 | 1424922 |
| D2 | 5/20 | 0.692 [0.31, 0.98] | 0.666 [0.28, 0.98] | 2.80 | 1228442 |

## Paired comparisons (bootstrap 95% CI, 10k resamples)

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

On 20 queries, differences under 0.1 are read as ties.

## Operations

- First / last finished query: – / –
- Wall hours: –; summed query hours: 14.47
- Log counts: –
- Launcher: –

## Verdict

Baseline only. B Recall@10 0.468 on 20 queries. On the first 5 queries: A 0.000, B 0.349, C 0.549, D1 0.492, D2 0.692 (5 queries: sanity check, not evidence).
- B on 20 queries is the reference single-agent number for pilot-d (B is rerun there on 3 slots as a noise check).
