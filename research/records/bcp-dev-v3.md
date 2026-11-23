# bcp-dev-v3: D1 and D2 with the coord-v3 coordinator on dev queries 6-10

Status **done** (legacy). Dataset `bcp`, slice `dev:6-10` (5 queries). Updated 2026-11-22T15:32:41+00:00. Generated from runs/bcp-dev-v3; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H2

**Rationale:** Validation of the revised coordinator prompts (coord-v3) before the planned 100-query run; compared with bcp-dev's B on the same 5 queries.

**Constraints:**
- BrowseComp-Plus is evaluation-only.

**Deviations:**
- The D1/D2 settings recorded here no longer match the current variant registry, so it cannot be resumed as-is.

**Phases:**
- D1 and D2: D1, D2 — `EXPERIMENT=bcp-dev-v3 SLICE=dev:6-10 VARIANTS=D1,D2 make bench-start (1 slot)`

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|
| D1 | – | – | qwen3-4b-instruct-2507 | 1 | 3 | 1800.0 | 997a0ba |
| D2 | – | – | qwen3-4b-instruct-2507 | 1 | 3 | 1800.0 | 997a0ba |

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| D1 | 5/5 | 0.633 [0.30, 0.88] | 0.670 [0.33, 0.88] | 2.20 | 1447660 |
| D2 | 5/5 | 0.333 [0.00, 0.73] | 0.238 [0.00, 0.52] | 2.40 | 1725485 |

## Paired comparisons (bootstrap 95% CI, 10k resamples)

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| D2 vs D1 | recall@10 | 5 | 0.333 | 0.633 | -0.300 | [-0.600, +0.000] | 0/2 |
| D2 vs D1 | ndcg@10 | 5 | 0.238 | 0.670 | -0.433 | [-0.781, -0.084] | 0/4 |
| D1 vs bcp-dev:B | recall@10 | 5 | 0.633 | 0.503 | +0.131 | [-0.053, +0.400] | 2/1 |
| D1 vs bcp-dev:B | ndcg@10 | 5 | 0.670 | 0.515 | +0.155 | [-0.098, +0.517] | 3/2 |
| D2 vs bcp-dev:B | recall@10 | 5 | 0.333 | 0.503 | -0.169 | [-0.475, +0.033] | 1/3 |
| D2 vs bcp-dev:B | ndcg@10 | 5 | 0.238 | 0.515 | -0.277 | [-0.601, -0.004] | 1/4 |

On 20 queries, differences under 0.1 are read as ties.

## Operations

- First / last finished query: 2026-11-20T08:28:49+00:00 / 2026-11-20T10:57:08+00:00
- Wall hours: 2.47; summed query hours: 4.85
- Log counts: {'errors': 0, 'batch_failures': 0, 'batch_retries': 0, 'service_restarts': 0}
- Launcher: {'state': 'done', 'batch_limit': 5, 'total': 5, 'variants': 'D1,D2', 'pid': 78951, 'updated': '2026-11-20 16:27:09'}

## Verdict

D1 0.633 vs D2 0.333 Recall@10 on 5 queries (5 queries: sanity check, not evidence). D2, whose assessor sees only 1,200 characters per document, scored below D1; this motivated D2-deep (deep reading of the fused documents before choosing the follow-up).
