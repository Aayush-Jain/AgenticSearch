# ws-pilot: WideSeek-R1-4B native lead/subagent team (negative result)

Status **stopped** (legacy). Dataset `bcp`, slice `pilot` (20 queries). Updated 2026-11-22T15:32:41+00:00. Generated from runs/ws-pilot; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H4

**Rationale:** Can an open model already trained for wide multi-agent search (WideSeek-R1-4B) act as the swarm out of the box? It runs in its native protocol: the lead only delegates, up to 10 subagents per call and 10 lead turns.

**Constraints:**
- BrowseComp-Plus is evaluation-only.

**Phases:**
- F-ws-tree: F-ws-tree — `EXPERIMENT=ws-pilot SLICE=pilot VARIANTS=F-ws-tree`

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|
| F-ws-tree | WideSeek-R1/WideSeek-R1-4b | Q8_0 | – | 10 | 101 | – | 997a0ba |

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| F-ws-tree | 11/20 | 0.041 [0.00, 0.09] | 0.053 [0.00, 0.12] | 4.09 | 62852 |

## Paired comparisons (bootstrap 95% CI, 10k resamples)

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| F-ws-tree vs bcp-dev:B | recall@10 | 11 | 0.041 | 0.387 | -0.346 | [-0.584, -0.122] | 1/7 |
| F-ws-tree vs bcp-dev:B | ndcg@10 | 11 | 0.053 | 0.401 | -0.348 | [-0.604, -0.099] | 1/7 |

On 20 queries, differences under 0.1 are read as ties.

## Operations

- First / last finished query: 2026-11-21T07:47:14+00:00 / 2026-11-21T08:32:13+00:00
- Wall hours: 0.75; summed query hours: 0.81
- Log counts: {'errors': 0, 'batch_failures': 0, 'batch_retries': 0, 'service_restarts': 0}
- Launcher: –

## Verdict

Team Recall@10 about 0.04 on the finished queries: far below one T-Search agent. Documented negative; not rerun. Together with the prompt-only F runs (no model spawns), it motivates training the swarm (H5).
