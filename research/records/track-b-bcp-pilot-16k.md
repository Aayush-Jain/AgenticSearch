# track-b-bcp-pilot-16k: Track B -> BrowseComp-Plus transfer check: tb-r2a@80 swarm on the 20-query Track A pilot slice

Status **done**. Dataset `bcp`, slice `pilot` (20 queries). Updated 2026-11-25T13:58:43+00:00. Generated from runs/track-b-bcp-pilot-16k; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H4, H5

**Rationale:** Out-of-distribution transfer check requested after R2a reached its peak on open Wikipedia multi-hop QA at step 80 (tb-r2a@80: 0.5617 Recall@10 / 0.4799 nDCG@10 on ckpt100). Evaluates the trained Qwen3-4B rank-32 LoRA swarm (tb-r2a@80) zero-shot on the exact 20 BrowseComp-Plus pilot queries used in Track A (pilot-d, pilot-d4, ws-pilot), under both the frozen 5-turn/8k Track B passage profile (qwen4b-tb) and a 15-turn/16k full-document BCP profile (qwen4b-tb-bcp), and compares directly against the recorded Track A rows without re-running T-Search.

**Constraints:**
- BrowseComp-Plus is evaluation-only; decrypted queries and documents stay out of git and out of Google Drive.
- Explicit user approval granted (2026-11-25 18:54 IST) to evaluate bcp pilot (20 queries) on the ephemeral Colab A100-80GB VM; Drive sync stays off and data/bcp + data/eval/bcp are wiped from the VM SSD after scoring.
- Records hold query IDs and numbers only.

**Deviations:**
- User explicitly approved running the 20-query bcp pilot evaluation on the Google Colab A100-80GB VM (overriding the default no-BCP-on-Colab rule in AGENTS.md), with Google Drive sync disabled and ephemeral BCP files wiped immediately after scoring.

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|
| TB-swarm | – | – | – | 128 | 4 | – | 997a0ba |

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|
| TB-swarm | 20/20 | 0.017 [0.00, 0.04] | 0.021 [0.00, 0.05] | 2.80 | 144024 |

## Paired comparisons (bootstrap 95% CI, 10k resamples)

| Comparison | Metric | n | Mean A | Mean B | Diff | 95% CI | W/L |
|---|---|---|---|---|---|---|---|
| track-b-bcp-pilot-16k:TB-swarm vs track-b-bcp-pilot-5t:TB-swarm | recall@10 | 20 | 0.017 | 0.042 | -0.026 | [-0.063, +0.008] | 2/5 |
| track-b-bcp-pilot-16k:TB-swarm vs track-b-bcp-pilot-5t:TB-swarm | ndcg@10 | 20 | 0.021 | 0.029 | -0.008 | [-0.039, +0.024] | 2/5 |
| TB-swarm vs bcp-dev:A | recall@10 | 20 | 0.017 | 0.006 | +0.011 | [+0.000, +0.033] | 1/0 |
| TB-swarm vs bcp-dev:A | ndcg@10 | 20 | 0.021 | 0.012 | +0.009 | [-0.013, +0.040] | 1/1 |
| TB-swarm vs ws-pilot:F-ws-tree | recall@10 | 11 | 0.000 | 0.041 | -0.041 | [-0.087, +0.000] | 0/3 |
| TB-swarm vs ws-pilot:F-ws-tree | ndcg@10 | 11 | 0.000 | 0.053 | -0.053 | [-0.123, +0.000] | 0/3 |
| TB-swarm vs pilot-d:B | recall@10 | 20 | 0.017 | 0.406 | -0.389 | [-0.562, -0.216] | 0/11 |
| TB-swarm vs pilot-d:B | ndcg@10 | 20 | 0.021 | 0.425 | -0.405 | [-0.586, -0.224] | 0/11 |
| TB-swarm vs pilot-d4:C | recall@10 | 20 | 0.017 | 0.508 | -0.491 | [-0.661, -0.314] | 0/14 |
| TB-swarm vs pilot-d4:C | ndcg@10 | 20 | 0.021 | 0.491 | -0.470 | [-0.637, -0.301] | 0/14 |
| TB-swarm vs pilot-d4:D1 | recall@10 | 20 | 0.017 | 0.544 | -0.527 | [-0.704, -0.345] | 0/14 |
| TB-swarm vs pilot-d4:D1 | ndcg@10 | 20 | 0.021 | 0.533 | -0.512 | [-0.682, -0.339] | 0/14 |
| TB-swarm vs pilot-d4:D2-deep | recall@10 | 20 | 0.017 | 0.557 | -0.541 | [-0.716, -0.359] | 0/15 |
| TB-swarm vs pilot-d4:D2-deep | ndcg@10 | 20 | 0.021 | 0.558 | -0.537 | [-0.712, -0.358] | 0/15 |

On 20 queries, differences under 0.1 are read as ties.

## Operations

- First / last finished query: 2026-11-25T13:55:51+00:00 / 2026-11-25T13:58:41+00:00
- Wall hours: 0.05; summed query hours: 0.22
- Log counts: –
- Launcher: –

## Verdict

Swarm coordination mechanics transfer zero-shot to BrowseComp-Plus, but 4B Wikipedia passage RL does not transfer deep web retrieval quality. Under the as-trained 5-turn/8k profile (track-b-bcp-pilot-5t), tb-r2a@80 completes 20/20 queries cleanly with 3.25 agents, 2.25 forks and 0.80 messages per query (66.7k tokens), scoring 0.042 Recall@10 / 0.029 nDCG@10: above raw BM25 A (0.006) and tied with WideSeek-R1-4B (0.041 on 11/20), but far below 1x T-Search B (0.406 at 529k tokens) and 4+1 D2-deep (0.557 at 2.42M tokens). Lifting the cap to 15 turns and 16k context without retraining (track-b-bcp-pilot-16k) doubles search calls (16.25 vs 9.15) and tokens (144.0k) without improving trajectory recall (0.080 vs 0.082), dropping Recall@10 to 0.017.
- As-trained 5-turn/8k swarm (track-b-bcp-pilot-5t, 20/20 ok, 0 invalid IDs): Recall@10 0.042 [0.015, 0.075], nDCG@10 0.029 [0.011, 0.050], Gold Recall@10 0.050, Trajectory Recall 0.082, 6/20 non-zero queries (qids 464, 587, 814, 898, 971, 1217; on qid 898 it reaches 0.200 where both B and D2-deep score 0.000).
- Self-organised swarm behaviour transferred out-of-distribution: tb-r2a@80 spawned 4 agents on 15/20 queries (mean 3.25 agents, 2.25 forks, 0.80 messages sent at 88.9% delivery, 66.7k tokens/query, 28s median latency), whereas on long BCP web pages 40/65 agents (61.5%) hit the 8,192-token context limit early.
- 15-turn/16k BCP profile without retraining (track-b-bcp-pilot-16k, 20/20 ok, 0 invalid IDs): Recall@10 0.017 [0.000, 0.044], nDCG@10 0.021 [0.000, 0.055], Trajectory Recall 0.080, 2/20 non-zero queries (qids 464, 1095). Context-limit terminations fell from 61.5% to 25.0% (14/56 agents) and searches rose from 9.15 to 16.25 per query (144.0k tokens), but trajectory recall stayed flat at ~0.08 and extra uncalibrated turns diluted final reports (16k vs 5t: -0.026 Recall@10 [-0.063, +0.008], 2 wins / 5 losses).
- Against Track A on the identical 20 pilot queries: tb-r2a@80 (5t, 0.042) beats BM25 A (0.006, 6 wins / 1 loss) and matches WideSeek-R1-4B F-ws-tree (0.041 on 11/20 queries at 62.9k tokens), confirming both 4B RL subagent models hit the same ~0.04 ceiling on BCP.
- Against 35B MoE T-Search rows (pilot-d / pilot-d4): 5t trails 1x T-Search B by -0.363 Recall@10 ([-0.543, -0.189], 1 win / 11 losses; 66.7k vs 528.7k tokens), C4 by -0.465 (1/14; vs 2.30M tokens), D1 by -0.502 (1/14; vs 1.97M tokens), and D2-deep by -0.515 (1/15; vs 2.42M tokens). The bottleneck is candidate discovery: non-thinking Qwen3-4B uncovers gold BCP documents in only 8.2% of team trajectories vs 43.0% for 1x T-Search and 69.1% for C4.
