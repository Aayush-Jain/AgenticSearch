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
