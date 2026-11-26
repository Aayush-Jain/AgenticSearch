# track-b-r2c: Track B R2c - team-reward RL of a central Qwen3-4B coordinator + 3+1 searchers (TB-coord)

Status **done**. Track B arm `r2c` (rl), model `tb-r2c`, variant `TB-coord`. Evaluations on `opendev` / `ckpt100` (100 questions). Updated 2026-11-26T15:22:00+00:00. Generated from runs/track-b/r2c; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H2, H3, H5

**Rationale:** Architectural head-to-head against R2a (decentralised swarm with forking and messaging, which peaked at 0.5617 Recall@10 / 0.4799 nDCG@10 at step 80 on ckpt100). In R2c, Qwen3-4B-Instruct-2507 plays every role in D2-deep (TB-coord): a central coordinator decomposes the question into up to 3 search foci, dispatches one 4B searcher per focus, reads the top 5 fused Wikipedia passages against extracted clues, and optionally launches 1 follow-up 4B searcher (up to 4 searchers total, matching R2a's 4-agent budget). Every sampled token of both the coordinator and the searchers is trained jointly with GRPO on the same team reward (Recall@10 minus 0.1 x malformed share). r2c-warm first samples 500 filtered-pool questions x 4 attempts under TB-coord, keeps up to 600 top positive-reward episodes, and runs 1 SFT epoch; R2c then runs 100 GRPO steps with ckpt100 evaluations at steps 1, 20, 40, 60, 80, 100.

**Constraints:**
- Open data only (opentrain, opendev over wiki18-v1); no BrowseComp-Plus.
- Records hold qids and numbers only.
- Each GPU launch (r2c-warm + first 100-step R2c block) approved by the user (2026-11-25 19:42 IST).
- Warm starts are never redone or deleted; the box deletes only checkpoints the Air has verified.
- configs/trackb.yaml is frozen per arm.

**Deviations:**
- Runs on the same matched Google Colab NVIDIA A100-SXM4-80GB hardware as R0, R1, and R2a, with step-safe Google Drive checkpoint sync (ops/colab/vm/drive_sync.sh) and SID_VLLM_GPU_MEM_UTIL=0.60 (~49 GB vLLM / ~33 GB trainer). configs/trackb.yaml is unchanged.
- Paused cleanly at step 100 per user instruction (matching R2a's 100-step block), with all 6 evaluated checkpoints (0001, 0020, 0040, 0060, 0080, 0100) sha256-verified on the MacBook Air and backed up to Google Drive.

**Phases:**
- R2c warm start (r2c-warm) — `sid-train warmstart --arm r2c-warm`
- R2c RL, 100-step block (steps 1 -> 100) — `sid-train rl --arm r2c --max-steps 100`

## Warm start

- `r2c-warm`: tb-r2c@1 from step 0, sampled with TB-coord
- kept 600 of 1999 episodes on 331 questions (5941 conversations); reward 0.499 -> kept 0.802, forks kept 0.00; 1.69 GPU h

## Training steps (last 10 of 100)

| Step | Reward | Recall@10 | Forks | Messages | Malformed | Trained calls | Step s | GPU h |
|---|---|---|---|---|---|---|---|---|
| 91 | 0.656 | 0.656 | 0.00 | 0.00 | 0.002 | 461 | 638 | 7.6 |
| 92 | 0.727 | 0.727 | 0.00 | 0.00 | 0.000 | 272 | 391 | 7.7 |
| 93 | 0.797 | 0.797 | 0.00 | 0.00 | 0.000 | 122 | 230 | 7.8 |
| 94 | 0.640 | 0.641 | 0.00 | 0.00 | 0.006 | 204 | 259 | 7.9 |
| 95 | 0.692 | 0.693 | 0.00 | 0.00 | 0.004 | 272 | 392 | 8.0 |
| 96 | 0.791 | 0.792 | 0.00 | 0.00 | 0.007 | 340 | 459 | 8.1 |
| 97 | 0.687 | 0.688 | 0.00 | 0.00 | 0.005 | 342 | 471 | 8.2 |
| 98 | 0.552 | 0.552 | 0.00 | 0.00 | 0.002 | 197 | 306 | 8.3 |
| 99 | 0.546 | 0.547 | 0.00 | 0.00 | 0.004 | 268 | 296 | 8.4 |
| 100 | 0.549 | 0.549 | 0.00 | 0.00 | 0.002 | 465 | 575 | 8.6 |

## Evaluations

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0001 | 1 | TB-coord | 0.7 | 100 | 0.314 | 0.306 | 2.65 | 0.00 | 0.00 | 0.002 | 0.1 | – |
| step0020 | 20 | TB-coord | 0.7 | 100 | 0.459 | 0.393 | 2.96 | 0.00 | 0.00 | 0.001 | 1.8 | – |
| step0040 | 40 | TB-coord | 0.7 | 100 | 0.465 | 0.407 | 2.85 | 0.00 | 0.00 | 0.000 | 3.1 | – |
| step0060 | 60 | TB-coord | 0.7 | 100 | 0.492 | 0.414 | 2.61 | 0.00 | 0.00 | 0.000 | 4.6 | 0.0545 |
| step0080 | 80 | TB-coord | 0.7 | 100 | 0.510 | 0.438 | 2.95 | 0.00 | 0.00 | 0.000 | 6.4 | 0.0180 |
| step0100 | 100 | TB-coord | 0.7 | 100 | 0.486 | 0.409 | 2.93 | 0.00 | 0.00 | 0.001 | 8.6 | 0.0080 |

One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas.

## Operations

- Last step 100; finished True; skipped steps 1
- GPU hours: 8.57 (with warm start 10.26)
- Checkpoints on the box: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]; verified on the Air: [0, 1, 20, 40, 60, 80, 100]

## Verdict

Team-reward GRPO significantly improves the central-coordinator architecture over its strong untrained starting point (tb-r2c@80 reaches 0.5100 Recall@10 / 0.4379 nDCG@10 on ckpt100 vs R0 TB-coord's 0.4225 / 0.3631: +0.0875 Recall@10, 95% CI [+0.0308, +0.1483], 29 wins / 12 losses), but decentralised spawning + messaging (R2a) achieves a higher peak at matched step and matched GPU hours: tb-r2a@80 (6.50 RL GPU h) beats tb-r2c@80 (6.41 RL GPU h) by +0.0517 Recall@10 (95% CI [+0.0092, +0.0942], 17 wins / 5 losses) and +0.0420 nDCG@10 ([-0.0012, +0.0838], 41 wins / 24 losses), while R2c is 2.9x more token-efficient (20.5k vs 58.6k tokens/query). Both arms peak at step 80 and dip to ~0.485 at step 100 under policy entropy compression.
- Warm start (r2c-warm, 1.69 GPU h): sampled 1,999 scored TB-coord episodes (mean reward 0.4989), kept the maximum 600 positive-reward episodes across 331 questions (mean reward 0.8016, 5,941 coordinator + searcher conversations), and ran 1 SFT epoch -> tb-r2c@1. Joint SFT across non-tool JSON coordinator prompts and tool-calling searcher prompts caused initial role interference on ckpt100 (step 1: 0.3142 Recall@10 / 0.3056 nDCG@10 vs R0 TB-coord 0.4225 / 0.3631).
- GRPO recovery and monotonic climb through step 80 (ckpt100, n=100, T=0.7, 0 infra failures): step 1 0.3142 / 0.3056 -> step 20 0.4592 / 0.3932 -> step 40 0.4650 / 0.4075 -> step 60 0.4925 / 0.4143 -> step 80 peak 0.5100 / 0.4379 (6.41 RL GPU h) -> step 100 0.4858 / 0.4093 (8.62 RL GPU h). Malformed tool-call rate dropped to 0.0000-0.0006 across evaluated steps.
- RL learns targeted two-wave follow-up rather than wide first-wave fan-out: on ckpt100, R2c's follow-up searcher rate rose from 70.0% (R0) and 73.0% (step 1) to 97.0% at step 80 while keeping total searchers at 2.95 per question (~1.98 first-wave + 0.97 follow-up) and cutting mean tokens from 24.1k (R0) to 20.5k (step 80), driving MuSiQue Recall@10 from 0.2500 (R0/step 40) up to 0.3182 (step 80).
- Head-to-head R2a@80 vs R2c@80 on ckpt100 (matched step 80 and matched ~6.45 RL GPU h): decentralised R2a@80 (0.5617 / 0.4799, 3.79 agents, 58.6k tokens) leads central-coordinator R2c@80 (0.5100 / 0.4379, 2.95 agents, 20.5k tokens) by +0.0517 Recall@10 ([+0.0092, +0.0942], 17 wins / 5 losses). Per source: 2Wiki +0.0741 ([+0.0185, +0.1389], 5/0), HotpotQA +0.0862 ([+0.0000, +0.1724], 6/1), MuSiQue +0.0152 ([-0.0511, +0.0852], 6/4).
- At step 100 both arms converge to an exact tie (R2a@100 0.4842 vs R2c@100 0.4858, diff -0.0017 [-0.0667, +0.0633], 21/20) as policy entropy narrows after step 80, making step 80 the clear matched checkpoint for both tb-r2a@80 and tb-r2c@80 in R3's 3-sample dev500 evaluation.
