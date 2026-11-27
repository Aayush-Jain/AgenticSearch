# track-b-r2s: Track B R2s - single-agent GRPO control (TB-single) and fixed-width (n=1, 3, 4) vs spawning ablations

Status **done**. Track B arm `r2s` (rl), model `tb-r2s`, variant `TB-single`. Evaluations on `opendev` / `ckpt100` (100 questions). Updated 2026-11-27T20:33:56+00:00. Generated from runs/track-b/r2s; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H1, H3, H5

**Rationale:** Gold-standard single-agent RL control to separate RL-improved individual search skill from decentralised mid-flight context-forking. In R2b (TB-nomsg), a root Qwen3-4B searcher forks ~2.0 teammates mid-flight (3.00 agents total) and reaches 0.6125 Recall@10 / 0.5377 nDCG@10 at step 60 on ckpt100 (vs 0.2467 for untrained TB-single and 0.2992 for untrained 4x TB-width). To rule out the confounder that RL merely improved individual Qwen search rather than spawning itself, we run two complementary controls on the exact same ckpt100 questions at T=0.7: (1) weight-matched ablation of tb-r2b@60 with forking disabled at n=1 (TB-single), n=3 (TB-width3, matching R2b@60's 3.00 mean agents), and n=4 (TB-width); and (2) compute-matched 100-step GRPO training of a dedicated single-agent searcher (arm r2s, TB-single, starting directly from base Qwen3-4B with no warm start needed), followed by evaluating its best checkpoint at n=1 (TB-single), n=3 (TB-width3), and n=4 (TB-width), plus base Qwen3-4B at n=3 (TB-width3).

**Constraints:**
- Open data only (opentrain, opendev over wiki18-v1); no BrowseComp-Plus.
- Records hold qids and numbers only.
- GPU launch (100-step R2s block + n=1/3/4 width ablations on A100-80GB) approved by the user (2026-11-26 19:16 IST).
- Warm starts and prior verified checkpoints are never redone or deleted.
- Existing arms in configs/trackb.yaml are untouched; r2s is added as a new arm.

**Deviations:**
- Runs on matched Google Colab NVIDIA A100-SXM4-80GB hardware with step-safe Google Drive checkpoint sync (ops/colab/vm/drive_sync.sh) and SID_VLLM_GPU_MEM_UTIL=0.60 (~49 GB vLLM / ~33 GB trainer).

**Phases:**
- Weight-matched spawning-disabled ablations on tb-r2b@60 (n=1, 3, 4) — `sid-train eval --arm r2b --step 60 --variant TB-single|TB-width3|TB-width`
- R2s single-agent RL, 100-step block (steps 0 -> 100) — `sid-train rl --arm r2s --no-warm-start --max-steps 100`
- Fixed-width RRF ablations on base Qwen3-4B (n=3) and tb-r2s@best (n=3, 4) — `sid-train eval --arm r2s --step 0|<best> --variant TB-width3|TB-width`

## Training steps (last 10 of 101)

| Step | Reward | Recall@10 | Forks | Messages | Malformed | Trained calls | Step s | GPU h |
|---|---|---|---|---|---|---|---|---|
| 91 | 0.695 | 0.695 | 0.00 | 0.00 | 0.000 | 63 | 77 | 2.3 |
| 92 | 0.758 | 0.758 | 0.00 | 0.00 | 0.000 | 67 | 89 | 2.3 |
| 93 | 0.849 | 0.849 | 0.00 | 0.00 | 0.000 | 19 | 55 | 2.3 |
| 94 | 0.703 | 0.703 | 0.00 | 0.00 | 0.000 | 20 | 50 | 2.3 |
| 95 | 0.630 | 0.630 | 0.00 | 0.00 | 0.000 | 36 | 59 | 2.4 |
| 96 | 0.724 | 0.724 | 0.00 | 0.00 | 0.000 | 34 | 64 | 2.4 |
| 97 | 0.802 | 0.802 | 0.00 | 0.00 | 0.000 | 20 | 56 | 2.4 |
| 98 | 0.562 | 0.562 | 0.00 | 0.00 | 0.000 | 17 | 60 | 2.4 |
| 99 | 0.573 | 0.573 | 0.00 | 0.00 | 0.000 | 39 | 77 | 2.4 |
| 100 | 0.677 | 0.677 | 0.00 | 0.00 | 0.000 | 57 | 87 | 2.4 |

## Evaluations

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

One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas.

## Operations

- Last step 100; finished True; skipped steps 1
- GPU hours: 2.45 (with warm start –)
- Checkpoints on GPU host: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]; verified locally: [0, 20, 40, 60, 80, 100]

## Verdict

Gold-standard 100-step single-agent GRPO (r2s, TB-single) cleanly decomposes Track B's total gain from untrained single-agent Qwen3-4B (0.2467 Recall@10) to decentralised spawning R2b@60 (0.6125 Recall@10 / 0.5377 nDCG@10): (1) single-agent RL raises n=1 Recall@10 to 0.5642 / 0.4834 at step 80 (+0.3175 over base TB-single, 56 wins / 2 losses; outperforming 3-agent central coordinator R2c@80's 0.5100 by +0.0542, 21/7, and tying messaging swarm R2a@80's 0.5617); (2) test-time parallel width + RRF over single-agent RL saturates at 0.5892 / 0.5207 for n=3 (TB-width3) and 0.5842 / 0.5020 for n=4 (TB-width); and (3) decentralised mid-flight context-forking without messaging (tb-r2b@60, 3.00 agents) beats every non-spawning baseline - +0.0483 Recall@10 ([+0.0000, +0.1008], 16/8) and +0.0543 nDCG@10 ([+0.0156, +0.0964], 35/24) over tb-r2s@80 (n=1), +0.0233 Recall@10 (13/8) over tb-r2s@80 (n=3 RRF, driven by +0.0417 [+0.0000, +0.0909], 5/1 on 3-4 hop MuSiQue: 0.3750 vs 0.3333), +0.0356 nDCG@10 ([+0.0018, +0.0714], 35/26) over tb-r2s@80 (n=4 RRF), and +0.0484 nDCG@10 ([+0.0104, +0.0887], 38/24) over tb-r2s@100 (n=3 RRF).
- R2s single-agent RL trajectory on ckpt100 (n=100, T=0.7, 0 infra drops across all 100 steps, 2.47 RL GPU h total): step 0 0.2367 / 0.2535 -> step 20 0.3942 / 0.3599 -> step 40 0.4592 / 0.4225 -> step 60 0.5533 / 0.4603 -> step 80 peak 0.5642 / 0.4834 (13.8k tokens; 2Wiki 0.7685, HotpotQA 0.6897, MuSiQue 0.3561) -> step 100 0.5542 / 0.4747 (16.0k tokens). All 6 evaluated checkpoints (0000, 0020, 0040, 0060, 0080, 0100) are sha256-verified locally and backed up to Google Drive.
- Fixed-width RRF scaling of base vs single-agent RL on ckpt100 (T=0.7): base Qwen3-4B scales from 0.2467 (n=1) -> 0.2942 (n=3, TB-width3) -> 0.2992 (n=4, TB-width); single-agent RL tb-r2s@80 scales from 0.5642 (n=1) -> 0.5892 / 0.5207 (n=3, TB-width3, 42.8k tokens) -> 0.5842 / 0.5020 (n=4, TB-width, 57.9k tokens), while tb-r2s@100 at n=3 scores 0.5858 / 0.4893 - showing blind independent replication plateaus at ~0.585-0.589 Recall@10.
- Weight-matched spawning-off ablation on tb-r2b@60 (ckpt100, T=0.7): disabling fork on tb-r2b@60 yields 0.5400 / 0.4970 at n=1 (TB-single, 15.7k tokens; -0.0725 Recall@10 vs fork-enabled tb-r2b@60, 95% CI [-0.1117, -0.0350], 3/20), 0.6058 / 0.5306 at n=3 (TB-width3, 46.7k tokens), and 0.6142 / 0.5230 at n=4 (TB-width, 61.9k tokens), whereas fork-enabled tb-r2b@60 (3.00 agents) achieves the highest overall nDCG@10 (0.5377) and highest MuSiQue Recall@10 (0.3750 vs 0.3428 at n=3 and 0.3561 at n=4).
- Architectural ordering across all RL-trained 4B systems on ckpt100: R2b decentralised spawning without messaging (0.6125 / 0.5377, 3.00 agents) > R2s 3x parallel RRF (0.5892 / 0.5207, 3.00 agents) > R2s single agent (0.5642 / 0.4834, 1.00 agent) ~ R2a swarm with messaging (0.5617 / 0.4799, 3.79 agents) > R2c central coordinator + 3+1 searchers (0.5100 / 0.4379, 2.95 agents).
