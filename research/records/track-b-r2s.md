# track-b-r2s: Track B R2s - single-agent GRPO control (TB-single) and fixed-width (n=1, 3, 4) vs spawning ablations

Status **running**. Track B arm `r2s` (rl), model `tb-r2s`, variant `TB-single`. Evaluations on `opendev` / `ckpt100` (100 questions). Updated 2026-11-26T17:06:50+00:00. Generated from runs/track-b/r2s; edit research/experiments/<exp>.yaml, not this file.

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

## Training steps (last 10 of 80)

| Step | Reward | Recall@10 | Forks | Messages | Malformed | Trained calls | Step s | GPU h |
|---|---|---|---|---|---|---|---|---|
| 70 | 0.578 | 0.578 | 0.00 | 0.00 | 0.000 | 19 | 68 | 1.7 |
| 71 | 0.742 | 0.742 | 0.00 | 0.00 | 0.000 | 96 | 118 | 1.8 |
| 72 | 0.539 | 0.539 | 0.00 | 0.00 | 0.000 | 80 | 111 | 1.8 |
| 73 | 0.594 | 0.594 | 0.00 | 0.00 | 0.000 | 59 | 89 | 1.8 |
| 74 | 0.654 | 0.654 | 0.00 | 0.00 | 0.000 | 86 | 103 | 1.9 |
| 75 | 0.609 | 0.609 | 0.00 | 0.00 | 0.000 | 40 | 75 | 1.9 |
| 76 | 0.719 | 0.719 | 0.00 | 0.00 | 0.000 | 71 | 100 | 1.9 |
| 77 | 0.768 | 0.768 | 0.00 | 0.00 | 0.000 | 34 | 72 | 1.9 |
| 78 | 0.552 | 0.552 | 0.00 | 0.00 | 0.000 | 33 | 72 | 2.0 |
| 79 | 0.755 | 0.755 | 0.00 | 0.00 | 0.000 | 55 | 77 | 2.0 |

## Evaluations

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0000 | 0 | TB-single | 0.7 | 100 | 0.237 | 0.254 | 1.00 | 0.00 | 0.00 | 0.003 | 0.1 | – |
| step0020 | 20 | TB-single | 0.7 | 100 | 0.394 | 0.360 | 1.00 | 0.00 | 0.00 | 0.000 | 0.5 | – |
| step0040 | 40 | TB-single | 0.7 | 100 | 0.459 | 0.422 | 1.00 | 0.00 | 0.00 | 0.000 | 1.0 | – |
| step0060 | 60 | TB-single | 0.7 | 100 | 0.553 | 0.460 | 1.00 | 0.00 | 0.00 | 0.000 | 1.5 | 0.1015 |

One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas.

## Operations

- Last step 79; finished False; skipped steps 0
- GPU hours: – (with warm start –)
- Checkpoints on the box: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79]; verified on the Air: –
