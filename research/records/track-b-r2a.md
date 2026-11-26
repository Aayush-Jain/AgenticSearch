# track-b-r2a: Track B R2a - team-reward RL of a decentralised Qwen3-4B swarm with forking and messaging

Status **done**. Track B arm `r2a` (rl), model `tb-r2a`, variant `TB-swarm`. Evaluations on `opendev` / `ckpt100` (100 questions). Updated 2026-11-26T15:21:59+00:00. Generated from runs/track-b/r2a; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H1, H3, H5

**Rationale:** The main arm. One root agent forks teammates (forked context, up to 4 agents) that message each other; every agent's own sampled tokens are trained with GRPO on one shared team reward (team Recall@10 of the fused ranking, minus 0.1 x the share of malformed calls). R1 first gives the swarm a forking habit: base episodes sampled with a fork hint in the prompt, the hint stripped, the best episodes fine-tuned in. R2a then trains while its checkpoint evaluations keep improving. R2b (no messaging, forked from R1) and R2c (central coordinator) are compared with it at matched GPU hours in R3.

**Constraints:**
- Open data only (opentrain, opendev); no BrowseComp-Plus.
- Records hold qids and numbers only.
- Each GPU launch (R1, each R2a block) needs the user's go.
- Warm starts are never redone or deleted; the box deletes only checkpoints the Air has verified.
- configs/trackb.yaml is frozen per arm.

**Deviations:**
- Dedicated A100 rental inventory was out of stock at launch time, so R1 and R2a run on Google Colab A100-80GB VMs (COLAB_HIGH_MEM=1, matched hardware across arms) controlled from the MacBook Air via ops/colab/colab_rl.sh (--max-steps 100) with step-safe Google Drive checkpoint sync (ops/colab/vm/drive_sync.sh). configs/trackb.yaml is unchanged.
- At step 44 on A100-80GB, 32 concurrent 4-agent swarms hit 95.3% KV cache under the 40GB-sized vLLM cap (0.45) and triggered an upstream ART 0.5.24 preemption race in art_vllm_runtime.policy_spans (_append_absolute_prompt_spans). Added a preemption-span rebase guard in art_api.py's runtime .pth hook and set SID_VLLM_GPU_MEM_UTIL=0.60 on 80GB GPUs (~49 GB vLLM / ~33 GB trainer headroom) via box.env, keeping configs/trackb.yaml unchanged.
- Paused after step 100 per user instruction once checkpoint-evaluation slope turned negative at steps 98-100 (stop_suggested: true), after peaking at step 80 (0.5617 Recall@10 / 0.4799 nDCG@10).

**Phases:**
- R1 warm start — `ops/colab/colab_rl.sh warmstart r1`
- R2a RL, 100-step block — `ops/colab/colab_rl.sh rl r2a --max-steps 100`

## Warm start

- `r1`: tb-r2a@1 from step 0, sampled with TB-swarm-warm (fork hint stripped)
- kept 320 of 2000 episodes on 208 questions (1485 conversations); reward 0.356 -> kept 0.609, forks kept 2.04; 0.77 GPU h

## Training steps (last 10 of 99)

| Step | Reward | Recall@10 | Forks | Messages | Malformed | Trained calls | Step s | GPU h |
|---|---|---|---|---|---|---|---|---|
| 91 | 0.453 | 0.453 | 2.81 | 0.97 | 0.002 | 268 | 245 | 7.1 |
| 92 | 0.711 | 0.711 | 2.78 | 1.00 | 0.000 | 226 | 206 | 7.2 |
| 93 | 0.698 | 0.698 | 2.84 | 1.03 | 0.000 | 292 | 264 | 7.3 |
| 94 | 0.849 | 0.849 | 3.00 | 1.06 | 0.002 | 176 | 169 | 7.3 |
| 95 | 0.609 | 0.609 | 2.97 | 1.00 | 0.000 | 324 | 279 | 7.4 |
| 96 | 0.745 | 0.745 | 2.91 | 0.97 | 0.000 | 151 | 161 | 7.4 |
| 97 | 0.677 | 0.677 | 2.91 | 0.97 | 0.000 | 202 | 168 | 7.5 |
| 98 | 0.669 | 0.669 | 2.97 | 1.03 | 0.000 | 162 | 161 | 7.5 |
| 99 | 0.526 | 0.526 | 2.97 | 1.00 | 0.000 | 330 | 357 | 7.7 |
| 100 | 0.586 | 0.586 | 2.88 | 1.03 | 0.000 | 127 | 153 | 7.7 |

## Evaluations

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0001 | 1 | TB-swarm | 0.7 | 100 | 0.364 | 0.332 | 2.00 | 1.00 | 0.59 | 0.000 | 0.1 | – |
| step0020 | 20 | TB-swarm | 0.7 | 100 | 0.520 | 0.449 | 2.94 | 1.94 | 1.20 | 0.000 | 1.2 | – |
| step0040 | 40 | TB-swarm | 0.7 | 100 | 0.538 | 0.432 | 3.93 | 2.93 | 0.64 | 0.001 | 2.7 | – |
| step0043 | 43 | TB-swarm | 0.7 | 100 | 0.549 | 0.458 | 3.98 | 2.98 | 0.55 | 0.000 | 3.5 | 0.0811 |
| step0060 | 60 | TB-swarm | 0.7 | 100 | 0.537 | 0.452 | 3.85 | 2.85 | 1.45 | 0.002 | 5.4 | 0.0093 |
| step0080 | 80 | TB-swarm | 0.7 | 100 | 0.562 | 0.480 | 3.79 | 2.79 | 1.22 | 0.000 | 6.5 | 0.0083 |
| step0098 | 98 | TB-swarm | 0.7 | 100 | 0.512 | 0.407 | 3.88 | 2.88 | 0.97 | 0.000 | 7.6 | -0.0092 |
| step0100 | 100 | TB-swarm | 0.7 | 100 | 0.484 | 0.398 | 3.72 | 2.72 | 0.96 | 0.000 | 7.8 | -0.0242 |
| extra-ckpt100-TB-width3-a3-s0000-t0.7-r0 | 0 | TB-width3 | 0.7 | 100 | 0.294 | 0.301 | 3.00 | 0.00 | 0.00 | 0.003 | 7.9 | – |

One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas.

## Operations

- Last step 100; finished True; skipped steps 1
- GPU hours: 7.74 (with warm start 8.51)
- Checkpoints on the box: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]; verified on the Air: [0, 1, 5, 9, 12, 13, 15, 19, 20, 21, 25, 26, 29, 31, 32, 34, 36, 37, 39, 40, 42, 43, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 63, 66, 67, 71, 72, 75, 76, 78, 79, 80, 82, 98, 100]

## Verdict

Shared team-reward GRPO transforms an untrained Qwen3-4B swarm that barely forks (0.2942 Recall@10, 1.24 agents, 0.08 messages on ckpt100) into a self-organising 4-agent team that peaks at step 80 with 0.5617 Recall@10 / 0.4799 nDCG@10 (+0.2675 over untrained TB-swarm, 95% CI [+0.2008, +0.3358], 49 wins / 3 losses; +0.1392 over untrained TB-coord, [+0.0867, +0.1958], 32/4; and +0.0517 over RL-trained central coordinator tb-r2c@80 at matched 6.5 GPU h, [+0.0092, +0.0942], 17/5). Policy entropy compression after step 80 reduces search turns (58.6k -> 42.7k tokens), triggering the stop rule at steps 98-100 (0.5117 -> 0.4842).
- R1 warm start (0.77 GPU h): 320 fork-hinted positive-reward episodes (mean 2.04 forks, hint stripped, 1,485 conversations, 1 SFT epoch) raised ckpt100 Recall@10 from 0.2942 (R0) to 0.3642 at step 1 (2.00 agents, 1.00 fork, 0.59 messages).
- ckpt100 trajectory (n=100, T=0.7, 0 infra failures): step 1 0.3642 / 0.3316 -> step 20 0.5200 / 0.4485 -> step 40 0.5383 / 0.4325 -> step 43 0.5492 / 0.4578 -> step 60 0.5367 / 0.4518 -> step 80 peak 0.5617 / 0.4799 (3.79 agents, 2.79 forks, 1.22 messages, 58.6k tokens, 6.50 RL GPU h; 2Wiki 0.7593, HotpotQA 0.7241, MuSiQue 0.3333).
- No collapse into silent RRF: across steps 20-80, forks rose to ~2.8-3.0 per team and peer messages rose from 0.08 (R0) to 1.22-1.45 per team, outperforming both untrained 4-agent width control TB-width (0.2992) and RL-trained central coordinator tb-r2c@80 (0.5100) at matched GPU hours.
- Steps 98-100 (0.5117 -> 0.4842, slope_per_20 = -0.0242, stop_suggested: true): entropy fell from ~0.078 to ~0.021, causing agents to report 1-2 turns earlier (tokens_mean 80.4k -> 58.6k -> 42.7k); tb-r2a@80 is verified locally and on Google Drive as R2a's best checkpoint.
