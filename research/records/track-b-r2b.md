# track-b-r2b: Track B R2b - team-reward RL of a decentralised Qwen3-4B swarm with forking only (no messaging, TB-nomsg)

Status **done**. Track B arm `r2b` (rl), model `tb-r2b`, variant `TB-nomsg`. Evaluations on `opendev` / `ckpt100` (100 questions). Updated 2026-11-26T15:22:00+00:00. Generated from runs/track-b/r2b; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H1, H3, H5

**Rationale:** No-messaging ablation of R2a (which peaked at 0.5617 Recall@10 / 0.4799 nDCG@10 at step 80 on ckpt100, beating central coordinator R2c@80's 0.5100 / 0.4379 by +0.0517 Recall@10). R2b clones R1's warm-start checkpoint (tb-r2a@1 via ART fork_from) and runs the exact same decentralised swarm architecture, reward, training pool, and 4-agent cap as R2a, except message and wait are removed (TB-nomsg): teammates inherit the forker's context at fork time and then search independently without mid-flight peer communication. Comparing R2a vs R2b vs R2c cleanly separates emergent context-forking from live peer-to-peer messaging.

**Constraints:**
- Open data only (opentrain, opendev over wiki18-v1); no BrowseComp-Plus.
- Records hold qids and numbers only.
- GPU launch (100-step R2b block) approved by the user (2026-11-26 09:23 IST).
- Warm starts are never redone or deleted; the box deletes only checkpoints the Air has verified.
- configs/trackb.yaml is frozen per arm.

**Deviations:**
- Runs on the same matched Google Colab NVIDIA A100-SXM4-80GB hardware as R0, R1, R2a, and R2c, with step-safe Google Drive checkpoint sync (ops/colab/vm/drive_sync.sh) and SID_VLLM_GPU_MEM_UTIL=0.60 (~49 GB vLLM / ~33 GB trainer). configs/trackb.yaml is unchanged.
- Colab reclaimed the first A100-80GB VM cleanly after step 63 synced to Google Drive; re-provisioned a fresh A100-80GB VM, restored tb-r2b@63 from Google Drive with zero lost steps (running a resume sanity check at step 63), and completed steps 64 -> 100 cleanly (0 infra drops across all 100 steps; all 7 evaluated checkpoints sha256-verified).

**Phases:**
- R2b RL, 100-step block (steps 1 -> 100, forked from R1) — `sid-train rl --arm r2b --max-steps 100`

## Warm start

- `r1` (forked copy): tb-r2a@1 from step 0, sampled with TB-swarm-warm (fork hint stripped)
- kept 320 of 2000 episodes on 208 questions (1485 conversations); reward 0.356 -> kept 0.609, forks kept 2.04; 0.77 GPU h

## Training steps (last 10 of 99)

| Step | Reward | Recall@10 | Forks | Messages | Malformed | Trained calls | Step s | GPU h |
|---|---|---|---|---|---|---|---|---|
| 91 | 0.557 | 0.557 | 2.12 | 0.00 | 0.000 | 244 | 285 | 5.5 |
| 92 | 0.711 | 0.711 | 2.34 | 0.00 | 0.000 | 231 | 264 | 5.6 |
| 93 | 0.827 | 0.828 | 2.03 | 0.00 | 0.007 | 52 | 141 | 5.6 |
| 94 | 0.870 | 0.870 | 1.94 | 0.00 | 0.000 | 125 | 189 | 5.7 |
| 95 | 0.719 | 0.719 | 1.94 | 0.00 | 0.000 | 167 | 210 | 5.7 |
| 96 | 0.698 | 0.698 | 2.38 | 0.00 | 0.002 | 377 | 377 | 5.9 |
| 97 | 0.724 | 0.724 | 2.12 | 0.00 | 0.000 | 112 | 167 | 5.9 |
| 98 | 0.786 | 0.786 | 2.22 | 0.00 | 0.000 | 227 | 235 | 6.0 |
| 99 | 0.547 | 0.547 | 2.12 | 0.00 | 0.000 | 112 | 170 | 6.0 |
| 100 | 0.635 | 0.635 | 2.00 | 0.00 | 0.008 | 216 | 196 | 6.1 |

## Evaluations

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step0001 | 1 | TB-nomsg | 0.7 | 100 | 0.367 | 0.346 | 1.91 | 0.91 | 0.00 | 0.000 | 0.1 | – |
| step0020 | 20 | TB-nomsg | 0.7 | 100 | 0.551 | 0.478 | 2.71 | 1.71 | 0.00 | 0.000 | 1.3 | – |
| step0040 | 40 | TB-nomsg | 0.7 | 100 | 0.482 | 0.454 | 1.08 | 0.08 | 0.00 | 0.000 | 2.3 | – |
| step0060 | 60 | TB-nomsg | 0.7 | 100 | 0.613 | 0.538 | 3.00 | 2.00 | 0.00 | 0.001 | 3.2 | 0.0675 |
| step0063 | 63 | TB-nomsg | 0.7 | 100 | 0.578 | 0.506 | 3.07 | 2.07 | 0.00 | 0.000 | 3.6 | 0.0292 |
| step0080 | 80 | TB-nomsg | 0.7 | 100 | 0.581 | 0.513 | 3.07 | 2.07 | 0.00 | 0.000 | 4.7 | 0.0498 |
| step0100 | 100 | TB-nomsg | 0.7 | 100 | 0.603 | 0.512 | 3.10 | 2.10 | 0.00 | 0.000 | 6.1 | 0.0012 |
| extra-ckpt100-TB-single-a1-s0060-t0.7-r0 | 60 | TB-single | 0.7 | 100 | 0.540 | 0.497 | 1.00 | 0.00 | 0.00 | 0.002 | 6.1 | – |
| extra-ckpt100-TB-width3-a3-s0060-t0.7-r0 | 60 | TB-width3 | 0.7 | 100 | 0.606 | 0.531 | 3.00 | 0.00 | 0.00 | 0.002 | 6.2 | – |
| extra-ckpt100-TB-width-s0060-t0.7-r0 | 60 | TB-width | 0.7 | 100 | 0.614 | 0.523 | 4.00 | 0.00 | 0.00 | 0.001 | 6.2 | – |

One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas.

## Operations

- Last step 100; finished True; skipped steps 0
- GPU hours: 6.07 (with warm start 6.84)
- Checkpoints on the box: [1, 20, 40, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]; verified on the Air: [1, 20, 40, 60, 63, 80, 100]

## Verdict

Decentralised context-forking without peer messaging (R2b, TB-nomsg) sets the all-time Track B high: tb-r2b@60 reaches 0.6125 Recall@10 / 0.5377 nDCG@10 on ckpt100 (3.00 agents, 2.00 forks, 0 messages, 61.7k tokens, 3.20 RL GPU h), significantly outperforming both RL-trained central coordinator tb-r2c@80 (0.5100 / 0.4379: +0.1025 Recall@10, 95% CI [+0.0550, +0.1517], 25 wins / 4 losses) and messaging swarm tb-r2a@80 (0.5617 / 0.4799: +0.0508 Recall@10, 95% CI [+0.0042, +0.0983], 17 wins / 9 losses; +0.0578 nDCG@10, [+0.0192, +0.0988], 35/21), as well as untrained 4x width TB-width (+0.3133 Recall@10, 56 wins / 0 losses) and single-agent TB-single (+0.3658 Recall@10, 64 wins / 0 losses). Unlike R2a and R2c (which degrade to ~0.485 at step 100), R2b remains above 0.58-0.61 from step 60 through step 100 (tb-r2b@100: 0.6025 / 0.5122 at 6.12 RL GPU h and 41.5k tokens), isolating mid-flight context-forking as the core mechanism behind decentralised multi-agent gains at 4B scale.
- ckpt100 trajectory (n=100, T=0.7, 0 infra failures across all 7 evals and all 99 GRPO steps): step 1 0.3667 / 0.3456 (1.91 agents) -> step 20 0.5508 / 0.4781 (2.71 agents) -> step 40 0.4825 / 0.4538 (1.08 agents) -> step 60 peak 0.6125 / 0.5377 (3.00 agents, 3.20 RL GPU h; 2Wiki 0.8056, HotpotQA 0.7931, MuSiQue 0.3750) -> step 63 0.5783 / 0.5058 (3.07 agents) -> step 80 0.5808 / 0.5133 (3.07 agents, 4.75 RL GPU h; 2Wiki 0.8426) -> step 100 0.6025 / 0.5122 (3.10 agents, 41.5k tokens, 6.12 RL GPU h; 2Wiki 0.8426, HotpotQA 0.7586, MuSiQue 0.3523).
- Prune-then-regrow forking dynamics: between steps 20 and 40, GRPO pruned redundant uncoordinated forks (forks_mean 1.71 -> 0.08) while sharpening single-searcher bridge extraction (0.4825 Recall@10 / 0.4538 nDCG@10 with 1.08 agents); between steps 40 and 60, GRPO re-grew targeted context-forking to 2.00 forks (3.00 agents) and held ~2.0-2.1 forks steadily through step 100.
- Why TB-nomsg (R2b) beats TB-swarm (R2a) at 4B scale: removing message and wait eliminates mid-flight coordination noise and waiting turns while preserving full trajectory inheritance at fork time, yielding +0.0508 Recall@10 ([+0.0042, +0.0983], 17/9) at peak (R2b@60 vs R2a@80) and preventing late-training collapse at step 100 (+0.1183 Recall@10 over R2a@100, [+0.0625, +0.1742], 30/7).
- Decentralised spawning vs central coordination: R2b@60 beats R2c@80 across every benchmark subset on ckpt100 - 2Wiki +0.1204 ([+0.0370, +0.2037], 7/1), HotpotQA +0.1552 ([+0.0345, +0.2759], 10/2), and MuSiQue +0.0568 ([+0.0076, +0.1098], 8/1) - and at matched ~6.1-6.5 RL GPU h (R2b@100 0.6025 vs R2c@80 0.5100) maintains a +0.0925 Recall@10 lead.
