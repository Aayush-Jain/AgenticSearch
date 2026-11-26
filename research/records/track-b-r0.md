# track-b-r0: Track B R0 - GPU bring-up, training-pool filter and the untrained 4B reference rows

Status **done**. Track B arm `r0` (baseline), model `base`, variant `TB-swarm`. Evaluations on `opendev` / `ckpt100` (100 questions). Updated 2026-11-26T15:21:59+00:00. Generated from runs/track-b/r0; edit research/experiments/<exp>.yaml, not this file.

**Hypotheses:** H1, H3, H5

**Rationale:** Everything R2a is later judged against is measured here, before any training, on the same backend (ART's vLLM on the rented A100) and the same 100 checkpoint questions (opendev ckpt100) as R2a's in-loop checkpoint evaluations. R0 also filters the training pool to questions the base swarm solves sometimes but not always (GRPO needs reward variance within a group), checks the caps and the tool-call path, and picks the evaluation temperature.

**Constraints:**
- Open data only (opentrain pool, opendev evaluation); Track B uses no BrowseComp-Plus data at all.
- Records hold qids and numbers only; candidates.jsonl (prompt text) never leaves the GPU box.
- Each GPU launch needs the user's go.
- configs/trackb.yaml is frozen per arm (runs/track-b/r0/config.json); a changed config means a new arm.

**Deviations:**
- Dedicated A100 rental inventory was out of stock at launch time, so Phase 1 runs on Google Colab A100 VMs controlled from the MacBook Air via ops/colab/colab_rl.sh with step-safe Google Drive checkpointing and bootstrap caching (ops/colab/vm/drive_sync.sh). configs/trackb.yaml, base_model, corpus and ART 0.5.24 settings are unchanged.

**Phases:**
- smoke + Drive wipe/restore check (2 dev questions, 1 RL step, 1 old-step evaluation, 1 SFT step) — `ops/colab/colab_rl.sh smoke-resume-test`
- R0 — `ops/colab/colab_rl.sh r0`

## R0

- Pool filter: kept 1449 of 5000 questions ({'success_recall': 0.5, 'min_rate': 0.1, 'max_rate': 0.9})
- Evaluation temperature: 0.7
- Checks: {"episodes": 20000, "infra_failed": 0, "turn_cap_share": 0.0064, "raise_turn_cap": false, "malformed_rate": 0.0029, "forks_mean": 0.286, "messages_mean": 0.094, "recall_mean": 0.27}

## Evaluations

| Tag | Step | Variant | T | n | Recall@10 | nDCG@10 | Agents | Forks | Messages | Malformed | GPU h | Slope/20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep-t0.3 | 0 | TB-swarm | 0.3 | 100 | 0.252 | 0.264 | 1.29 | 0.29 | 0.11 | 0.005 | 3.6 | – |
| sweep-t0.7 | 0 | TB-swarm | 0.7 | 100 | 0.294 | 0.302 | 1.24 | 0.24 | 0.08 | 0.002 | 3.6 | – |
| sweep-t1 | 0 | TB-swarm | 1.0 | 100 | 0.218 | 0.232 | 1.23 | 0.23 | 0.05 | 0.000 | 3.6 | – |
| ref-TB-coord | 0 | TB-coord | 0.7 | 100 | 0.422 | 0.363 | 2.64 | 0.00 | 0.00 | 0.005 | 3.7 | – |
| ref-TB-width | 0 | TB-width | 0.7 | 100 | 0.299 | 0.298 | 4.00 | 0.00 | 0.00 | 0.003 | 3.7 | – |
| ref-TB-single | 0 | TB-single | 0.7 | 100 | 0.247 | 0.260 | 1.00 | 0.00 | 0.00 | 0.003 | 3.7 | – |

One evaluation on 100 questions carries about ±0.05 noise; judge slopes, not single deltas.

## Operations

- Last step None; finished False; skipped steps 0
- GPU hours: 3.72 (with warm start –)
- Checkpoints on the box: –; verified on the Air: –

## Verdict

All R0 gates passed with zero infrastructure failures across 20,600 episodes (3.72 GPU hours on A100-80GB); proceed to R1 warm start. Smoke passed 8/8 checks including Google Drive checkpoint wipe/restore verification. Pool filtering kept 1,449 / 5,000 opentrain questions (above the 1,000 threshold), with turn-cap share 0.0064 (<= 0.30) and malformed-call rate 0.0029 (<= 0.10). Temperature 0.7 won the ckpt100 sweep (0.2942 Recall@10 vs 0.2517 at 0.3 and 0.2183 at 1.0) and is locked as eval_temperature.
- Pool filter (5,000 opentrain questions x 4 TB-swarm attempts at T=1.0, 20,000 episodes, 0 infra failures): 1,449 questions kept in the 10-90% pass band (29.0%); mean Recall@10 0.270, forks/team 0.286, messages/team 0.094, turn_cap_share 0.0064 (raise_turn_cap=false), malformed_rate 0.0029.
- ckpt100 temperature sweep (n=100, TB-swarm, tb-base@0, 0 failures): T=0.3 scored 0.2517 / 0.2641 Recall@10 / nDCG@10 (0.29 forks, 0.11 messages, 14,009 tokens); T=0.7 scored 0.2942 / 0.3023 (0.24 forks, 0.08 messages, 13,697 tokens); T=1.0 scored 0.2183 / 0.2321 (0.23 forks, 0.05 messages, 13,467 tokens). eval_temperature=0.7.
- Untrained ckpt100 reference rows at T=0.7 (n=100, 0 failures): TB-coord 0.4225 / 0.3631 Recall@10 / nDCG@10 (2.64 agents, 24,084 tokens); TB-width 0.2992 / 0.2983 (4.0 agents, 33,652 tokens); TB-swarm 0.2942 / 0.3023 (1.24 agents, 13,697 tokens); TB-single 0.2467 / 0.2602 (1.0 agent, 8,086 tokens). Untrained TB-swarm forks sparsely (0.24 forks/team), matching 4-agent TB-width at 41% of its tokens and motivating R1's fork-habit warm start.
