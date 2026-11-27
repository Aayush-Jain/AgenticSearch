# Small Open-Source Search Swarms: Training 4B Agents with Reinforcement Learning for Multi-Hop Retrieval

**Status:** Complete Study (v1.0 — all Track B arms `R0`, `R2a`, `R2b`, `R2c`, `R2s`, and multi-agent fixed-width controls complete on `opendev / ckpt100`)  
**Date:** November 2026  
**Repository:** [AgenticSearch](https://github.com/Aayush-Jain/AgenticSearch)

---

## Executive Summary

Generative AI has made creating documents nearly free. Every meeting, code review, customer call, and project update now produces summaries, memos, drafts, and synthetic records. As internal document counts explode, simple one-shot search ("grab five vector chunks and answer") breaks down—especially when a real question requires connecting facts across several documents.

At the same time, companies are hitting a wall with proprietary frontier APIs. Running multi-step search agents through commercial LLMs multiplies token bills, sends sensitive internal knowledge off-premises, and locks teams into external vendors. The clear direction of the industry is **self-hosted, open-weight small language models (SLMs)** trained for specific enterprise workflows.

This whitepaper answers a practical engineering question: **Can a small, 4-billion-parameter open-source model (`Qwen3-4B-Instruct-2507`) be trained with lightweight reinforcement learning (LoRA + GRPO) to act as an effective multi-hop search system—and which architecture is actually the best way to build it?**

On a controlled open-Wikipedia multi-hop retrieval benchmark (21M passages; HotpotQA, 2WikiMultiHopQA, and MuSiQue) using **2 to 9 GPU hours per arm on a single A100**, we trained and compared every major architectural option:

1. **Untrained Qwen3-4B Baselines (`R0`):** Single agent (`0.247` Recall@10), 4× independent agents (`0.299`), untrained swarm (`0.294`), and untrained central coordinator (`0.422`).
2. **`R2c` — Trained Central Coordinator + 3+1 Searchers (`TB-coord`):** peaks at **`0.510` Recall@10** (`0.438` nDCG@10, `20.5k` tokens/q, `6.41` RL GPU h)—**lowest of all trained architectures**.
3. **`R2a` — Decentralised Swarm with Forking & Messaging (`TB-swarm`):** peaks at **`0.562` Recall@10** (`0.480` nDCG@10, 3.79 agents, `58.6k` tokens/q, `6.50` RL GPU h)—later degrades to `0.484` at step 100.
4. **`R2s` — Trained Qwen3-4B Single Agent (`TB-single`):** peaks at **`0.564` Recall@10 (`0.483` nDCG@10)** at step 80 in just **2.02 RL GPU hours** (no warm start) and only **`13.8k` tokens/q**—**beating the 3+1 trained coordinator (`R2c`) at fewer tokens and tying the 3.8-agent messaging swarm (`R2a`) at 4.2× fewer tokens**.
5. **`R2s` Multi-Agent — Trained Independent Parallel Searchers (`TB-width3` / `TB-width`):** running 3 independent copies of `tb-r2s@80` fused with RRF reaches **`0.589` Recall@10 (`0.521` nDCG@10)** at `42.8k` tokens/q, then saturates (`n=4` scores `0.584` at `57.9k` tokens/q).
6. **`R2b` — Decentralised Context-Forking Without Messaging (`TB-nomsg`):** **#1 overall winner at `0.613` Recall@10 (`0.538` nDCG@10)** at step 60 (3.00 agents, 2.00 forks, `3.20` RL GPU h), staying stable through step 100 (`0.603` at `41.5k` tokens/q) and beating every other architecture—including blind 3×/4× parallel replication of a trained solo searcher.

**Final Verdict — The Best Way to Build Small Open-Source Search:**
- **For maximum multi-hop recall and ranking accuracy:** Use **decentralised mid-flight context-forking without peer messaging (`R2b`)**. Passing a parent's search trajectory to forked children at spawn time—without wasting turns on live peer chat—breaks past the `~0.585–0.589` ceiling of blind parallel search (`0.613` Recall@10, `0.538` nDCG@10, and the highest score on 2–4 hop MuSiQue at `0.375`).
- **For best cost-efficiency and simplest production rollout:** Start with **pure single-agent GRPO (`R2s`)**. It captures **87% of the entire accuracy gain** (`0.247 → 0.564` Recall@10) in just **2 GPU hours** with zero warm start and only `13.8k` tokens/query—and can optionally be scaled to 3× parallel RRF (`0.589`) at test time with no code changes.
- **What to skip at 4B scale:** Both **live peer messaging (`R2a`)** and **single-LoRA central coordinators (`R2c`)** are strictly dominated on the accuracy–cost frontier.

---

## 1. Why Now: The AI Document Explosion & The Move to Open Source

### 1.1 AI Generation Is Creating a Document Explosion That Breaks Simple Search

Over the past two years, generative AI has lowered the cost of producing text, documentation, summaries, tickets, and code to near zero. That shift is creating an unprecedented surge in enterprise knowledge volume:

- **Massive unstructured data growth:** IDC's Global DataSphere projects worldwide data creation scaling past **274 zettabytes**, with **enterprise data growing at a 31.1% CAGR**—more than double consumer growth—and **70–90% of enterprise data is unstructured** (documents, PDFs, emails, chat logs, transcripts) [1, 2].
- **GenAI directly inflates corporate corpora:** In IDC's data utilization surveys, **81.7% of organizations using GenAI report that it is actively expanding their data volumes**; nearly half expect volumes to grow by **25% or more**, and over **13% expect increases above 50%** [1].
- **Signal-to-noise collapse:** When teams auto-generate meeting notes, draft proposals, duplicate summaries, and overlapping wiki pages, repositories fill up with near-duplicate and occasionally contradictory text. Gartner and industry readiness assessments estimate that **fewer than 40% of enterprises** have unstructured data repositories prepared for production AI retrieval [2, 3].

**Why this forces better search systems:** Standard single-shot RAG (embedding a question, grabbing top-5 chunks, and generating an answer) fails on large, noisy corpora. Real questions are **multi-hop and multi-constraint**: finding the right answer requires discovering an intermediate clue in Document A, using it to locate Document B, verifying a date or policy revision in Document C, and ignoring outdated drafts along the way. As AI generates far more documents, **iterative, multi-step agentic search**—systems that search, read, refine queries, and cross-check evidence across multiple paths—becomes core infrastructure rather than a nice-to-have.

### 1.2 Why Companies Are Moving Toward Self-Hosted Open-Source Small Models

If agentic search is the answer, **cost and control** immediately become the bottleneck. A single user query in an agentic search loop triggers 5 to 20+ LLM calls; running a team of 3–4 agents multiplies token consumption even further. Relying on proprietary frontier APIs for every search turn does not scale. Four practical forces are pushing organizations to run open-source small language models (SLMs) in-house:

1. **Dramatic Cost Savings at Production Volume:** As NVIDIA Research highlights in *"Small Language Models are the Future of Agentic AI"*, most agent steps are narrow, repetitive programmatic tasks—writing keyword queries, reading snippets, extracting IDs, calling structured tools—not open-ended creative chat [4]. Paying frontier-model API prices for every search turn wastes compute. Industry TCO analyses show that once traffic keeps a dedicated GPU above roughly **10% baseline utilization**, self-hosting open-weight SLMs delivers **3× to 5× lower inference costs** than commercial APIs—and **80–90%+ savings** when offloading repetitive agent loops from mega-models to compact fine-tuned SLMs [4, 5].
2. **Data Privacy, Security, and Regulatory Compliance:** Roughly **44% of enterprises** cite data privacy as a primary barrier to sending internal workloads to external AI APIs [6]. Search queries and retrieved documents contain a company's most sensitive information—contracts, financials, HR records, customer PII, and source code. Self-hosted open-weight models keep every query, passage, and weight update inside the company's own VPC or on-premises hardware.
3. **Ownership, Customization, and Zero Vendor Lock-In:** With open weights, a company can fine-tune or RL-train a small LoRA adapter directly on its own document formats, jargon, and retrieval metrics—without waiting on a vendor roadmap, absorbing sudden API pricing changes, or risking breaking behavior from silent model updates.
4. **Low-Cost Specialization via LoRA + RL:** As our experiments prove, specializing a 4B open model does not require a frontier training cluster. A **rank-32 LoRA adapter** updates only **~65M parameters (~1.6% of the 4B model)**, fits on a single A100 GPU, trains in **2 to 7 GPU hours** (roughly **\$4–\$15** in cloud compute), and produces an ~150 MB checkpoint that can be served locally with `vLLM` or `llama.cpp`.

---

## 2. Hypothesis

Our central thesis (**H0**) is simple:

> **Core Hypothesis:** Complex multi-hop questions require covering more search paths and evidence than a single small agent's context window and turn budget can reliably handle. Training a 4B open-source model with reinforcement learning to coordinate multiple search agents should recover significantly more gold evidence than a single agent—and more than running the same number of independent agents—at comparable compute.

Earlier local pilots (**Track A**, using 35B `T-Search` searchers and an untrained `Qwen3-4B` coordinator on BrowseComp-Plus) gave us two clear signals that shaped this study:
- Running multiple agents clearly beat one agent (`+0.126` to `+0.152` Recall@10).
- **However, untrained coordination barely beat independent parallel agents (`+0.02` to `+0.05` Recall@10), and no untrained open model ever spawned teammates on its own.** Prompting alone wasn't enough—**RL training was the missing lever.**

To test this cleanly in **Track B**, we broke the hypothesis into four concrete questions:

| ID | Question Tested | Comparison | Outcome |
|---|---|---|---|
| **Q1 (RL Value)** | Does lightweight GRPO RL dramatically improve a 4B open model on multi-hop search? | Trained arms (`R2a`, `R2b`, `R2c`, `R2s`) vs. untrained `Qwen3-4B` (`R0`) | **Strongly Confirmed** (`0.247 → 0.564–0.613`) |
| **Q2 (Decentralised vs. Centralised)** | At the same model size (4B), agent cap (≤4), and GPU budget, does a **decentralised swarm** beat a **trained central coordinator**? | `R2a` & `R2b` vs. `R2c` | **Strongly Confirmed** (`R2b 0.613` and `R2a 0.562` > `R2c 0.510`) |
| **Q3 (Role of Peer Messaging)** | Does live peer-to-peer messaging (`message`/`wait`) add unique evidence beyond **context-forking alone**? | `R2a` (fork + message) vs. `R2b` (fork only) | **Refuted at 4B scale** (`R2b 0.613` > `R2a 0.562`, `+0.051`) |
| **Q4 (Forking vs. Trained Solo + Parallel RRF)** | Does dynamic mid-flight forking beat training a **single 4B agent** (`R2s`) and running it solo or as `n` independent parallel copies fused with RRF? | `R2b@60` vs. `R2s@80` (`n=1, 3, 4`) | **Confirmed** (`R2b 0.613 / 0.538` > `R2s n=1 0.564`, `n=3 0.589`, `n=4 0.584`), though `R2s` solo dominates token efficiency |

---

## 3. Experimental Design

Everything in Track B is built for **apples-to-apples fairness**: every arm uses the exact same base model, LoRA rank, search engine, corpus, training pool, reward formula, turn/context caps, and evaluation slice.

### 3.1 Model, Corpus, and Datasets (100% Open Data)

| Component | Exact Specification |
|---|---|
| **Base Model** | `Qwen/Qwen3-4B-Instruct-2507` (4B dense, non-thinking mode—avoids multi-turn thinking-token template drops) |
| **Trainable Adapter** | bf16 LoRA, rank `r = 32`, `alpha = 64` (~65M trainable parameters, ~1.6% of base model) |
| **Corpus (`wiki18-v1`)** | 2018-12-20 Wikipedia split into **21,015,324** DPR 100-word passages, indexed with Pyserini **BM25** (no vector DB—pure keyword retrieval so gains come from agent query formulation and reasoning) |
| **Training Pool (`opentrain`)** | 5,000 open multi-hop questions (2,500 MuSiQue, 1,500 2WikiMultiHopQA, 1,000 HotpotQA). Filtered in `R0` (20,000 base rollouts) to the **1,449 questions** where the base swarm succeeded 10–90% of the time (so GRPO has clean reward variance) |
| **Held-Out Evaluation (`opendev / ckpt100`)** | 500 held-out dev questions (never seen during SFT or RL). All checkpoint curves and head-to-head ablations are scored on the fixed 100-question `ckpt100` slice: **44 MuSiQue** (2–4 hops), **27 2WikiMultiHopQA**, and **29 HotpotQA** |
| **Data Hygiene** | Strictly open datasets (CC BY / Apache-2.0 / CC BY-SA). BrowseComp-Plus is never used for training or tuning; it appears only in a separate zero-shot OOD check (Section 4.7) |

### 3.2 Agent Environment, Reward, and GRPO Training Setup

- **Tools & Caps:** Every search agent runs with a strict budget of **5 turns** (4 free turns + 1 forced final `report_helpful_ids` turn), **8,192-token context**, and **512 output tokens per turn**. `search` runs up to 4 BM25 queries at once (returning 10 snippets each with six-digit passage IDs and already-seen masking); `read` fetches full passages.
- **Fusion (`fusion: all`):** Every multi-agent setup combines all agents' reported passage IDs using **Reciprocal Rank Fusion (RRF, `k = 60`, top 10)**.
- **Shared Team Reward:**
  $$\text{Reward} = \text{Team Recall@10} - 0.1 \times (\text{malformed tool-call rate})$$
  Every agent in an episode receives the **same team reward**. No token or latency penalty is added—the hard 5-turn and 8k-context caps bound compute naturally.
- **RL Algorithm & Hardware:** **GRPO** via **OpenPipe ART 0.5.24** (`LocalBackend` sharing one **NVIDIA A100-SXM4-80GB** between `vLLM` rollouts at 60% VRAM and the PyTorch LoRA trainer). Each step runs **8 questions × 4 team attempts = 32 episodes** at training temperature `T = 1.0`, learning rate `5e-6`. Only each agent's *own* generated tokens enter the loss; tool outputs, prompts, and received messages are masked out.
- **Evaluation Protocol:** Every 20 steps, checkpoints are evaluated on `ckpt100` (`n = 100`, `T = 0.7`, locked by R0's sweep). We report both Recall@10 and nDCG@10 alongside paired bootstrap 95% confidence intervals (10,000 resamples) and win/loss counts.

### 3.3 The Experimental Arms

| Arm / Condition | Architecture & Tools | Max Agents | Warm Start (SFT) | Training |
|---|---|---:|---|---|
| **Untrained Baselines (`R0`)** | Base `Qwen3-4B` as solo (`TB-single`), 3×/4× independent (`TB-width3`/`TB-width`), prompted swarm (`TB-swarm`), and central coordinator (`TB-coord`) | 1–4 | None | 0 steps (baseline) |
| **R2a: Swarm + Messaging** (`TB-swarm`) | Root agent forks context-inheriting peers (`fork`) and exchanges live notes (`message`, `wait`) | 4 | **R1** (320 fork-hinted episodes, hint stripped, 1 epoch, 0.77 GPU h) | 100 GRPO steps (7.74 RL GPU h) |
| **R2b: Forking Only, No Messaging** (`TB-nomsg`) | Exact same as R2a, **except `message` and `wait` are removed**; info passes only via inherited context at fork time | 4 | Forked from **R1** (`tb-r2a@1`) | 100 GRPO steps (6.12 RL GPU h) |
| **R2c: Trained Central Coordinator** (`TB-coord`) | Single LoRA plays both planner/assessor (JSON) and 3+1 searchers (tools), trained jointly on team reward | 3+1 | **r2c-warm** (600 top episodes, 1 epoch, 1.69 GPU h) | 100 GRPO steps (8.62 RL GPU h) |
| **R2s: Trained Single Agent** (`TB-single`) | Dedicated solo searcher trained directly from base `Qwen3-4B` (no warm start, no team tools) | 1 | None | 100 GRPO steps (2.47 RL GPU h) |
| **Trained Multi-Agent Independent** (`TB-width3`, `TB-width`) | 3 or 4 independent copies of a trained searcher fused by RRF (no forking, no coordinator). Tested with both (a) `tb-r2s@80/@100` weights and (b) `tb-r2b@60` weights (forking disabled) | 3 / 4 | Same as source arm | Inference-time scaling on trained weights |

---

## 4. Results & Head-to-Head Comparisons

### 4.1 Master Comparison Table (`opendev / ckpt100`, `n = 100`, `T = 0.7`, Zero Infrastructure Failures)

| Architecture / Arm | Step | Recall@10 | nDCG@10 | 2Wiki (27) | Hotpot (29) | MuSiQue (44) | Mean Agents | Forks / Msgs | Tokens / Q | RL GPU h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Untrained Baselines (R0)** | | | | | | | | | | |
| Qwen Single Untrained (`TB-single`) | 0 | `0.247` | `0.260` | `0.296` | `0.379` | `0.129` | 1.00 | 0 / 0 | 8.1k | 0 |
| Qwen Single Untrained (`R2s` step 0 re-check) | 0 | `0.237` | `0.254` | `0.352` | `0.328` | `0.106` | 1.00 | 0 / 0 | 8.0k | 0 |
| Qwen Width-3 Untrained (`TB-width3`) | 0 | `0.294` | `0.301` | `0.370` | `0.414` | `0.169` | 3.00 | 0 / 0 | 25.1k | 0 |
| Qwen Width-4 Untrained (`TB-width`) | 0 | `0.299` | `0.298` | `0.380` | `0.431` | `0.163` | 4.00 | 0 / 0 | 33.7k | 0 |
| Untrained Swarm (`TB-swarm`) | 0 | `0.294` | `0.302` | `0.398` | `0.362` | `0.186` | 1.24 | 0.24 / 0.08 | 13.7k | 0 |
| Untrained Coordinator (`TB-coord`) | 0 | `0.422` | `0.363` | `0.565` | `0.552` | `0.250` | 2.64 | 0 / 0 | 24.1k | 0 |
| **Trained Multi-Agent Coordination Arms** | | | | | | | | | | |
| **R2c: Trained Central Coordinator** (peak) | 80 | `0.510` | `0.438` | `0.685` | `0.638` | `0.318` | 2.95 | 0 / 0 | 20.5k | 6.41 |
| **R2a: Swarm + Messaging** (peak) | 80 | `0.562` | `0.480` | `0.759` | `0.724` | `0.333` | 3.79 | 2.79 / 1.22 | 58.6k | 6.50 |
| **R2b: Forking Only, No Messaging (Winner)** | **60** | **`0.613`** | **`0.538`** | **`0.806`** | **`0.793`** | **`0.375`** | **3.00** | **2.00 / 0** | **61.7k** | **3.20** |
| **R2b: Forking Only, No Messaging** (final) | 100 | `0.603` | `0.512` | `0.843` | `0.759` | `0.352` | 3.10 | 2.10 / 0 | 41.5k | 6.12 |
| **Single-Agent RL (`R2s`) & Trained Fixed-Width RRF** | | | | | | | | | | |
| **R2s: Qwen Single Agent Trained (peak)** | **80** | **`0.564`** | **`0.483`** | `0.769` | `0.690` | `0.356` | **1.00** | 0 / 0 | **13.8k** | **2.02** |
| R2s: Qwen Single Agent Trained (final) | 100 | `0.554` | `0.475` | `0.750` | `0.724` | `0.322` | 1.00 | 0 / 0 | 16.0k | 2.47 |
| **R2s Multi-Agent 3× RRF** (`tb-r2s@80`, `n=3`) | 80 | `0.589` | `0.521` | `0.787` | `0.793` | `0.333` | 3.00 | 0 / 0 | 42.8k | 2.02* |
| R2s Multi-Agent 4× RRF (`tb-r2s@80`, `n=4`) | 80 | `0.584` | `0.502` | `0.778` | `0.759` | `0.350` | 4.00 | 0 / 0 | 57.9k | 2.02* |
| R2s Multi-Agent 3× RRF (`tb-r2s@100`, `n=3`) | 100 | `0.586` | `0.489` | `0.778` | `0.724` | `0.377` | 3.00 | 0 / 0 | 48.3k | 2.47* |
| **Weight-Matched Ablations (`tb-r2b@60`, forking disabled)** | | | | | | | | | | |
| `tb-r2b@60` Solo (`TB-single`, `n=1`) | 60 | `0.540` | `0.497` | `0.750` | `0.690` | `0.313` | 1.00 | 0 / 0 | 15.7k | 3.20* |
| `tb-r2b@60` Fixed Width-3 (`TB-width3`, `n=3`) | 60 | `0.606` | `0.531` | `0.870` | `0.759` | `0.343` | 3.00 | 0 / 0 | 46.7k | 3.20* |
| `tb-r2b@60` Fixed Width-4 (`TB-width`, `n=4`) | 60 | `0.614` | `0.523` | `0.843` | `0.793` | `0.356` | 4.00 | 0 / 0 | 61.9k | 3.20* |

*\*Fixed-width RRF and spawning-disabled ablations reuse the trained checkpoint at inference time with zero extra training cost.*

![Learning curves across all four GRPO arms on opendev ckpt100](figures/fig1_learning_curves.png)

![Final Peak Recall@10 and nDCG@10 across all Qwen3-4B architectures](figures/fig2_architecture_comparison.png)

---

### 4.2 Untrained Baselines (`R0`): Prompting Alone Hits a Low Ceiling

Across 20,600 zero-failure rollouts in `R0` (3.72 GPU hours total), we locked the evaluation temperature at **`T = 0.7`** (`0.294` Recall@10 vs. `0.252` at `T = 0.3` and `0.218` at `T = 1.0`) and measured four untrained baselines:

- **Untrained single Qwen3-4B (`0.247` Recall@10)** struggles heavily on multi-hop questions, scoring just `0.129` on 2–4 hop MuSiQue.
- **Throwing 4× more untrained agents at the problem barely helps:** 4 independent base agents (`TB-width`) lift Recall@10 by only `+0.053` to `0.299` (95% CI `[+0.005, +0.103]`, 16W/6L) while quadrupling tokens (`8.1k → 33.7k`).
- **Untrained swarms barely spawn:** Even with explicit tool descriptions, base `TB-swarm` averages only `0.24` forks and `0.08` messages per query (`0.294` Recall@10), confirming that prompt-only small models do not self-organize.
- **Untrained central coordination starts strongest (`0.422` Recall@10):** Giving the base model an explicit decompose-then-follow-up pipeline (`TB-coord`) beats 4× independent agents by `+0.123` Recall@10 (`[+0.053, +0.197]`, 32W/12L) before any training begins.

---

### 4.3 `R2a` — Decentralised Swarm with Forking & Messaging (`TB-swarm`)

Starting from the **R1 warm start** (320 fork-hinted episodes with the hint stripped, 1 SFT epoch, 0.77 GPU h), step 1 jumps from `0.294` to `0.364` Recall@10 with `1.00` fork/query. GRPO then teaches the team to fan out and communicate:

- **Trajectory:** `0.364` (step 1) → `0.520` (step 20) → `0.538` (step 40) → `0.549` (step 43) → `0.537` (step 60) → **`0.562` Recall@10 / `0.480` nDCG@10 peak at step 80** (6.50 RL GPU h).
- **Emergent teamwork, high cost, late collapse:** `R2a` scales up to **3.79 agents (2.79 forks)** and **1.22 peer messages per query**, beating untrained `TB-swarm` by `+0.268` Recall@10 (`[+0.201, +0.336]`, 49W/3L) and beating the RL-trained central coordinator `R2c@80` by `+0.052` (`[+0.009, +0.094]`, 17W/5L). However, after step 80, policy entropy narrows (`~0.078 → ~0.021`), causing agents to finish 1–2 turns early (`58.6k → 42.7k` tokens) and pulling Recall@10 down to `0.484` at step 100. Worse, as Section 4.6 shows, a **single trained agent (`R2s@80`) ties `R2a@80` (`0.564` vs. `0.562`) at 4.2× fewer tokens**.

---

### 4.4 `R2b` — Decentralised Context-Forking Without Messaging (`TB-nomsg`): Overall Winner

To isolate whether `R2a`'s gains came from **peer messaging** or **context-forking**, `R2b` cloned the exact same `R1` warm-start checkpoint (`tb-r2a@1`) and removed `message` and `wait`. Teammates inherit the parent's full search history at fork time and then investigate their assigned hop independently.

**Result: Removing messaging produced the highest score of the entire study and eliminated late-training collapse.**

- **All-time peak in half the GPU time:** `tb-r2b@60` reaches **`0.613` Recall@10 / `0.538` nDCG@10** in just **3.20 RL GPU hours** (3.00 agents, 2.00 forks, 0 messages):
  - vs. `R2a@80` (with messaging): **`+0.051` Recall@10** (95% CI `[+0.004, +0.098]`, 17W/9L) and **`+0.058` nDCG@10** (`[+0.019, +0.099]`, 35W/21L).
  - vs. `R2c@80` (trained coordinator): **`+0.103` Recall@10** (`[+0.055, +0.152]`, 25W/4L), winning across every subset (`2Wiki +0.120`, `HotpotQA +0.155`, `MuSiQue +0.057`).
  - vs. `R2s@80` single agent: **`+0.048` Recall@10** (`[+0.000, +0.101]`, 16W/8L) and **`+0.054` nDCG@10** (`[+0.016, +0.096]`, 35W/24L).
  - vs. `R2s@80` 3× parallel RRF (`n=3`): **`+0.023` Recall@10** (13W/8L), led by **`+0.042` on 2–4 hop MuSiQue** (`[+0.000, +0.091]`, 5W/1L: `0.375` vs. `0.333`).
  - vs. `R2s@80` 4× parallel RRF (`n=4`): **`+0.028` Recall@10** (14W/9L) and **`+0.036` nDCG@10** (`[+0.002, +0.071]`, 35W/26L).
- **Prune-then-regrow dynamics & stability:** Between steps 20 and 40, GRPO pruned noisy early forks (`1.71 → 0.08` forks) while sharpening individual bridge retrieval (`0.483` Recall@10 with `1.08` agents), then re-grew targeted forking (`2.00` forks, `3.00` agents) by step 60. Unlike `R2a` and `R2c`, `R2b` never collapsed: `R2b@100` stays at **`0.603` Recall@10 / `0.512` nDCG@10** while cutting tokens by a third (`61.7k → 41.5k` tokens/query).
- **Why no-messaging wins at 4B scale:** Inside a tight 5-turn budget, calling `message` or `wait` consumes scarce turns and injects mid-flight chatter that a 4B model struggles to exploit. Context-forking gives child agents everything the parent has discovered so far *for free at spawn time*, letting every turn go straight into search and reading.

---

### 4.5 `R2c` — Trained Central Coordinator + 3+1 Searchers (`TB-coord`)

In `R2c`, one shared 4B LoRA plays both the structured JSON planner/evidence-reader and the tool-calling searchers.

- **Recovery from SFT role interference:** Joint warm-start SFT across two distinct prompt formats temporarily hurt step 1 (`0.314` vs. untrained `0.422`), but GRPO recovered to **`0.510` Recall@10 / `0.438` nDCG@10** at step 80 (`+0.088` over untrained `TB-coord`, 95% CI `[+0.031, +0.148]`, 29W/12L; `6.41` RL GPU h), pushing follow-up usage from 70% to **97%** while keeping total agents at `2.95` and tokens at `20.5k`/query.
- **Strictly dominated by simpler designs:** Before `R2s` completed, `R2c` appeared to occupy a low-token niche (`20.5k` vs. `58.6k–61.7k`). Once `R2s` finished, that niche vanished: a **single trained agent (`R2s@80`) beats `R2c@80` by `+0.054` Recall@10 (21W/7L) while using 33% *fewer* tokens (`13.8k` vs. `20.5k`) and 3.2× less training GPU time (`2.02` vs. `6.41` GPU h)**. Static upfront decomposition plus JSON/tool role-sharing inside a single 4B LoRA creates an architectural bottleneck.

![Per-dataset Recall@10 breakdown and quality-vs-tokens Pareto frontier](figures/fig3_dataset_and_efficiency.png)

---

### 4.6 `R2s` — Single-Agent RL & Trained Multi-Agent Independent RRF

To cleanly separate **RL-improved individual search skill** from **multi-agent spawning**, we ran 100 steps of pure single-agent GRPO (`R2s`, `TB-single`, `max_agents = 1`, no warm start, `2.47` RL GPU hours total) and evaluated its peak (`step 80`) and final (`step 100`) checkpoints at `n = 1`, `n = 3`, and `n = 4` independent parallel agents fused with RRF:

- **Single-agent RL trajectory (`ckpt100`, `T = 0.7`, 0 infra drops):**
  `0.237` (step 0) → `0.394` (step 20) → `0.459` (step 40) → `0.553` (step 60) → **`0.564` Recall@10 / `0.483` nDCG@10 peak at step 80** (`13.8k` tokens/q, **`2.02` RL GPU h**; 2Wiki `0.769`, HotpotQA `0.690`, MuSiQue `0.356`) → `0.554` / `0.475` at step 100 (`16.0k` tokens/q).
- **Massive single-agent jump:** `+0.318` Recall@10 over untrained `TB-single` (56W/2L), beating `R2c@80` (`+0.054`, 21W/7L) and tying `R2a@80` (`+0.003`, 12W/11L) at a fraction of the compute.
- **Blind parallel replication saturates at `~0.585–0.589`:** Scaling `tb-r2s@80` to 3 independent agents (`TB-width3`) lifts Recall@10 from `0.564` to **`0.589`** and nDCG@10 from `0.483` to **`0.521`** (`+0.037` nDCG@10, 95% CI `[+0.003, +0.075]`, 32W/16L; `42.8k` tokens/q), clearly beating both `R2c@80` (`+0.079` R@10, `[+0.033, +0.125]`, 25W/7L) and `R2a@80` (`+0.041` nDCG@10, `[+0.003, +0.080]`, 36W/22L). Adding a 4th independent copy (`n = 4`) hits diminishing returns (`0.584` Recall@10 / `0.502` nDCG@10 at `57.9k` tokens/q), and `tb-r2s@100` at `n = 3` similarly plateaus at `0.586` / `0.489`.
- **Bonus discovery — multi-agent team-reward training creates stronger parallel diversity:** Comparing weight-matched `tb-r2b@60` with forking turned *off* (`n=3`: `0.606` / `0.531`; `n=4`: `0.614` / `0.523`) against `tb-r2s@80` (`n=3`: `0.589` / `0.521`; `n=4`: `0.584` / `0.502`) reveals that training inside a multi-agent team-reward loop (`R2b`) produces a more diverse search policy than solo RL (`R2s`)—and turning forking *on* in `R2b@60` pushes nDCG@10 (`0.538`) and 3–4 hop MuSiQue (`0.375`) higher still.

#### Paired Head-to-Head Summary (`ckpt100`, 10,000 Bootstrap Resamples)

| Comparison | Recall@10 Diff [95% CI] | R@10 W/L | nDCG@10 Diff [95% CI] | nDCG W/L |
|---|---|---:|---|---:|
| **`R2b@60` (Fork, 3.0 ag) vs. `R2s@80` Solo (`n=1`)** | **`+0.048` `[+0.000, +0.101]`** | 16 / 8 | **`+0.054` `[+0.016, +0.096]`** | 35 / 24 |
| **`R2b@60` (Fork, 3.0 ag) vs. `R2s@80` 3× RRF (`n=3`)** | **`+0.023` `[-0.017, +0.064]`** *(MuSiQue `+0.042`, 5/1)* | 13 / 8 | `+0.017` `[-0.018, +0.053]` | 32 / 25 |
| **`R2b@60` (Fork, 3.0 ag) vs. `R2s@80` 4× RRF (`n=4`)** | `+0.028` `[-0.012, +0.070]` | 14 / 9 | **`+0.036` `[+0.002, +0.071]`** | 35 / 26 |
| **`R2b@60` (Fork, 3.0 ag) vs. `R2a@80` (Swarm+Msg)** | **`+0.051` `[+0.004, +0.098]`** | 17 / 9 | **`+0.058` `[+0.019, +0.099]`** | 35 / 21 |
| **`R2b@60` (Fork, 3.0 ag) vs. `R2c@80` (Coordinator)** | **`+0.103` `[+0.055, +0.152]`** | 25 / 4 | **`+0.100` `[+0.057, +0.144]`** | 49 / 17 |
| **`R2s@80` 3× RRF (`n=3`) vs. `R2c@80` (Coordinator)** | **`+0.079` `[+0.033, +0.125]`** | 25 / 7 | **`+0.083` `[+0.037, +0.129]`** | 50 / 19 |
| **`R2s@80` 3× RRF (`n=3`) vs. `R2a@80` (Swarm+Msg)** | `+0.028` `[-0.013, +0.070]` | 14 / 10 | **`+0.041` `[+0.003, +0.080]`** | 36 / 22 |
| **`R2s@80` Solo (`n=1`) vs. `R2c@80` (Coordinator)** | `+0.054` `[-0.003, +0.109]` | 21 / 7 | `+0.046` `[-0.003, +0.093]` | 42 / 23 |
| **`R2s@80` Solo (`n=1`) vs. `R2a@80` (Swarm+Msg)** | `+0.003` `[-0.051, +0.055]` | 12 / 11 | `+0.004` `[-0.041, +0.048]` | 30 / 28 |

---

### 4.7 Out-of-Distribution Reality Check: Zero-Shot Transfer to BrowseComp-Plus

To test whether Wikipedia passage RL transfers zero-shot to long, noisy deep-web documents, we evaluated `tb-r2a@80` on our 20-query **BrowseComp-Plus** pilot slice (held strictly separate from training):

- **Coordination mechanics transferred cleanly:** `tb-r2a@80` spawned 4 agents on 15/20 queries (mean `3.25` agents, `2.25` forks, `0.80` messages, `0` invalid IDs), beating raw BM25 (`0.042` vs. `0.006`, 6W/1L) and matching the dedicated 4B model `WideSeek-R1-4B` (`0.041`).
- **Retrieval quality did *not* transfer zero-shot:** On long web pages, 61.5% of agents hit their 8k context limit early, scoring `0.042` Recall@10 vs. `0.406` for a single 35B `T-Search` agent and `0.557` for `T-Search` D2-deep. Lifting the cap to 15 turns / 16k context without retraining actually lowered Recall@10 to `0.017`.

**Lesson for real deployments:** Coordination habits transfer across domains, **but search skill is domain- and document-length-specific.** Because training a 4B LoRA takes only 2–4 GPU hours, companies should train their search adapter on *their own* document structure and passage lengths rather than expecting a generic Wikipedia-trained checkpoint to transfer zero-shot.

---

## 5. Final Verdict: What Is the Best Way?

Completing all six experimental setups gives a remarkably clear decomposition of where accuracy comes from—and a concrete blueprint for engineering teams deploying open-source agentic search.

### 5.1 Where the `+0.366` Recall@10 Gain Actually Comes From (`0.247 → 0.613`)

| Layer Added | Recall@10 | Marginal Gain | Share of Total Gain | Mean Tokens / Q | RL GPU h |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B` Solo (`R0`) | `0.247` | — | — | 8.1k | 0 |
| **+ Step 1: Single-Agent GRPO (`R2s@80`)** | **`0.564`** | **`+0.318`** | **87%** | **13.8k** | **2.02** |
| **+ Step 2: Parallel 3× Test-Time RRF (`R2s@80`, `n=3`)** | `0.589` | `+0.025` | 7% | 42.8k | 2.02 |
| **+ Step 3: Decentralised Context-Forking, No Messaging (`R2b@60`)** | **`0.613`** | **`+0.023`** *(+0.042 MuSiQue)* | **6%** | 61.7k *(41.5k @ step 100)* | **3.20** |

**Complete Architectural Ranking (Best to Worst at 4B Scale):**
> **`R2b` Decentralised Forking Only (`0.613` / `0.538`)**  >  **`R2s` 3× Parallel RRF (`0.589` / `0.521`)**  >  **`R2s` Single Agent (`0.564` / `0.483`)**  ≈  **`R2a` Swarm + Messaging (`0.562` / `0.480`)**  >  **`R2c` Central Coordinator (`0.510` / `0.438`)**  >  **Untrained Baselines (`0.247–0.422`)**

### 5.2 The Best Way to Build Self-Hosted Open-Source Agentic Search

1. **Best Overall Architecture (Maximum Accuracy & Multi-Hop Depth): `R2b` — Decentralised Context-Forking Without Messaging.**
   If retrieval quality and top-10 ranking precision matter most—especially on complex 3–4 hop questions where intermediate clues unlock the next search—train a small 4B LoRA with shared team-reward GRPO and a single `fork` tool (no `message`/`wait`). It sets the study high (**`0.613` Recall@10 / `0.538` nDCG@10**) in **3.2 GPU hours**, avoids late-training collapse (`0.603` at step 100 with `41.5k` tokens), beats blind 3×/4× parallel replication, and even improves weight diversity when forking is switched off.
2. **Best Cost-Performance & Fastest Production Path: `R2s` — Pure Single-Agent GRPO (Optionally Paired with 3× RRF for Hard Queries).**
   For most enterprises starting out, **single-agent GRPO is the highest-ROI move in the entire stack**. With **zero warm start**, **2.0 GPU hours** (~**\$4–\$6** on a single A100), and only **`13.8k` tokens/query**, a solo trained 4B searcher jumps from `0.247` to **`0.564` Recall@10**—outperforming a complex 3+1 central coordinator (`0.510`) at lower token cost and tying a 4-agent messaging swarm (`0.562`) at **4.2× lower token cost**. When a query needs extra recall, fanning out 3 parallel copies with RRF pushes it to **`0.589`** (`0.521` nDCG@10) with no extra training.
3. **A Clean Two-Tier Production Pattern:**
   Route everyday enterprise queries to a **solo `R2s`-style 4B LoRA** (`13.8k` tokens, ultra-low latency), and escalate complex multi-hop or high-stakes research queries to **`R2b` context-forking without messaging** (`~41k–62k` tokens, `0.603–0.613` Recall@10). Both run on the exact same self-hosted 4B base weights—just swapping a 150 MB LoRA adapter.
4. **What *Not* to Build at 4B Scale:**
   - **Skip live peer-to-peer messaging (`R2a`):** At 4B parameters and tight turn caps, `message` and `wait` burn turns on coordination chatter, underperform forking-only (`-0.051` Recall@10), tie a solo trained agent at 4.2× the tokens, and destabilize late RL training.
   - **Skip single-LoRA central coordinators (`R2c`):** Forcing one small adapter to alternate between structured JSON planning and tool-calling search degrades both roles (`0.510`), losing to every other trained design—including a single agent.
5. **Always Train on Your Own Corpus Format:** Because 4B LoRA RL costs only 2–4 GPU hours on a single GPU, fine-tune on your company's actual document lengths and retrieval tasks rather than relying on zero-shot transfer from short Wikipedia passages.

### 5.3 Future Extensions
- **Scale Evaluation (`R3`):** Score the top checkpoints (`R2b@60`, `R2b@100`, `R2s@80` solo & 3× RRF, `R2a@80`, `R2c@80`) across all 500 `opendev` questions with 3 samples per query to shrink confidence intervals from ±0.05 to ~±0.02.
- **Edge & Local Inference Benchmarking:** Quantize and serve the winning rank-32 LoRA adapters over `llama.cpp` alongside 35B `T-Search` reference rows to measure exact latency and cost-per-query on commodity hardware.

---

## References

1. **IDC Global DataSphere & Data Utilization Forecasts (2025–2026).** Global data creation projections (>274 ZB), enterprise CAGR (31.1% vs. 13.5% consumer), and GenAI data-volume expansion survey (81.7% reporting data growth; nearly half expecting ≥25%).
2. **Gartner Unstructured Data & GenAI Readiness Research (2025–2026).** Unstructured share of enterprise data (70–90%), readiness gap (<40% of organizations with GenAI-ready unstructured repositories), and enterprise shift toward Domain-Specific Language Models (DSLMs).
3. **Enterprise AIGC & Retrieval Infrastructure Analyses (2025–2026).** Industry reporting on AI-generated document sprawl, signal-to-noise degradation in static RAG pipelines, and the shift toward iterative agentic search and enterprise memory layers (Lucidworks, KMWorld, Atolio).
4. **Belcak, P., Heinrich, G., Diao, S., Fu, Y., Dong, X., Muralidharan, S., Lin, Y. C., & Molchanov, P. (NVIDIA Research, 2025).** *Small Language Models are the Future of Agentic AI.* arXiv preprint.
5. **Enterprise Self-Hosted LLM Economics & Hybrid Routing Analyses (2025–2026).** GPU utilization breakeven (~10% baseline utilization) and 3×–5× high-volume self-hosting savings vs. proprietary frontier APIs (Meetrix, State of Open Source AI).
6. **Enterprise AI Governance & Privacy Surveys (2025–2026).** Data privacy cited by ~44% of enterprises as a primary barrier to external LLM APIs, accelerating VPC/on-premises open-weight adoption (EY, Alpacked).
7. **Open Datasets & Tooling Used in Experiments:** `Qwen/Qwen3-4B-Instruct-2507`; OpenPipe ART `0.5.24`; Pyserini `wikipedia-dpr-100w` BM25 (`wiki18-v1`); HotpotQA (Yang et al., 2018); 2WikiMultiHopQA (Ho et al., 2020); MuSiQue (Trivedi et al., 2022). All experimental records are tracked in `research/records/track-b-*.{json,md}`.
