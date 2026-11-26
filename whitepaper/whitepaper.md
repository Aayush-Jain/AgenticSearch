# Small Open-Source Search Swarms: Training 4B Agents with Reinforcement Learning for Multi-Hop Retrieval

**Status:** Working Whitepaper (v0.1 — `R2a`, `R2b`, `R2c`, untrained baselines, and weight-matched ablations complete; dedicated single-agent RL `R2s` and trained multi-agent fixed-width runs underway, marked `[TBD]` where pending)  
**Date:** November 2026  
**Repository:** [AgenticSearch](https://github.com/Aayush-Jain/AgenticSearch)

---

## Executive Summary

Generative AI has made creating documents nearly free. Every meeting, code review, customer call, and project update now produces summaries, memos, drafts, and synthetic records. As internal document counts explode, simple one-shot search ("grab five vector chunks and answer") breaks down—especially when a real question requires connecting facts across several documents.

At the same time, companies are hitting a wall with proprietary frontier APIs. Running multi-step search agents through commercial LLMs multiplies token bills, sends sensitive internal knowledge off-premises, and locks teams into external vendors. The clear direction of the industry is **self-hosted, open-weight small language models (SLMs)** trained for specific enterprise workflows.

This whitepaper tests a practical question: **Can a small, 4-billion-parameter open-source model (`Qwen3-4B-Instruct-2507`) be trained with lightweight reinforcement learning (LoRA + GRPO) to act as an effective multi-hop search system—and which agent architecture works best?**

On a controlled open-Wikipedia multi-hop retrieval benchmark (21M passages; HotpotQA, 2WikiMultiHopQA, and MuSiQue) using **under 9 GPU hours per arm on a single A100**, we compare six setups:

1. **Untrained Qwen3-4B Single Agent** (`0.247` Recall@10) and untrained multi-agent baselines (`0.294–0.422`).
2. **R2a — Decentralised Swarm with Forking & Messaging** (`TB-swarm`): peaks at **`0.562` Recall@10** (`0.480` nDCG@10) at step 80 (+128% over untrained single agent).
3. **R2b — Decentralised Swarm with Context-Forking Only, No Messaging** (`TB-nomsg`): **highest score so far at `0.613` Recall@10 (`0.538` nDCG@10)** at step 60 in just **3.2 RL GPU hours**, beating both R2a (+0.051, statistically significant) and R2c (+0.103, statistically significant), and staying stable through step 100 (`0.603`).
4. **R2c — Trained Central Coordinator + 3+1 Searchers** (`TB-coord`): peaks at **`0.510` Recall@10** (`0.438` nDCG@10) at step 80—trailing decentralised swarms on recall, **but using 2.9× fewer tokens** (`20.5k` vs. `58.6k–61.7k` tokens/query).
5. **Trained Qwen3-4B Single Agent** (`R2s`, `TB-single` — *underway*): already climbed from `0.237` (step 0) to **`0.553` Recall@10** at step 60 in just **1.51 GPU hours**, still rising (`[TBD]` for steps 80–100 and peak).
6. **Trained Qwen3-4B Multi-Agent Independent RRF** (*weight-matched ablation complete; `R2s`-based run underway*): disabling forking on the trained `R2b@60` weights and running 3 or 4 independent copies reaches **`0.606` (`n=3`)** and **`0.614` (`n=4`)** Recall@10—nearly tying forked `R2b@60` (`0.613`). Final compute-matched `tb-r2s@best` multi-agent runs (`n=3, 4`) are `[TBD]` pending `R2s` completion.

**Key takeaway:** With less than a workday on a single GPU and a 65M-parameter LoRA adapter (~1.6% of model weights), an open 4B model more than **doubles** its multi-hop retrieval accuracy (`0.247 -> 0.613` Recall@10). At 4B scale, **context-forking without live peer messaging (`R2b`) beats both peer-messaging swarms (`R2a`) and central coordinators (`R2c`)**, while a trained central coordinator (`R2c`) offers the tightest token budget. The underway `R2s` single- and multi-agent runs will settle the final question: how much of `R2b`'s gain comes from dynamic context-forking versus simply training a stronger 4B solo searcher and running it in parallel.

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
4. **Low-Cost Specialization via LoRA + RL:** As our experiments demonstrate, specializing a 4B open model does not require a frontier training cluster. A **rank-32 LoRA adapter** updates only **~65M parameters (~1.6% of the 4B model)**, fits on a single A100 GPU, trains in **3 to 9 GPU hours** (roughly **\$5–\$20** in cloud compute), and produces an ~150 MB checkpoint that can be served locally with `vLLM` or `llama.cpp`.

---

## 2. Hypothesis

Our central thesis (**H0**) is simple:

> **Core Hypothesis:** Complex multi-hop questions require covering more search paths and evidence than a single small agent's context window and turn budget can reliably handle. Training a 4B open-source model with reinforcement learning to coordinate multiple search agents should recover significantly more gold evidence than a single agent—and more than running the same number of independent agents—at comparable compute.

Earlier laptop pilots (**Track A**, using 35B `T-Search` searchers and an untrained `Qwen3-4B` coordinator on BrowseComp-Plus) gave us two clear signals that shaped this study:
- Running multiple agents clearly beat one agent (`+0.126` to `+0.152` Recall@10).
- **However, untrained coordination barely beat independent parallel agents (`+0.02` to `+0.05` Recall@10), and no untrained open model ever spawned teammates on its own.** Prompting alone wasn't enough—**RL training was the missing lever.**

To test this cleanly in **Track B**, we broke the hypothesis into four concrete questions:

| ID | Question Tested | Comparison |
|---|---|---|
| **Q1 (RL Value)** | Does lightweight GRPO RL dramatically improve a 4B open model on multi-hop search? | Trained arms (`R2a`, `R2b`, `R2c`, `R2s`) vs. untrained `Qwen3-4B` baselines (`R0`) |
| **Q2 (Decentralised vs. Centralised)** | At the same model size (4B), agent cap (≤4), and GPU budget, does a **decentralised swarm** that forks teammates mid-flight beat a **trained central coordinator**? | `R2a` & `R2b` vs. `R2c` |
| **Q3 (Role of Peer Messaging)** | Does live peer-to-peer messaging (`message`/`wait`) add unique evidence beyond **context-forking alone**? | `R2a` (fork + message) vs. `R2b` (fork only, no messaging) |
| **Q4 (Forking vs. Stronger Solo + Width)** | Does dynamic mid-flight forking actually beat training a **single 4B agent** (`R2s`) and running it solo or as `n` independent parallel copies fused with RRF? | `R2b` vs. `R2s` (`n=1`) and trained fixed-width RRF (`n=3, 4`) |

---

## 3. Experimental Design

Everything in Track B is designed for **apples-to-apples fairness**: every arm uses the exact same base model, LoRA rank, search engine, corpus, training pool, reward formula, turn/context caps, and evaluation slice.

### 3.1 Model, Corpus, and Datasets (100% Open Data)

| Component | Exact Specification |
|---|---|
| **Base Model** | `Qwen/Qwen3-4B-Instruct-2507` (4B dense, non-thinking mode—avoids multi-turn thinking-token template drops) |
| **Trainable Adapter** | bf16 LoRA, rank `r = 32`, `alpha = 64` (~65M trainable parameters, ~1.6% of base model) |
| **Corpus (`wiki18-v1`)** | 2018-12-20 Wikipedia split into **21,015,324** DPR 100-word passages, indexed with Pyserini **BM25** (no vector DB—pure keyword retrieval so gains come from agent query formulation and reasoning) |
| **Training Pool (`opentrain`)** | 5,000 open multi-hop questions (2,500 MuSiQue, 1,500 2WikiMultiHopQA, 1,000 HotpotQA). Filtered in `R0` (20,000 base rollouts) to the **1,449 questions** where the base swarm succeeded 10–90% of the time (so GRPO has clean reward variance) |
| **Held-Out Evaluation (`opendev / ckpt100`)** | 500 held-out dev questions (never seen during SFT or RL). Checkpoint curve evaluation uses the fixed 100-question `ckpt100` slice: **44 MuSiQue** (2–4 hops), **27 2WikiMultiHopQA**, and **29 HotpotQA** |
| **Data Hygiene** | Strictly open datasets (CC BY / Apache-2.0 / CC BY-SA). BrowseComp-Plus is never used for training or tuning; it appears only in a separate zero-shot OOD check (Section 4.6) |

### 3.2 Agent Environment, Reward, and GRPO Training Setup

- **Tools & Caps:** Every search agent runs inside our gateway with a strict budget of **5 turns** (4 free turns + 1 forced final `report_helpful_ids` turn), **8,192-token context**, and **512 output tokens per turn**. `search` runs up to 4 BM25 queries at once (returning 10 snippets each with six-digit passage IDs and already-seen masking); `read` fetches full passages.
- **Fusion (`fusion: all`):** Every multi-agent setup combines all agents' reported passage IDs using **Reciprocal Rank Fusion (RRF, `k = 60`, top 10)**.
- **Shared Team Reward:**
  $$\text{Reward} = \text{Team Recall@10} - 0.1 \times (\text{malformed tool-call rate})$$
  Every agent in an episode receives the **same team reward**. No token or latency penalty is added—the hard 5-turn and 8k-context caps bound compute naturally.
- **RL Algorithm & Hardware:** **GRPO** via **OpenPipe ART 0.5.24** (`LocalBackend` sharing one **NVIDIA A100-SXM4-80GB** between `vLLM` rollouts at 60% VRAM and the PyTorch LoRA trainer). Each step runs **8 questions × 4 team attempts = 32 episodes** at training temperature `T = 1.0`, learning rate `5e-6`. Only each agent's *own* generated tokens enter the loss; tool outputs, prompts, and received messages are masked out.
- **Evaluation Protocol:** Every 20 steps, the checkpoint is evaluated on `ckpt100` (`n = 100`, `T = 0.7`, locked by R0's sweep). On 100 questions, a single checkpoint carries roughly ±0.05 sampling noise, so we track full curves, paired bootstrap 95% confidence intervals (10,000 resamples), and win/loss counts.

### 3.3 The Experimental Arms

| Arm / Condition | Architecture & Tools | Max Agents | Warm Start (SFT) | Status |
|---|---|---:|---|---|
| **Untrained Single** (`R0: TB-single`) | 1 base `Qwen3-4B` searcher (`search`, `read`, `report`) | 1 | None | **Done** |
| **Untrained Width-3 / 4** (`TB-width3`, `TB-width`) | 3 or 4 independent base searchers on the raw question, fused by RRF | 3 / 4 | None | **Done** |
| **Untrained Swarm** (`R0: TB-swarm`) | Base model with `fork`, `message`, `wait` tools (prompted only) | 4 | None | **Done** |
| **Untrained Coordinator** (`R0: TB-coord`) | Base 4B plans ≤3 foci, dispatches searchers, reads top-5 passages, adds ≤1 follow-up | 3+1 | None | **Done** |
| **R2a: Swarm + Messaging** (`TB-swarm`) | Root agent forks context-inheriting peers (`fork`) and exchanges live notes (`message`, `wait`) | 4 | **R1** (320 fork-hinted episodes, hint stripped, 1 epoch, 0.77 GPU h) | **Done** (100 steps) |
| **R2b: Forking Only, No Messaging** (`TB-nomsg`) | Exact same as R2a, **except `message` and `wait` are removed**; info passes only via inherited context at fork time | 4 | Forked from **R1** (`tb-r2a@1`) | **Done** (100 steps) |
| **R2c: Trained Central Coordinator** (`TB-coord`) | Single LoRA plays both planner/assessor (JSON) and 3+1 searchers (tools), trained jointly on team reward | 3+1 | **r2c-warm** (600 top episodes, 1 epoch, 1.69 GPU h) | **Done** (100 steps) |
| **R2s: Trained Single Agent** (`TB-single`) | Dedicated solo searcher trained directly with 100 GRPO steps (no warm start needed) | 1 | None | **Underway** (step 60 eval done; steps 80–100 `[TBD]`) |
| **Trained Multi-Agent Independent** (`TB-width3`, `TB-width`) | 3 or 4 independent copies of a trained searcher fused by RRF (no forking, no coordinator). Tested with (a) `tb-r2b@60` weights and (b) `tb-r2s@best` weights | 3 / 4 | Same as source arm | **`tb-r2b@60` Done; `tb-r2s@best` `[TBD]`** |

---

## 4. Results & Comparisons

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
| **Completed Trained Multi-Agent Arms** | | | | | | | | | | |
| **R2c: Trained Central Coordinator** (peak) | 80 | `0.510` | `0.438` | `0.685` | `0.638` | `0.318` | 2.95 | 0 / 0 | **20.5k** | 6.41 |
| **R2a: Swarm + Messaging** (peak) | 80 | `0.562` | `0.480` | `0.759` | `0.724` | `0.333` | 3.79 | 2.79 / 1.22 | 58.6k | 6.50 |
| **R2b: Forking Only, No Messaging (peak)** | **60** | **`0.613`** | **`0.538`** | **`0.806`** | **`0.793`** | **`0.375`** | **3.00** | **2.00 / 0** | **61.7k** | **3.20** |
| **R2b: Forking Only, No Messaging** (final) | 100 | `0.603` | `0.512` | `0.843` | `0.759` | `0.352` | 3.10 | 2.10 / 0 | 41.5k | 6.12 |
| **Weight-Matched Ablations (`tb-r2b@60`, forking disabled)** | | | | | | | | | | |
| `tb-r2b@60` Solo (`TB-single`, `n=1`) | 60 | `0.540` | `0.497` | `0.750` | `0.690` | `0.313` | 1.00 | 0 / 0 | 15.7k | 3.20* |
| `tb-r2b@60` Fixed Width-3 (`TB-width3`, `n=3`) | 60 | `0.606` | `0.531` | `0.870` | `0.759` | `0.343` | 3.00 | 0 / 0 | 46.7k | 3.20* |
| `tb-r2b@60` Fixed Width-4 (`TB-width`, `n=4`) | 60 | `0.614` | `0.523` | `0.843` | `0.793` | `0.356` | 4.00 | 0 / 0 | 61.9k | 3.20* |
| **Single-Agent RL & Trained Multi-Agent Controls (Underway)** | | | | | | | | | | |
| **R2s: Qwen Single Agent Trained** *(interim)* | 60 | `0.553` | `0.460` | `0.750` | `0.690` | `0.343` | 1.00 | 0 / 0 | 15.6k | 1.51 |
| **R2s: Qwen Single Agent Trained** *(final/peak)* | `80–100` | **`[TBD]`** | **`[TBD]`** | `[TBD]` | `[TBD]` | `[TBD]` | 1.00 | 0 / 0 | `[TBD]` | `[TBD]` |
| **Qwen Multi-Agent Trained (`tb-r2s@best`, `n=3`)** | `best` | **`[TBD]`** | **`[TBD]`** | `[TBD]` | `[TBD]` | `[TBD]` | 3.00 | 0 / 0 | `[TBD]` | `[TBD]` |
| **Qwen Multi-Agent Trained (`tb-r2s@best`, `n=4`)** | `best` | **`[TBD]`** | **`[TBD]`** | `[TBD]` | `[TBD]` | `[TBD]` | 4.00 | 0 / 0 | `[TBD]` | `[TBD]` |

*\*Weight-matched ablations reuse the `tb-r2b@60` adapter (3.20 RL GPU h + 0.77 h R1 warm start) at inference time with `fork` disabled.*

![Learning curves across GRPO steps on opendev ckpt100](figures/fig1_learning_curves.png)

![Peak Recall@10 and nDCG@10 across architectures](figures/fig2_architecture_comparison.png)

---

### 4.2 Untrained Baselines (`R0`): Prompting Alone Hits a Low Ceiling

Across 20,600 zero-failure rollouts in `R0` (3.72 GPU hours total), we locked the evaluation temperature at **`T = 0.7`** (`0.294` Recall@10 vs. `0.252` at `T = 0.3` and `0.218` at `T = 1.0`) and measured four untrained baselines:

- **Untrained single Qwen3-4B (`0.247` Recall@10)** struggles heavily on multi-hop questions, scoring just `0.129` on 2–4 hop MuSiQue.
- **Throwing 4× more untrained agents at the problem barely helps:** 4 independent base agents (`TB-width`) lift Recall@10 by only `+0.053` to `0.299` (95% CI `[+0.005, +0.103]`, 16W/6L) while quadrupling tokens (`8.1k -> 33.7k`).
- **Untrained swarms barely spawn:** Even with explicit tool descriptions, base `TB-swarm` averages only `0.24` forks and `0.08` messages per query (`0.294` Recall@10), confirming **H4** that prompt-only small models do not self-organize.
- **Untrained central coordination starts strongest (`0.422` Recall@10):** Giving the base model an explicit decompose-then-follow-up pipeline (`TB-coord`) beats 4× independent agents by `+0.123` Recall@10 (`[+0.053, +0.197]`, 32W/12L) before any training begins.

---

### 4.3 `R2a` — Decentralised Swarm with Forking & Messaging (`TB-swarm`)

Starting from the **R1 warm start** (320 fork-hinted episodes with the hint stripped, 1 SFT epoch, 0.77 GPU h), step 1 immediately jumps from `0.294` to `0.364` Recall@10 with `1.00` fork/query. GRPO then rapidly teaches the team to fan out and coordinate:

- **Trajectory:** `0.364` (step 1) → `0.520` (step 20) → `0.538` (step 40) → `0.549` (step 43) → `0.537` (step 60) → **`0.562` Recall@10 / `0.480` nDCG@10 peak at step 80** (6.50 RL GPU h).
- **Genuine emergent teamwork:** Rather than collapsing into silent independent agents, `R2a` scales up to **3.79 agents (2.79 forks)** and **1.22 peer messages per query**, beating untrained `TB-swarm` by **`+0.268` Recall@10** (`[+0.201, +0.336]`, 49W/3L) and beating the RL-trained central coordinator `R2c@80` by **`+0.052` Recall@10** (`[+0.009, +0.094]`, 17W/5L) at matched step and GPU hours (`6.50` vs. `6.41` GPU h).
- **Late-stage entropy compression:** After step 80, policy entropy drops sharply (`~0.078 -> ~0.021`), causing agents to stop searching 1–2 turns early (`58.6k -> 42.7k` tokens) and pulling Recall@10 down to `0.512` (step 98) and `0.484` (step 100), triggering the automatic stop rule.

---

### 4.4 `R2b` — Decentralised Context-Forking Without Messaging (`TB-nomsg`): The Surprise Winner

To isolate whether `R2a`'s gains came from **peer messaging** or **context-forking**, `R2b` cloned the exact same `R1` warm-start checkpoint (`tb-r2a@1`) and removed `message` and `wait`. Teammates inherit the parent's full search history at fork time and then investigate their assigned hop independently.

**Result: Removing messaging did not hurt—it produced the highest score of the entire study and eliminated late-training collapse.**

- **All-time peak in half the GPU time:** `tb-r2b@60` reaches **`0.613` Recall@10 / `0.538` nDCG@10** in just **3.20 RL GPU hours** (3.00 agents, 2.00 forks, 0 messages):
  - vs. `R2a@80` (with messaging): **`+0.051` Recall@10** (95% CI `[+0.004, +0.098]`, 17W/9L) and **`+0.058` nDCG@10** (`[+0.019, +0.099]`, 35W/21L).
  - vs. `R2c@80` (trained coordinator): **`+0.103` Recall@10** (`[+0.055, +0.152]`, 25W/4L), winning on every single subset (`2Wiki +0.120`, `HotpotQA +0.155`, `MuSiQue +0.057`).
  - vs. untrained `TB-single`: **`+0.366` Recall@10** (64W/0L).
- **Prune-then-regrow dynamics:** Between steps 20 and 40, GRPO *pruned* noisy early forks (`1.71 -> 0.08` forks) while sharply improving single-agent bridge retrieval (`0.483` Recall@10 with `1.08` agents). Between steps 40 and 60, GRPO *re-grew* disciplined, targeted forking (`2.00` forks, `3.00` agents) and held it steadily through step 100.
- **No late collapse & better token efficiency at step 100:** Unlike `R2a` and `R2c` (both collapsing to `~0.485` at step 100), `R2b@100` stays at **`0.603` Recall@10 / `0.512` nDCG@10** while trimming inference tokens by a third (`61.7k -> 41.5k` tokens/query).
- **Why no-messaging wins at 4B scale:** Inside a tight 5-turn budget, calling `message` or `wait` consumes scarce turns and injects noisy mid-flight chatter that a 4B model struggles to exploit. Context-forking gives child agents everything the parent has discovered so far *for free at spawn time*, letting every turn go straight into search and reading.

---

### 4.5 `R2c` — Trained Central Coordinator + 3+1 Searchers (`TB-coord`)

In `R2c`, one shared 4B LoRA plays both the structured JSON planner/evidence-reader and the tool-calling searchers.

- **SFT interference followed by steady GRPO recovery:** Joint warm-start SFT across two distinct prompt formats temporarily hurt step 1 (`0.314` vs. untrained `0.422`), but GRPO recovered quickly and climbed monotonically to **`0.510` Recall@10 / `0.438` nDCG@10** at step 80 (`+0.088` over untrained `TB-coord`, 95% CI `[+0.031, +0.148]`, 29W/12L; `6.41` RL GPU h).
- **Learned two-wave discipline:** RL pushed the coordinator to trigger its evidence-guided follow-up searcher on **97% of queries** (up from 70% untrained) while keeping total agents compact at `2.95` (~1.98 first-wave + 0.97 follow-up), lifting MuSiQue from `0.250` to `0.318`.
- **Lower ceiling, much lower inference cost:** `R2c@80` trails `R2a@80` by `-0.052` and `R2b@60` by `-0.103` Recall@10, likely because static upfront planning lacks mid-flight context inheritance and a single 4B LoRA suffers mild capacity interference between JSON planning and tool calling. **However, `R2c@80` uses only `20.5k` tokens/query—2.9× fewer than `R2a@80` (`58.6k`) and 3.0× fewer than `R2b@60` (`61.7k`).** For latency- or cost-constrained deployments, a trained central coordinator sits in a distinct efficiency niche.

![Per-dataset Recall@10 breakdown and quality-vs-tokens frontier](figures/fig3_dataset_and_efficiency.png)

---

### 4.6 Single-Agent RL (`R2s`) & Trained Multi-Agent Width Controls *(Underway)*

A crucial scientific question immediately emerged from `R2b`'s breakthrough: **How much of `R2b`'s jump from `0.247` to `0.613` came from dynamic mid-flight forking, versus RL simply turning `Qwen3-4B` into a much better individual searcher?**

To answer this rigorously, we designed two complementary controls:

#### (a) Completed Weight-Matched Ablation (`tb-r2b@60` with Forking Disabled)
We took the exact `tb-r2b@60` adapter, stripped its `fork` tool at inference time, and ran it as 1, 3, or 4 independent searchers fused by RRF:

| Mode (all using `tb-r2b@60` weights) | Agents | Recall@10 | nDCG@10 | MuSiQue | Tokens / Q |
|---|---:|---:|---:|---:|---:|
| Solo (`TB-single`, no forking) | 1.00 | `0.540` | `0.497` | `0.313` | 15.7k |
| Independent Width-3 (`TB-width3`, no forking) | 3.00 | `0.606` | `0.531` | `0.343` | 46.7k |
| Independent Width-4 (`TB-width`, no forking) | 4.00 | `0.614` | `0.523` | `0.356` | 61.9k |
| **Native `R2b@60` (Mid-flight Forking)** | **3.00** | **`0.613`** | **`0.538`** | **`0.375`** | **61.7k** |

**What this already reveals:**
1. **Individual search skill is a massive driver:** Even with forking turned off, one `tb-r2b@60` agent jumps from `0.247` (untrained) to **`0.540` Recall@10** (`+0.293`) at just `15.7k` tokens/query.
2. **Parallel width + trained searcher nearly matches forking overall, while forking leads on the hardest multi-hop queries:** At equal 3-agent width, independent `TB-width3` scores `0.606` vs. forked `0.613` overall (`+0.007` edge for forking, and `+0.007` on nDCG@10), with forking's clearest advantage on 2–4 hop **MuSiQue** (`0.375` vs. `0.343`, `+0.032`), where passing discovered bridge entities from parent to child matters most.

#### (b) Dedicated Single-Agent RL (`R2s`) & Trained Multi-Agent Runs (`tb-r2s@best`, `n=3, 4`) — *Placeholders for Ongoing Runs*

To remove any warm-start or multi-agent training confounder, **`R2s`** trains a pure single-agent `Qwen3-4B` searcher (`TB-single`, `max_agents = 1`, no warm start) for 100 GRPO steps on the exact same training pool, reward, and hardware, followed by evaluating its best checkpoint at `n = 1`, `n = 3`, and `n = 4` independent agents:

| Checkpoint / Evaluation | Status | Recall@10 | nDCG@10 | 2Wiki | Hotpot | MuSiQue | Tokens / Q | RL GPU h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R2s` step 0 (base check) | Done | `0.237` | `0.254` | `0.352` | `0.328` | `0.106` | 8.0k | 0.05 |
| `R2s` step 20 | Done | `0.394` | `0.360` | `0.454` | `0.535` | `0.265` | 9.7k | 0.49 |
| `R2s` step 40 | Done | `0.459` | `0.423` | `0.639` | `0.586` | `0.265` | 10.1k | 1.00 |
| `R2s` step 60 *(latest eval)* | Done | **`0.553`** | **`0.460`** | `0.750` | `0.690` | `0.343` | 15.6k | **1.51** |
| `R2s` step 80 | *Underway* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `R2s` step 100 | *Underway* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`tb-r2s@best` Solo (`n=1`)** | *Pending* | **`[TBD]`** | **`[TBD]`** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`tb-r2s@best` Multi-Agent (`TB-width3`, `n=3`)** | *Pending* | **`[TBD]`** | **`[TBD]`** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`tb-r2s@best` Multi-Agent (`TB-width`, `n=4`)** | *Pending* | **`[TBD]`** | **`[TBD]`** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

**Interim signal:** Even at step 60—after just **1.51 GPU hours**—a single trained 4B agent (`0.553` Recall@10) already surpasses the RL-trained 3+1 central coordinator (`R2c@80`, `0.510`) and approaches the 4-agent messaging swarm (`R2a@80`, `0.562`) at nearly **one-quarter of the tokens** (`15.6k` vs. `58.6k`), with a steep positive slope (`+0.1015` per 20 steps).

> **Placeholder — Final Head-to-Head Verdict (`[TBD]` once `R2s` completes):**
> - Paired bootstrap `R2b@60` (3.00 forked agents, `0.613`) vs. `tb-r2s@best` solo (`n=1`): `[TBD — diff, 95% CI, W/L]`
> - Paired bootstrap `R2b@60` (3.00 forked agents, `0.613`) vs. `tb-r2s@best` multi-agent (`n=3` & `n=4` independent RRF): `[TBD — diff, 95% CI, W/L]`
> - Paired bootstrap `tb-r2s@best` multi-agent (`n=3`) vs. `R2a@80` (`0.562`) and `R2c@80` (`0.510`): `[TBD — diff, 95% CI, W/L]`

---

### 4.7 Out-of-Distribution Reality Check: Zero-Shot Transfer to BrowseComp-Plus

To test whether Wikipedia passage RL transfers zero-shot to long, noisy deep-web documents, we evaluated `tb-r2a@80` on our 20-query **BrowseComp-Plus** pilot slice (held strictly separate from training):

- **Coordination mechanics transferred cleanly:** `tb-r2a@80` spawned 4 agents on 15/20 queries (mean `3.25` agents, `2.25` forks, `0.80` messages, `0` invalid IDs), beating raw BM25 (`0.042` vs. `0.006`, 6W/1L) and matching the dedicated 4B model `WideSeek-R1-4B` (`0.041`).
- **Retrieval quality did *not* transfer zero-shot:** On long web pages, 61.5% of agents hit their 8k context limit early, scoring `0.042` Recall@10 vs. `0.406` for a single 35B `T-Search` agent and `0.557` for `T-Search` D2-deep. Lifting the cap to 15 turns / 16k context without retraining actually lowered Recall@10 to `0.017`.

**Lesson for real deployments:** Coordination habits transfer across domains, **but search skill is domain- and document-length-specific.** Because training a 4B LoRA takes only 3–7 GPU hours, companies should train their search adapter on *their own* document structure and passage lengths rather than expecting a generic Wikipedia-trained checkpoint to transfer zero-shot.

---

## 5. Practical Takeaways for Enterprises & Next Steps

### What Our Results Mean for Engineering Teams

1. **You can build high-performing private search with a 4B open model for under \$20 of GPU time.** Lightweight GRPO on a rank-32 LoRA (~65M params) lifted `Qwen3-4B` from `0.247` to `0.613` Recall@10 on 21M Wikipedia passages in **3.2–6.5 GPU hours** on a single A100—no frontier API calls, no data leaving your servers.
2. **Simpler multi-agent designs win at small model scale.** At 4B parameters, live peer-to-peer messaging (`R2a`) added overhead and hurt both peak recall and late-training stability. **Context-forking without messaging (`R2b`)** was simpler, faster to train, more stable, and significantly more accurate (`0.613` vs. `0.562`).
3. **Pick your architecture by your token budget:**
   - **Tightest inference budget (~15k–20k tokens/query):** Trained single agent (`R2s`, `0.553` interim at `15.6k` tokens) or trained central coordinator (`R2c`, `0.510` at `20.5k` tokens).
   - **Maximum multi-hop recall (~42k–62k tokens/query):** Decentralised context-forking (`R2b`, `0.613` peak at `61.7k` tokens; `0.603` at `41.5k` tokens at step 100)—or parallel trained searchers fused with RRF (pending `R2s` final confirmation).
4. **Train on your own corpus format.** Zero-shot transfer from 100-word Wikipedia passages to multi-page web documents failed on retrieval quality despite intact spawning mechanics. Domain-matched training data and matching context/turn caps are essential.

### Roadmap to Finalize This Whitepaper (v1.0)

1. **Complete `R2s` (steps 80 & 100)** and populate the single-agent RL peak numbers.
2. **Run `tb-r2s@best` multi-agent width evaluations (`n=3` and `n=4`)** and fill in the paired bootstrap comparisons against `R2b@60`, `R2a@80`, and `R2c@80`.
3. **Run `R3` (500-question `opendev`, 3 samples per query)** across the top checkpoints to tighten confidence intervals from ±0.05 down to ~±0.02, plus local `llama.cpp` inference benchmarks alongside 35B `T-Search` reference rows.
4. Regenerate Figures 1–3 automatically with `python whitepaper/scripts/generate_figures.py` once `research/records/track-b-r2s.json` updates.

---

## References

1. **IDC Global DataSphere & Data Utilization Forecasts (2025–2026).** Global data creation projections (>274 ZB), enterprise CAGR (31.1% vs. 13.5% consumer), and GenAI data-volume expansion survey (81.7% reporting data growth; nearly half expecting ≥25%).
2. **Gartner Unstructured Data & GenAI Readiness Research (2025–2026).** Unstructured share of enterprise data (70–90%), readiness gap (<40% of organizations with GenAI-ready unstructured repositories), and enterprise shift toward Domain-Specific Language Models (DSLMs).
3. **Enterprise AIGC & Retrieval Infrastructure Analyses (2025–2026).** Industry reporting on AI-generated document sprawl, signal-to-noise degradation in static RAG pipelines, and the shift toward iterative agentic search and enterprise memory layers (Lucidworks, KMWorld, Atolio).
4. **Belcak, P., Heinrich, G., Diao, S., Fu, Y., Dong, X., Muralidharan, S., Lin, Y. C., & Molchanov, P. (NVIDIA Research, 2025).** *Small Language Models are the Future of Agentic AI.* arXiv preprint.
5. **Enterprise Self-Hosted LLM Economics & Hybrid Routing Analyses (2025–2026).** GPU utilization breakeven (~10% baseline utilization) and 3×–5× high-volume self-hosting savings vs. proprietary frontier APIs (Meetrix, State of Open Source AI).
6. **Enterprise AI Governance & Privacy Surveys (2025–2026).** Data privacy cited by ~44% of enterprises as a primary barrier to external LLM APIs, accelerating VPC/on-premises open-weight adoption (EY, Alpacked).
7. **Open Datasets & Tooling Used in Experiments:** `Qwen/Qwen3-4B-Instruct-2507`; OpenPipe ART `0.5.24`; Pyserini `wikipedia-dpr-100w` BM25 (`wiki18-v1`); HotpotQA (Yang et al., 2018); 2WikiMultiHopQA (Ho et al., 2020); MuSiQue (Trivedi et al., 2022). All experimental records are tracked in `research/records/track-b-*.{json,md}`.
