# Small Open-Weight Search Agents: An Audited Development Study of Reinforcement Learning, Parallel Retrieval, and Context Forking

**Technical report · 27 November 2026 · Evidence-audited revision**

**Scope.** This is a new manuscript, independent of the preserved `whitepaper.md`. It reports an exploratory study with one training run per arm and a repeatedly used development set. It is not a completed confirmatory evaluation. Repository paths below are relative to the AgenticSearch root unless linked to the accompanying audit bundle. The audit uses the working tree, including pre-existing uncommitted changes; the commit alone does not identify this evidence snapshot. See [baseline provenance](revision-2026-11-27/baseline.json) and [artifact inventory](revision-2026-11-27/inventory.json).

## Abstract

We examine reinforcement learning and multi-agent execution for passage retrieval with a nominal Qwen3-4B-Instruct-2507 policy over a fixed Wikipedia BM25 index. The available experiments compare a trained single agent, independent replicated searchers, a context-forking swarm with or without messaging, and a central coordinator. An offline audit reproduces the aggregates of 40 saved evaluations, each containing 100 per-query scores, and recalculates uncertainty without generating new model outputs. On the reused development slice, single-agent training raises Recall@10 from 0.2467 to 0.5642. A no-messaging forking policy reaches 0.6125, but its difference from three independent copies of the single-agent-trained policy is 0.0233 with a paired 95% bootstrap interval of [-0.0175, 0.0650]. With the forking policy's own weights, four independent searchers reach 0.6142. Thus these artifacts support a substantial development-set improvement from policy training, while the incremental retrieval benefit of dynamic forking over strong independent-agent controls remains unresolved. We document selection bias, unequal compute, checkpoint and logging provenance, approximate relevance labels, and pending held-out and multi-seed evaluations. No general architectural superiority, deployment cost, or enterprise-transfer claim is established.

## 1. Introduction

Iterative retrieval agents can reformulate searches after observing intermediate evidence. Their effectiveness may depend on both individual search skill and how multiple trajectories explore the corpus. Comparing a trained swarm only with an untrained single agent confounds these factors. A stronger comparison includes single-agent reinforcement learning, inference-time replication, and disabling forking while retaining the trained weights.

This report asks three bounded questions: how much retrieval performance changes after the recorded policy training; whether messaging and centralized coordination appear useful under the implemented budgets; and whether dynamic context forking adds measurable benefit over independent replicated retrieval. The contribution is an artifact-grounded case study and its controls, not a new general RL algorithm or a claim to invent multi-agent search.

The original whitepaper framed a universal architectural ranking and a production prescription. The evidence warrants a narrower conclusion. In particular, a positive point estimate is not proof of superiority, and equality of model size or agent count does not establish equality of training or inference compute.

## 2. Related work

**Reasoning with tools and learned search.** ReAct interleaves reasoning and actions that gather external evidence [1]. Search-R1 trains language models to integrate multi-turn search through reinforcement learning [2], and ReSearch similarly learns reasoning with search without supervised reasoning chains [3]. These establish that learning to search is prior work. Our focus is the distinction between individual retrieval improvement, replicated trajectories, and context-forking execution. Unlike answer-accuracy evaluations, the primary outcome here is retrieval of judged passages.

**Delegation and width scaling.** SearchSwarm studies learned delegation for long-horizon research [4]. WideSeek-R1 jointly trains lead and subagents for broad information seeking, including a 4B system [5]. These are direct conceptual precedents for trained orchestration; small-model multi-agent RL itself is not novel here. Their tasks, tools, training data, and metrics differ from this fixed-passage experiment, so their published scores are not comparable leaderboard baselines. T-Search is particularly relevant because it returns ranked evidence over a fixed corpus and uses recall-oriented training [6]. Its repository harness also informs the surrounding infrastructure; the B/C/D harness remains pinned at `997a0ba` and was not changed for this revision.

**Optimization and retrieval infrastructure.** GRPO is associated with DeepSeekMath [7], while LoRA provides the adapter method [8]. We use the recorded OpenPipe ART implementation, version 0.5.24 [9]; this is not a new optimization method. Reciprocal rank fusion (RRF) combines ranked outputs without learning another ranker [10]. Pyserini supplies the BM25 infrastructure [11], and the corpus uses the DPR Wikipedia passage collection [12]. Use of DPR passages does not mean a dense retriever was used.

**Evaluation collections.** HotpotQA, 2WikiMultiHopQA, and MuSiQue provide multi-hop questions and supporting evidence [13–15]. This study remaps support annotations to Wikipedia passages and filters unmappable questions. Consequently its retrieval scores are specific to the derived collection, not official QA benchmark scores. BrowseComp-Plus provides a separate fixed-corpus deep-research retrieval setting [16]. Available local records of that pilot are discussed separately rather than pooled with the audited Wikipedia experiments.

## 3. Experimental protocol reconstructed from artifacts

### 3.1 Data and relevance judgments

`data/eval/opentrain/` contains 5,000 prepared training questions: 2,500 MuSiQue, 1,500 2Wiki, and 1,000 HotpotQA. `opendev` contains 500 development questions: 200, 150, and 150 respectively. R0 evaluates four base-swarm attempts per training question and retains 1,449 questions whose fraction of attempts achieving Recall@10 at least 0.5 lies between 0.1 and 0.9. This favors questions with observed reward variation; it is not a random sample of all questions.

Dataset preparation sorts candidate IDs, shuffles using seed 20261123 and a dataset/source-specific string, and takes source quotas after mapping support facts. The mapping normalizes article titles, considers at most 300 passages per title, selects the passage with greatest word-set overlap with each support text, and requires overlap at least 0.5. Duplicate gold passage IDs are removed. This is an approximate lexical alignment, not independently adjudicated passage relevance. Dropping questions with missing titles or inadequate overlap changes the task distribution. Exact source revisions, licenses, exclusion counts, corpus identifiers, and file hashes are recorded in `data/eval/{opentrain,opendev}/dataset.json`.

The fixed index identity records 21,015,324 DPR passages from Wikipedia dated 2018-12-20. The search implementation uses BM25 with `k1=0.9`, `b=0.4`. The audit verifies the prepared query, metadata, and qrels hashes, plus registry and title-map hashes; it does not independently rebuild the Lucene index or regenerate every lexical support mapping.

`configs/slices/opendev.json` names the 500-query slice `dev500` and its first 100 `ckpt100`. The latter contains 27 2Wiki, 29 HotpotQA, and 44 MuSiQue questions. Metadata indicates 82 two-hop, 11 three-hop, and 7 four-hop questions. MuSiQue as a whole must therefore not be labeled a three-to-four-hop subset.

The audit finds no overlapping query IDs or exact query strings after case folding and whitespace normalization between the prepared train and development sets, and no recorded training-episode query IDs in development. These checks do not rule out semantic duplicates, shared evidence articles, or pretraining contamination. See [data and split checks](revision-2026-11-27/data_checks.json).

### 3.2 Development-set reuse and selection

`ckpt100` is excluded from gradient updates, but is used for R0's temperature sweep, repeated checkpoint evaluation, stop decisions, best-checkpoint selection, and subsequent architecture/width comparisons. R0 selects evaluation temperature 0.7 from 0.3, 0.7, and 1.0 on this same slice. `logs/trackb/launch_r2s.sh` explicitly selects the best R2s checkpoint by development Recall@10, breaking ties using nDCG@10, before running width ablations.

We therefore call these **development results**. The selected checkpoints R2a@80, R2b@60, R2c@80, and R2s@80 are retrospective maxima among evaluated checkpoints for their training architectures. They were not frozen before an untouched final test. No `track-b-r3-*` runs are present in this checkout. Evaluating all 500 questions later would still include these reused 100; the remaining 400 should be reported separately if used for confirmation.

### 3.3 Policies, tools, and architectures

The declared policy is `Qwen/Qwen3-4B-Instruct-2507` [17]. All four selected adapter files contain 66,060,288 parameters, stored as F32 tensors, with rank 32, alpha 64, and zero LoRA dropout. Target modules are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Each selected `adapter_model.safetensors` occupies 264,308,896 bytes (264.3 decimal MB), not approximately 150 MB. Storage dtype does not establish training arithmetic precision.

There is a provenance inconsistency to resolve before an independent rerun: frozen configs and the bootstrap record name the Qwen model, but adapter configs name `unsloth/qwen3-4b-instruct-2507-unsloth-bnb-4bit`. The bootstrap records Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`; a corresponding exact quantized-training-weight revision is not established by that record. We retain both facts instead of claiming a fully verified bf16 base-weight lineage. See [adapter inspection](revision-2026-11-27/adapter_checks.json).

Search agents have five turns, an 8,192-token context limit, and at most 512 generated tokens per call. The last turn requests a final `report_helpful_ids`; early context exhaustion also forces a report. `search` accepts up to four queries with at most ten results per query; `read` fetches passages. Profiles are in `configs/agents/qwen4b-tb*.yaml` and prompts in `configs/prompts/trackb/`.

| Arm / condition | Execution | Initialization |
|---|---|---|
| R0 | Untrained single, width-four, messaging swarm, and coordinator references | Base policy |
| R2s | One searcher; evaluation also replicates it three or four times | No warm start |
| R2a | Root forks teammates with inherited context; message/wait enabled; cap four searchers | R1 SFT warm start |
| R2b | Same forking framework, message/wait disabled; cap four searchers | R1 checkpoint 1 |
| R2c | Central planning of up to three searchers and one optional follow-up; shared adapter across roles | Separate coordinator SFT warm start |

All available nonempty agent reports are fused with RRF: the score of an ID is the sum of `1/(60 + rank)` across lists. Canonical IDs are deduplicated within a list; ties are broken by canonical ID, and the fused depth is ten. With R2b's weights fixed, `TB-single`, `TB-width3`, and `TB-width` disable forking and provide one, three, and four independent searchers respectively. These controls also change the available tools and context path; they do not isolate one token-level intervention.

### 3.4 Training, initialization, and operational deviations

The frozen RL configuration specifies eight questions times four attempts per batch, training temperature 1.0, and learning rate `5e-6`, using ART 0.5.24 GRPO. The team reward is Recall@10 minus `0.1 × min(1, malformed_events / model_calls)`; when no calls exist the penalty is zero. nDCG is logged, not rewarded. Flat-reward groups and groups with fewer than two scored attempts are excluded from optimization. Each agent's own sampled tokens enter the trajectory loss; prompts, tool observations, and received messages are not targets. There is no token-cost penalty in the reward.

R1 samples 2,000 candidates and retains 320 episodes across 208 questions, yielding 1,485 training conversations; its recorded warm-start clock is 0.7731 hours. Coordinator warm start retains 600 of 1,999 candidates across 331 questions, yielding 5,941 conversations and 1.6876 hours. The SFT configuration specifies learning rate `2e-5` and one epoch. These different initializations are material confounders for architecture comparisons.

The run records and logs identify a single NVIDIA A100-SXM4-80GB on Colab. The frozen vLLM memory-utilization setting is 0.45; the experiment deviations and launch logs document an override to 0.60 following a KV-cache/preemption failure in R2a, plus a runtime span-rebase guard in `training/src/sid_train/art_api.py`. R2b resumes on a replacement VM after step 63. These are not fully identical execution histories across arms.

Checkpoint labels are not counts of successful RL updates. R2a/R2b start from SFT checkpoint 1 and each has 99 logged RL step rows through checkpoint 100. R2c has 100 logged batch rows but 99 distinct step labels, consistent with a skipped batch; R2s has 101 batch rows and 100 distinct labels. Every logged batch contains 32 episodes. R2c records one dropped infrastructure episode; the other step summaries record none. Zero drops in these summaries does not imply no operational failure or replay.

In particular, R2a's append-only episode log contains 52,928 rows but only 3,200 unique run IDs, including 49,728 repeated-ID rows concentrated around the interrupted/retried step. We do not interpret this file length as independent training exposure, choose an arbitrary duplicate as authoritative, or reconstruct successful optimizer updates from it. The evaluation files used below have no duplicate query IDs. Full counts and clock values are in [training checks](revision-2026-11-27/training_checks.json).

### 3.5 Metrics and uncertainty

Recall@10 is the number of distinct positively judged IDs in the first ten retrieved positions divided by the number of positive judgments for that question. nDCG@10 uses linear relevance gain and `log2(rank+1)` discount. The implementation truncates to ten positions, deduplicates IDs, and computes discount over the deduplicated order; it should not be silently replaced with a different duplicate-handling convention. Question scores are macro-averaged over available scored episodes. An empty valid result scores zero; an infrastructure failure is excluded and must be disclosed. All 40 audited evaluation files have 100 scored questions and zero recorded infrastructure failures.

We use the repository's `paired_bootstrap` with 10,000 resamples, seed **20261127**, and lexicographically sorted common query IDs. Each resample draws 100 question indices with replacement and applies the same indices to both systems. The 2.5th and 97.5th percentiles of the mean paired differences define the reported interval. Single-system intervals use the same procedure on that system's scores. Point estimates use unrounded per-query values, and tables round to four decimals.

These are **nominal question-bootstrap intervals conditional on the saved runs**. They do not include training-seed variation, repeated inference variation, checkpoint-selection uncertainty, or correction for multiple comparisons. Source-specific intervals resample questions only within that source. Bootstrap mass at or below zero is not reported as a calibrated hypothesis-test p-value. Small changes from the old intervals follow from the explicitly fixed seed and ordering; boundary intervals must not be rounded into claims of significance. No equivalence margin was specified, so an interval containing zero is inconclusive, not evidence of a tie.

## 4. Audited development results

### 4.1 Absolute results and resource use

Table 1 reports macro-averaged saved scores. Tokens are mean recorded prompt-plus-completion usage per query, including repeated context consumption across calls; they are not unique input tokens, FLOPs, price, or isolated latency. Averages for agent count do not imply equal prompt lengths or total compute.

| Condition | Recall@10 [95% CI] | nDCG@10 | Mean agents | Mean tokens/query |
|---|---:|---:|---:|---:|
| Base single | 0.2467 [0.1858, 0.3092] | 0.2602 | 1.00 | 8,086 |
| R2s@0 single | 0.2367 [0.1808, 0.2917] | 0.2535 | 1.00 | 8,038 |
| Base width 4 | 0.2992 [0.2325, 0.3675] | 0.2983 | 4.00 | 33,652 |
| Base coordinator | 0.4225 [0.3467, 0.4967] | 0.3631 | 2.64 | 24,084 |
| R2s@80 single | 0.5642 [0.4883, 0.6392] | 0.4834 | 1.00 | 13,766 |
| R2s@100 single | 0.5542 [0.4767, 0.6317] | 0.4747 | 1.00 | 16,022 |
| R2s@80 width 3 | 0.5892 [0.5100, 0.6650] | 0.5207 | 3.00 | 42,768 |
| R2s@80 width 4 | 0.5842 [0.5100, 0.6567] | 0.5020 | 4.00 | 57,911 |
| R2a@80 messaging | 0.5617 [0.4842, 0.6375] | 0.4799 | 3.79 | 58,645 |
| R2c@80 coordinator | 0.5100 [0.4375, 0.5825] | 0.4379 | 2.95 | 20,462 |
| R2b@60 fork | 0.6125 [0.5375, 0.6850] | 0.5377 | 3.00 | 61,711 |
| R2b@100 fork | 0.6025 [0.5267, 0.6750] | 0.5122 | 3.10 | 41,518 |
| R2b@60 single | 0.5400 [0.4658, 0.6125] | 0.4970 | 1.00 | 15,703 |
| R2b@60 width 3 | 0.6058 [0.5292, 0.6800] | 0.5306 | 3.00 | 46,671 |
| R2b@60 width 4 | 0.6142 [0.5375, 0.6875] | 0.5230 | 4.00 | 61,856 |

*Table 1. All rows use the same 100 development questions. Selected checkpoint rows are subject to retrospective selection. Full-precision values and absolute 95% intervals for both metrics are in [main results](revision-2026-11-27/main_results.csv); all 40 evaluations are in [evaluation table](revision-2026-11-27/all_evaluations.csv).*

![Development Recall@10 learning curves](revision-2026-11-27/learning_curves.png)

*Figure 1. Every saved checkpoint evaluation for each training architecture, including intermediate/resume checks. Lines connect measurements for readability and do not imply unmeasured scores. Checkpoint steps have unequal training cost. Numeric source: `all_evaluations.csv`; generation: `audit.py` in the audit bundle.*

![Development scores with nominal question-bootstrap intervals](revision-2026-11-27/development_intervals.png)

*Figure 2. Absolute development-score intervals, conditional on each saved run. These intervals do not adjust for checkpoint selection or multiple comparisons; paired system comparisons must use Table 2 rather than visual overlap. Numeric source: `main_results.csv`.*

### 4.2 Paired comparisons and interpretation

| A minus B | Recall@10 difference [95% CI] | Recall W/L | nDCG@10 difference [95% CI] |
|---|---:|---:|---:|
| R2s@80 single − Base single | +0.3175 [+0.2491, +0.3867] | 56/2 | +0.2232 [+0.1627, +0.2847] |
| R2s@80 single − R2s@0 single | +0.3275 [+0.2625, +0.3958] | 59/2 | +0.2299 [+0.1739, +0.2872] |
| R2b@60 fork − R2s@80 single | +0.0483 [-0.0008, +0.0992] | 16/8 | +0.0543 [+0.0144, +0.0965] |
| R2b@60 fork − R2s@80 width 3 | +0.0233 [-0.0175, +0.0650] | 13/8 | +0.0170 [-0.0193, +0.0539] |
| R2b@60 fork − R2s@80 width 4 | +0.0283 [-0.0133, +0.0700] | 14/9 | +0.0356 [+0.0010, +0.0711] |
| R2b@60 fork − R2a@80 messaging | +0.0508 [+0.0058, +0.0992] | 17/9 | +0.0578 [+0.0196, +0.0988] |
| R2b@60 fork − R2c@80 coordinator | +0.1025 [+0.0558, +0.1508] | 25/4 | +0.0997 [+0.0554, +0.1450] |
| R2s@80 single − R2c@80 coordinator | +0.0542 [-0.0017, +0.1100] | 21/7 | +0.0455 [-0.0024, +0.0934] |
| R2b@60 fork − R2b@60 single | +0.0725 [+0.0342, +0.1108] | 20/3 | +0.0407 [+0.0063, +0.0748] |
| R2b@60 fork − R2b@60 width 3 | +0.0067 [-0.0333, +0.0467] | 12/10 | +0.0071 [-0.0232, +0.0383] |
| R2b@60 fork − R2b@60 width 4 | -0.0017 [-0.0367, +0.0325] | 8/8 | +0.0147 [-0.0124, +0.0415] |
| R2s@80 width 3 − R2s@80 single | +0.0250 [-0.0158, +0.0683] | 9/7 | +0.0373 [+0.0025, +0.0747] |

*Table 2. A minus B; W/L counts per-question wins/losses for Recall@10, with ties omitted from that column but retained in resampling. All comparisons have n=100. Both metrics, wins, losses, ties, seed, and resample count appear in [paired comparisons](revision-2026-11-27/comparisons.csv).*

**Individual policy training.** R2s@80 exceeds the original R0 single-agent reference by 0.3175 Recall@10, with interval [0.2491, 0.3867]. Against the separately recorded R2s@0 run, the difference is 0.3275 [0.2625, 0.3958]. The two untrained runs themselves score 0.2467 and 0.2367; stochastic execution and run context should not be suppressed by silently treating them as an identical observation. The evidence supports a large improvement on this development slice for the recorded training run.

**Replication and context forking.** Replicating R2s@80 three times gives a Recall@10 increase of 0.0250 [-0.0158, 0.0683] over its single-agent run and an nDCG increase of 0.0373 [0.0025, 0.0747]. R2b@60 exceeds this width-three condition in Recall@10 by 0.0233 [-0.0175, 0.0650] and nDCG by 0.0170 [-0.0193, 0.0539]. Neither interval resolves a positive advantage. The comparison also uses different training histories and 61,711 versus 42,768 tokens per query. It cannot identify a causal benefit of forking at equal compute.

The weight-matched R2b controls are especially informative. Forking exceeds its own single-agent execution by 0.0725 Recall@10 [0.0342, 0.1108], but differs from its own width-three execution by only 0.0067 [-0.0333, 0.0467]. Width-four execution has the highest Recall@10 point estimate in Table 1, 0.6142, compared with 0.6125 for forking. Forking's nDCG advantage over weight-matched width-four is 0.0147 [-0.0124, 0.0415]. Thus neither a universal forking win nor a fixed-width retrieval ceiling is supported.

**Messaging and coordination.** Selected R2b@60 exceeds selected R2a@80 and R2c@80 in this dataset. This is useful evidence for follow-up experiments under these particular tool and turn budgets. It does not establish that messaging consumes the causal performance difference or that centralized coordination is inherently inferior. Independent seeds, comparable initialization, and compute matching are missing. R2s@80 has higher point estimates than R2c@80 while using fewer recorded tokens, but its intervals for both metric differences cross zero; “strict dominance” is too strong.

**Dataset heterogeneity.** The source-specific analysis is available in [source comparisons](revision-2026-11-27/source_comparisons.csv). In particular, the old attribution of a MuSiQue gain to three-to-four-hop questions used all 44 MuSiQue questions, including two-hop questions. Any dedicated high-hop claim must instead filter `meta.jsonl` by `hops >= 3` and be labeled exploratory. Higher replicated retrieval scores do not themselves measure policy diversity; no diversity statistic or mechanism experiment was recorded.

### 4.3 Time accounting and compute matching

| Selected policy | Recorded arm clock at checkpoint evaluation (h) | Separate warm-start clock (h) | Sum (h) |
|---|---:|---:|---:|
| R2s@80 | 2.0181 | 0 | 2.0181 |
| R2b@60 | 3.1972 | 0.7731 | 3.9703 |
| R2a@80 | 6.4980 | 0.7731 | 7.2711 |
| R2c@80 | 6.4067 | 1.6876 | 8.0943 |

*Table 3. Values from `runs/track-b/<arm>/evals.jsonl` and warm-start records. The sum is accounting for two recorded stage clocks, not measured end-to-end cost.*

`Clock` accumulates process wall time across saved restarts. Checkpoint-evaluation values can include initialization, rollout generation, optimization, and evaluations. They exclude the separate R0 filtering stage, and do not capture every provisioning, idle, failed, recovery, or transfer interval. They are not pure optimizer GPU time or provider billing. Equal checkpoint numbers are also not equal training effort, especially with warm starts and skipped groups.

R2a@80 and R2c@80 have close arm clocks, but their warm-start totals differ. R2b@60 and R2s@80 are not training-compute matched, and three agents are not a token-matched inference budget. No interpolation between checkpoints is presented as an observed result. The previous percentage attribution of total gain to RL, replication, and forking is removed: it is arithmetic across selected systems with different histories, not a causal decomposition. No dollar-cost or enterprise ROI claim follows from these clocks.

## 5. Secondary records and verification boundaries

The repository includes historical Track A and BrowseComp-Plus records, paper sections, generated tables, experiment designs, and transfer logs. However, this checkout's `runs/` contains only `track-b`; raw Track A result directories and prepared BCP evaluation files are absent. The saved transfer records report Recall@10 0.0424 for the five-turn R2a@80 pilot and 0.0167 for the expanded-context pilot, each on 20 BCP questions. These values are **record-level historical observations, not independently recomputed results in this revision**. Their records are `research/records/track-b-bcp-pilot-{5t,16k}.json`.

An apparent comparison with WideSeek must also disclose incomplete execution: `research/records/ws-pilot.json` records 20 planned questions but only 11 present results and `complete: false`. We exclude it from the main comparison and do not present it as a completed 20-query baseline. Missing result policies and original traces must be resolved before a fair cross-model comparison.

Transfer observations motivate testing longer-document domains, but do not establish that document length alone caused failure or that company-specific fine-tuning solves it. BCP remained outside the Track B training data. No decrypted BCP query or document content is copied into this manuscript or audit outputs.

## 6. Reproducibility and evidence availability

The executable [offline audit](revision-2026-11-27/audit.py) reads historical artifacts without launching inference or training. From the repository root:

```bash
uv run --no-project --with numpy==2.5.5 --with matplotlib==3.11.2 python whitepaper/revision-2026-11-27/audit.py
make test
```

The first command requires the repository's `runs/track-b/`, prepared open datasets, and checkpoint copies. It recomputes aggregate means, counts, paired and source-specific intervals, split checks, and figure data. It also rehashes every locally present checkpoint using the repository's sorted relative-path/file-hash digest convention. Of 65 local checkpoint directories, 29 match the saved remote manifest and 36 match only historical `verified.json` receipts because their entries are absent from the current remote manifest. These are two different provenance levels, not 36 corrupted checkpoints. See [checkpoint checks](revision-2026-11-27/checkpoint_checks.json).

The audit reproduces means and counts for all 40 evaluations from 4,000 scored rows, verifies eight prepared-data/registry/title files, and preserves the original manuscript hash. It does **not** rescore saved rankings against qrels: the compact per-query exports contain scores and telemetry, not ranked IDs or complete model trajectories. Independent end-to-end metric verification therefore remains pending even though aggregate consistency is established. See [evaluation checks](revision-2026-11-27/evaluation_checks.json) and [audit summary](revision-2026-11-27/audit_summary.json).

`logs/trackb/bootstrap.json` records ART 0.5.24, PyTorch 2.11.0+cu128, Transformers 5.2.0, PEFT 0.22.0, and Unsloth 2026.3.3; its vLLM version field is null. A later R3 runbook's proposed standalone vLLM version must not be substituted for the unknown recorded training runtime version. The training sampling order uses seed 20261123. Generation and GPU nondeterminism are not fully seeded; one recorded training run per arm is not a multi-seed study.

Dataset revisions and licenses are in the prepared dataset manifests, model and harness locks are under `serving/`, and package lockfiles are stored per project. The public repository address is recorded by the local git remote, but publication and remote availability of the uncommitted artifacts have not been verified. `runs/`, model files, and prepared datasets are not automatically available from a code-only checkout. A release must separately provide permissible score/ranking artifacts, adapters, hashes, environment details, and reconstruction instructions. This revision does not commit or publish them.

Verification on this working tree: `make test` passed 206 tests with two skips (search 6 passed/2 skipped, gateway 72, orchestrator 46, evaluation 60, training 22). These are unit/contract checks, not a model benchmark or a validation of missing final experiments.

## 7. Pending confirmatory work

No new model evaluations or GPU jobs were launched. This local checkout has a tokenizer and adapters but no inference base weights in `models/`, and the recorded A100 environment is remote. A complete comparable run would require restoring the serving environment, resolving weight/runtime provenance, and an allocated execution budget. The repository requires a go-ahead for benchmark/GPU launches; no new launch request is necessary to deliver this offline revision. Existing design files alone are not evidence of completed experiments.

The [pending protocol](revision-2026-11-27/pending_protocol.md) specifies the work required before confirmation. Its priorities are:

1. Freeze checkpoint choices and primary contrasts before scoring the remaining 400 development questions, subject to confirming they have not been used elsewhere; report them separately from the reused 100.
2. Repeat inference and train independent seeds; resample queries as clusters across inference repeats and report training-seed variation separately.
3. Compare shared-initialization systems at training budgets that include warm starts, and at inference token or measured compute budgets, without reporting equal-agent comparisons as compute matched.
4. Save rankings and qrels identities for independent metric replay, resolve the quantized-base revision and training vLLM version, and reconcile replayed training logs.
5. Restore the historical BCP artifacts before recomputing that pilot; leave the separate 100-query BCP held-out evaluation pending its required approval and data-handling constraints.

These items are **pending**, not results. In particular, more questions or repeated inference cannot guarantee a desired interval width, replace independent training seeds, or remove checkpoint-selection bias from the already reused slice.

## 8. Limitations and conclusion

The principal limitations are one model scale, one training trajectory per arm, adaptive development-set reuse, approximate relevance labels, unequal initialization and budgets, incomplete runtime lineage, repeated log entries, and absent raw ranking replay. Results concern passage retrieval, not answer correctness, citation faithfulness, privacy guarantees, production latency, or performance over enterprise corpora. Source-stratified analyses remain small, and no statistical adjustment supports the original total architectural ranking.

The recorded single-agent training run substantially improves development retrieval. Dynamic forking without messaging is a competitive configuration, but its advantage over strong replicated-agent controls is unresolved by these data. A defensible next claim requires frozen selections, fresh evaluation, seed variation, and measured compute matching. The present contribution is a reproducible account of what the available artifacts do and do not establish.

## References

References were checked against primary paper pages, author-hosted material, official model cards, or software releases on 27 November 2026. Citations establish conceptual or infrastructure provenance; their benchmark scores are not substituted for local measurements.

1. Yao, S., et al. (2022/2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* [arXiv:2210.03629](https://arxiv.org/abs/2210.03629).
2. Jin, B., et al. (2025). *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.* [arXiv:2503.09516](https://arxiv.org/abs/2503.09516).
3. Chen, M., et al. (2025). *ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning.* [arXiv:2503.19470](https://arxiv.org/abs/2503.19470).
4. Lan, X., et al. (2026). *SearchSwarm: Towards Delegation Intelligence in Agentic LLMs for Long-Horizon Deep Research.* [arXiv:2606.09730](https://arxiv.org/abs/2606.09730).
5. Xu, Z., et al. (2026). *WideSeek-R1: Exploring Width Scaling for Broad Information Seeking via Multi-Agent Reinforcement Learning.* [arXiv:2602.04634](https://arxiv.org/abs/2602.04634).
6. Gen-T Team, T-Tech (2026). *T-Search: an open agentic retriever for hard search.* Technical release, 24 July. [Author release](https://t-tech-t-search-blog.hf.space/).
7. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
8. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
9. OpenPipe (2025). *ART*, release 0.5.24. [Versioned software package](https://pypi.org/project/openpipe-art/0.5.24/).
10. Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR, pp. 758–759. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114).
11. Lin, J., et al. (2021). *Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations.* SIGIR. [Author-hosted paper](https://cs.uwaterloo.ca/~jimmylin/publications/Lin_etal_SIGIR2021_Pyserini.pdf).
12. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906).
13. Yang, Z., et al. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* EMNLP. [arXiv:1809.09600](https://arxiv.org/abs/1809.09600).
14. Ho, X., et al. (2020). *Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps.* COLING. [arXiv:2011.01060](https://arxiv.org/abs/2011.01060).
15. Trivedi, H., et al. (2022). *MuSiQue: Multihop Questions via Single-hop Question Composition.* TACL. [arXiv:2108.00573](https://arxiv.org/abs/2108.00573).
16. Chen, Z., et al. (2025). *BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent.* [arXiv:2508.06600](https://arxiv.org/abs/2508.06600).
17. Qwen Team (2025). *Qwen3-4B-Instruct-2507.* [Official model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
