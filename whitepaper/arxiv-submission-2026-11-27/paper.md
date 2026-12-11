# Small Open-Weight Search Agents: Policy Training and Context Forking for Multi-Hop Retrieval

**Aayush Jain**  
Independent Researcher

## Abstract

The paper examines reinforcement learning and multi-agent execution for passage retrieval with a Qwen3-4B-Instruct-2507-based policy over a fixed Wikipedia BM25 index. The motivation is a customizable retrieval component for enterprise workflows that combine structured business context with documentary evidence. The experiments compare a trained single agent, independent replicated searchers, a context-forking swarm with or without messaging, and a central coordinator. An offline audit reproduces the aggregates of 40 saved evaluations, each containing 100 per-query scores. On the same 100 development questions used for checkpoint selection, single-agent training raises Recall@10 from 0.2467 to 0.5642. Decentralized forking without messaging and four independent searchers using the same trained checkpoint obtain similar observed Recall@10 scores of 0.6125 and 0.6142, respectively. Both configurations permit four agents in total; forking uses 3.00 agents on average and fixed-width execution uses 4.00. The paper reports paired confidence intervals, ranking quality, resource usage, and the limitations of checkpoint selection on a single-seed development set.

## 1. Introduction

Enterprise knowledge questions frequently require both a consistent business definition and evidence spread across databases, contracts, support tickets, reports, and technical documentation. A useful answer must identify the right entities, retrieve the relevant records, reconcile terminology, and preserve the link between each conclusion and its sources. The commercial opportunity is therefore a retrieval system that helps complete an evidence-dependent workflow with acceptable accuracy, operating cost, and response time. The paper studies a component of that opportunity: improving a small model's ability to retrieve supporting passages and evaluating the incremental contribution of additional search agents.

### 1.1 Industry context: growing adoption of open models

Industry evidence supports growing use of open models within a mixed deployment landscape. Menlo Ventures' 2026 enterprise AI report estimates that models it classifies as open source increased their token share from 11% to 19% between Q3 2025 and Q3 2026, while their model-spending share fell from 6% to 4%; frontier proprietary models also gained usage [1]. These are estimates informed by a survey of nearly 400 U.S. enterprise decision-makers and modeled API/token economics, rather than a global census of production deployments. The paper uses them as evidence that deployment choices are diversifying, without inferring that organizations universally prefer open models or that low token prices establish low total cost.

The Linux Foundation's 2025 sovereign-AI research identifies data control, autonomy, transparency, and flexibility as motivations for open approaches [2]. These concerns give search systems commercial relevance when proprietary information, source location, or reproducible system behavior constrain deployment. The report is a survey and expert-perspective study produced with open-technology stakeholders; it establishes reported motivations, rather than a measured financial return from a particular retrieval architecture.

Technical progress also makes specialization more plausible. Stanford's 2025 AI Index reports substantial declines in inference cost at a fixed capability level and a narrowing open-weight versus closed-model performance gap on some benchmarks [3]. This dated benchmark evidence motivates evaluating smaller adaptable models.

### 1.2 Commercial relevance and ontology-guided enterprise search

Access to model weights allows enterprises to deploy retrieval near their data, adapt a search policy to domain terminology and document structure, and maintain versioned models, prompts, and evaluations. A modular architecture keeps the model endpoint, search service, semantic layer, and evidence store replaceable. Open-source AI's freedoms to use, modify, and share provide a foundation for reuse across deployments [4].

Commercial value depends on the quality and cost of completed investigations. A small trained searcher can serve as a specialized retrieval component, with additional agents used when their measured contribution justifies the extra resources. Evaluation should account for model calls, repeated context, throughput, latency, hardware utilization, and serving operations.

NVIDIA Auto Ontology provides a complementary semantic layer connecting business concepts to source tables and columns, relationships, metric definitions, and lineage. It exposes these capabilities through MCP and APIs and includes an iterative retrieval and SQL-answering agent [5]. A document-search component could extend this architecture with evidence from contracts, support tickets, reports, and manuals.

A proposed workflow could address: "Which customers' revenue declined after renewal, and what relevant evidence appears in their contracts and support tickets?" The ontology could resolve the revenue definition, customer identities, renewal period, and database relationships. Database queries could identify the relevant accounts, while the retrieval policy searches their authorized documents and reformulates queries as needed. The resulting response could combine computed business facts with cited passages.

Applications include account reviews linking revenue measures to contract evidence, procurement investigations connecting supplier records with delivery documentation, and engineering support linking asset identifiers to incident reports. The commercial opportunity is a more complete, traceable investigation that combines structured business context with documentary evidence.

### 1.3 Study scope and research questions

Iterative retrieval agents can reformulate searches after observing intermediate evidence. Their effectiveness may depend on both individual search skill and how multiple trajectories explore the corpus. Comparing a trained swarm only with an untrained single agent confounds these factors. A stronger comparison includes single-agent reinforcement learning, inference-time replication, and disabling forking while retaining the trained weights.

The project comprises two experimental phases, called Track A and Track B in the repository. Track A is a preliminary inference-time retrieval pilot on a fixed 20-query BrowseComp-Plus development slice [6]. It compares a single T-Search agent [7], independent parallel searchers, and searchers assigned tasks by a Qwen3-4B coordinator, with an optional evidence-based follow-up. These pilots use existing model weights without the policy training studied here. Track B is the main experiment reported in this paper: LoRA and reinforcement learning of a 4B retrieval policy on open multi-hop questions over Wikipedia passages. The phases use different evaluation collections; their scores are not pooled. Section 5 distinguishes the historical Track A records from the audited Track B results.

The paper asks three bounded questions: how much retrieval performance changes after the recorded policy training; whether messaging and centralized coordination appear useful under the implemented budgets; and whether dynamic context forking adds measurable benefit over independent replicated retrieval. The contribution is an artifact-grounded empirical study that distinguishes individual policy-training gains from the effects of independent replication and dynamic context forking.

Paired confidence intervals and recorded resource usage guide interpretation of the development-set comparisons. Training and inference budgets are assessed separately from model size and agent count.

## 2. Related work

**Reasoning with tools and learned search.** ReAct interleaves reasoning and actions that gather external evidence [8]. Search-R1 trains language models to integrate multi-turn search through reinforcement learning [9], and ReSearch similarly learns reasoning with search without supervised reasoning chains [10]. These establish that learning to search is prior work. The paper focuses on the distinction between individual retrieval improvement, replicated trajectories, and context-forking execution. Unlike answer-accuracy evaluations, the primary outcome here is retrieval of judged passages.

**Delegation and width scaling.** SearchSwarm studies learned delegation for long-horizon research [11]. WideSeek-R1 jointly trains lead and subagents for broad information seeking, including a 4B system [12]. These studies establish conceptual precedents for trained orchestration. The present study evaluates fixed-passage retrieval with its own controls; differences in tasks, tools, training data, and metrics place the published results in distinct evaluation settings. The paper contributes a systematic empirical comparison of single-agent RL, independent replication, and dynamic context forking, supported by checkpoint-matched execution ablations. T-Search is particularly relevant because it returns ranked evidence over a fixed corpus and uses recall-oriented training [7]. Its repository harness also informs the surrounding infrastructure; the B/C/D harness remains pinned at `997a0ba` and was not changed for this revision.

**Optimization and retrieval infrastructure.** GRPO is associated with DeepSeekMath [13], while LoRA provides the adapter method [14]. The paper uses the recorded OpenPipe ART implementation, version 0.5.24 [15]. These established optimization tools support the comparison of retrieval policies and execution architectures. Reciprocal rank fusion (RRF) combines ranked outputs without learning another ranker [16]. Pyserini supplies the BM25 infrastructure [17], and the corpus uses the DPR Wikipedia passage collection [18]. Use of DPR passages does not mean a dense retriever was used.

**Evaluation collections.** HotpotQA, 2WikiMultiHopQA, and MuSiQue provide multi-hop questions and supporting evidence [19, 20, 21]. This study remaps support annotations to Wikipedia passages and filters unmappable questions. Consequently its retrieval scores are specific to the derived collection, not official QA benchmark scores. BrowseComp-Plus provides a separate fixed-corpus deep-research retrieval setting [6]. Available local records of that pilot are discussed separately rather than pooled with the audited Wikipedia experiments.

## 3. Experimental protocol

The run labels distinguish the untrained references (R0), supervised fine-tuning warm start (R1), and reinforcement-learning arms (R2s, R2a, R2b, R2c). The table summarizes their execution and initialization. A suffix such as R2b@60 identifies the saved checkpoint labeled 60, rather than 60 verified optimizer updates.

| Arm / condition | Execution | Initialization |
|---|---|---|
| R0 | Untrained single, width-four, messaging swarm, and coordinator references | Base policy |
| R2s | One searcher; evaluation also replicates it three or four times | No warm start |
| R2a | Root forks teammates with inherited context; message/wait enabled; cap four searchers | R1 SFT warm start |
| R2b | Same forking framework, message/wait disabled; cap four searchers | R1 checkpoint 1 |
| R2c | Central planning of up to three searchers and one optional follow-up; shared adapter across roles | Separate coordinator SFT warm start |

### 3.1 Data and relevance judgments

The prepared training collection (`opentrain`) contains 5,000 prepared training questions: 2,500 MuSiQue, 1,500 2Wiki, and 1,000 HotpotQA. The development collection (`opendev`) contains 500 development questions: 200, 150, and 150 respectively. R0 evaluates four base-swarm attempts per training question and retains 1,449 questions whose fraction of attempts achieving Recall@10 at least 0.5 lies between 0.1 and 0.9. This favors questions with observed reward variation; it is not a random sample of all questions.

Dataset preparation sorts candidate IDs, shuffles using seed 20261123 and a dataset/source-specific string, and takes source quotas after mapping support facts. The mapping normalizes article titles, considers at most 300 passages per title, selects the passage with greatest word-set overlap with each support text, and requires overlap at least 0.5. Duplicate gold passage IDs are removed. This is an approximate lexical alignment, not independently adjudicated passage relevance. Dropping questions with missing titles or inadequate overlap changes the task distribution. Exact source revisions, licenses, exclusion counts, corpus identifiers, and file hashes are included in the `opentrain_manifest.json` and `opendev_manifest.json` ancillary files under `anc/datasets/`. Prepared questions and the passage index are local, gitignored artifacts.

The fixed index identity records 21,015,324 DPR passages from Wikipedia dated 2018-12-20. The search implementation uses BM25 with `k1=0.9`, `b=0.4`. The audit verifies the prepared query, metadata, and qrels hashes, plus registry and title-map hashes; it does not independently rebuild the Lucene index or regenerate every lexical support mapping.

The split definition names the 500-query slice `dev500` and its first 100 `ckpt100`; the exact query IDs are included in `anc/datasets/opendev_slices.json`. The latter contains 27 2Wiki, 29 HotpotQA, and 44 MuSiQue questions. Metadata indicates 82 two-hop, 11 three-hop, and 7 four-hop questions. The evaluated MuSiQue subset includes two-hop questions as well as three- and four-hop questions.

The audit finds no overlapping query IDs or exact query strings after case folding and whitespace normalization between the prepared train and development sets, and no recorded training-episode query IDs in development. These checks do not rule out semantic duplicates, shared evidence articles, or pretraining contamination. See data and split checks (`anc/data_checks.json`).

### 3.2 Repeated development evaluation and checkpoint selection

`ckpt100` is excluded from gradient updates, but is used for R0's temperature sweep, repeated checkpoint evaluation, stop decisions, best-checkpoint selection, and subsequent architecture/width comparisons. R0 selects evaluation temperature 0.7 from 0.3, 0.7, and 1.0 on this same slice. The recorded R2s launch procedure selects the best R2s checkpoint by development Recall@10, breaking ties using nDCG@10, before running width ablations.

The paper therefore reports these as **development results**. The selected checkpoints R2a@80, R2b@60, R2c@80, and R2s@80 are retrospective maxima among evaluated checkpoints for their training architectures. They were not frozen before an untouched final test. The reported evaluation comprises the same 100 development questions used in those selection decisions. The other 400 questions are outside the reported experiment, and no result on them is claimed.

### 3.3 Policies, tools, and architectures

The declared policy is `Qwen/Qwen3-4B-Instruct-2507` [22]. All four selected adapter files contain 66,060,288 parameters, stored as F32 tensors, with rank 32, alpha 64, and zero LoRA dropout. Target modules are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Each selected `adapter_model.safetensors` occupies 264,308,896 bytes (264.3 decimal MB). Storage dtype does not establish training arithmetic precision.

The available weight-lineage metadata has a reproducibility limitation: frozen configs and the bootstrap record name the Qwen model, but adapter configs name `unsloth/qwen3-4b-instruct-2507-unsloth-bnb-4bit`. The bootstrap records Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`; a corresponding exact quantized-training-weight revision is not established by that record. The paper retains both facts instead of claiming a fully verified bf16 base-weight lineage. See adapter inspection (`anc/adapter_checks.json`).

Search agents have five turns, an 8,192-token context limit, and at most 512 generated tokens per call. The last turn requests a final `report_helpful_ids`; early context exhaustion also forces a report. `search` accepts up to four queries with at most ten results per query; `read` fetches passages. Profiles are in `configs/agents/qwen4b-tb*.yaml` and prompts in `configs/prompts/trackb/`.



All available nonempty agent reports are fused with RRF: the score of an ID is the sum of `1/(60 + rank)` across lists. Canonical IDs are deduplicated within a list; ties are broken by canonical ID, and the fused depth is ten. With R2b's weights fixed, `TB-single`, `TB-width3`, and `TB-width` disable forking and provide one, three, and four independent searchers respectively. These controls also change the available tools and context path; they do not isolate one token-level intervention.

In the decentralized R2b configuration, the four-agent limit counts the root searcher and up to three additional searchers across the team. Fixed width four starts four independent searchers. Thus both configurations have the same total agent ceiling; decentralized forking decides how many teammates to create and when to create them, with inherited context, whereas fixed-width searchers begin independently. The R2b@60 forking evaluation records 3.00 agents per query on average, compared with 4.00 for its fixed-width-four control.

### 3.4 Training, initialization, and operational deviations

The frozen RL configuration specifies eight questions times four attempts per batch, training temperature 1.0, and learning rate `5e-6`, using ART 0.5.24 GRPO. The team reward is Recall@10 minus `0.1  x  min(1, malformed_events / model_calls)`; when no calls exist the penalty is zero. nDCG is logged, not rewarded. Flat-reward groups and groups with fewer than two scored attempts are excluded from optimization. Each agent's own sampled tokens enter the trajectory loss; prompts, tool observations, and received messages are not targets. There is no token-cost penalty in the reward.

R1 samples 2,000 candidates and retains 320 episodes across 208 questions, yielding 1,485 training conversations; its recorded warm-start clock is 0.7731 hours. Coordinator warm start retains 600 of 1,999 candidates across 331 questions, yielding 5,941 conversations and 1.6876 hours. The SFT configuration specifies learning rate `2e-5` and one epoch. These different initializations are material confounders for architecture comparisons.

The run records and logs identify a single NVIDIA A100-SXM4-80GB on Colab. The frozen vLLM memory-utilization setting is 0.45; the experiment deviations and launch logs document an override to 0.60 following a KV-cache/preemption failure in R2a, plus a runtime span-rebase guard in `training/src/sid_train/art_api.py`. R2b resumes on a replacement VM after step 63. These are not fully identical execution histories across arms.

Checkpoint labels are not counts of successful RL updates. R2a/R2b start from SFT checkpoint 1 and each has 99 logged RL step rows through checkpoint 100. R2c has 100 logged batch rows but 99 distinct step labels, consistent with a skipped batch; R2s has 101 batch rows and 100 distinct labels. Every logged batch contains 32 episodes. R2c records one dropped infrastructure episode; the other step summaries record none. Zero drops in these summaries does not imply no operational failure or replay.

In particular, R2a's append-only episode log contains 52,928 rows but only 3,200 unique run IDs, including 49,728 repeated-ID rows concentrated around the interrupted/retried step. The paper does not interpret this file length as independent training exposure, select an arbitrary duplicate as authoritative, or reconstruct successful optimizer updates from it. The evaluation files used below have no duplicate query IDs. Full counts and clock values are in training checks (`anc/training_checks.json`).

### 3.5 Metrics and uncertainty

Recall@10 is the number of distinct positively judged IDs in the first ten retrieved positions divided by the number of positive judgments for that question. nDCG@10 uses linear relevance gain and `log2(rank+1)` discount. The implementation truncates to ten positions, deduplicates IDs, and computes discount over the deduplicated order; it should not be silently replaced with a different duplicate-handling convention. Question scores are macro-averaged over available scored episodes. An empty valid result scores zero; an infrastructure failure is excluded and must be disclosed. All 40 audited evaluation files have 100 scored questions and zero recorded infrastructure failures.

The paper uses the repository's `paired_bootstrap` with 10,000 resamples, seed **20261127**, and lexicographically sorted common query IDs. Each resample draws 100 question indices with replacement and applies the same indices to both systems. The 2.5th and 97.5th percentiles of the mean paired differences define the reported interval. Single-system intervals use the same procedure on that system's scores. Point estimates use unrounded per-query values, and tables round to four decimals.

These are **nominal question-bootstrap intervals conditional on the saved runs**. They do not include training-seed variation, repeated inference variation, checkpoint-selection uncertainty, or correction for multiple comparisons. Source-specific intervals resample questions only within that source. Inference uses the reported interval endpoints at their underlying precision; bootstrap mass at or below zero is distinct from a calibrated hypothesis-test p-value. Intervals spanning zero leave the direction of the difference uncertain. Formal equivalence would require a prespecified margin and an equivalence test.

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

*Table 1. All rows use the same 100 development questions. Selected checkpoint rows are subject to retrospective selection. Full-precision values and absolute 95% intervals for both metrics are in main results (`anc/main_results.csv`); all 40 evaluations are in evaluation table (`anc/all_evaluations.csv`).*

![Development Recall@10 learning curves](figures/learning_curves.png)

*Figure 1. Every saved checkpoint evaluation for each training architecture, including intermediate/resume checks. Lines connect measurements for readability and do not imply unmeasured scores. Checkpoint steps have unequal training cost. Numeric source: `anc/all_evaluations.csv`; generation: `anc/audit.py`. File access and the project repository are described in Section 6.*

![Development scores with nominal question-bootstrap intervals](figures/development_intervals.png)

*Figure 2. Absolute development-score intervals, conditional on each saved run. These intervals do not adjust for checkpoint selection or multiple comparisons; paired system comparisons must use Table 2 rather than visual overlap. Numeric source: `anc/main_results.csv`. File access is described in Section 6.*

### 4.2 Paired comparisons and interpretation

| A minus B | Recall@10 difference [95% CI] | Recall W/L | nDCG@10 difference [95% CI] |
|---|---:|---:|---:|
| R2s@80 single - Base single | +0.3175 [+0.2491, +0.3867] | 56/2 | +0.2232 [+0.1627, +0.2847] |
| R2s@80 single - R2s@0 single | +0.3275 [+0.2625, +0.3958] | 59/2 | +0.2299 [+0.1739, +0.2872] |
| R2b@60 fork - R2s@80 single | +0.0483 [-0.0008, +0.0992] | 16/8 | +0.0543 [+0.0144, +0.0965] |
| R2b@60 fork - R2s@80 width 3 | +0.0233 [-0.0175, +0.0650] | 13/8 | +0.0170 [-0.0193, +0.0539] |
| R2b@60 fork - R2s@80 width 4 | +0.0283 [-0.0133, +0.0700] | 14/9 | +0.0356 [+0.0010, +0.0711] |
| R2b@60 fork - R2a@80 messaging | +0.0508 [+0.0058, +0.0992] | 17/9 | +0.0578 [+0.0196, +0.0988] |
| R2b@60 fork - R2c@80 coordinator | +0.1025 [+0.0558, +0.1508] | 25/4 | +0.0997 [+0.0554, +0.1450] |
| R2s@80 single - R2c@80 coordinator | +0.0542 [-0.0017, +0.1100] | 21/7 | +0.0455 [-0.0024, +0.0934] |
| R2b@60 fork - R2b@60 single | +0.0725 [+0.0342, +0.1108] | 20/3 | +0.0407 [+0.0063, +0.0748] |
| R2b@60 fork - R2b@60 width 3 | +0.0067 [-0.0333, +0.0467] | 12/10 | +0.0071 [-0.0232, +0.0383] |
| R2b@60 fork - R2b@60 width 4 | -0.0017 [-0.0367, +0.0325] | 8/8 | +0.0147 [-0.0124, +0.0415] |
| R2s@80 width 3 - R2s@80 single | +0.0250 [-0.0158, +0.0683] | 9/7 | +0.0373 [+0.0025, +0.0747] |

*Table 2. A minus B; W/L counts per-question wins/losses for Recall@10, with ties omitted from that column but retained in resampling. All comparisons have n=100. Both metrics, wins, losses, ties, seed, and resample count appear in paired comparisons (`anc/comparisons.csv`).*

**Individual policy training.** R2s@80 exceeds the original R0 single-agent reference by 0.3175 Recall@10, with interval [0.2491, 0.3867]. Against the separately recorded R2s@0 run, the difference is 0.3275 [0.2625, 0.3958]. The two untrained runs score 0.2467 and 0.2367 and are reported separately to preserve the observed variation across stochastic executions and run contexts. The evidence supports a large improvement on this development slice for the recorded training run.

**Replication and context forking.** Replicating R2s@80 three times gives a Recall@10 increase of 0.0250 [-0.0158, 0.0683] over its single-agent run and an nDCG increase of 0.0373 [0.0025, 0.0747]. R2b@60 exceeds this width-three condition in Recall@10 by 0.0233 [-0.0175, 0.0650] and nDCG by 0.0170 [-0.0193, 0.0539]. Neither interval resolves a positive advantage. The comparison also uses different training histories and 61,711 versus 42,768 tokens per query. It cannot identify a causal benefit of forking at equal compute.

The weight-matched R2b controls isolate execution changes while retaining the checkpoint weights. Forking exceeds its own single-agent execution by 0.0725 Recall@10 [0.0342, 0.1108], and differs from its own width-three execution by 0.0067 [-0.0333, 0.0467].

**Decentralized forking versus fixed width four.** On the same 100 development questions, R2b@60 with forking scores 0.6125 Recall@10 and 0.5377 nDCG@10; four independent searchers using R2b@60 score 0.6142 and 0.5230. The observed Recall@10 scores are closely matched. Both allow four total agents, including the root in the forking configuration, but the recorded mean agent counts are 3.00 and 4.00. Recorded prompt-plus-completion usage is 61,711 and 61,856 tokens per query, respectively. These token totals are telemetry; the experiment does not enforce equal FLOPs or latency.

The paired forking-minus-width-four Recall@10 difference is -0.0017 with a nominal 95% question-bootstrap interval of [-0.0367, 0.0325]. The nDCG@10 difference is +0.0147 [-0.0124, 0.0415]. These intervals describe the precision of the observed differences for this saved evaluation. The description of similar observed Recall@10 is not a formal claim of equivalence: no equivalence margin or equivalence test was specified.

**Messaging and coordination.** Selected R2b@60 exceeds selected R2a@80 and R2c@80 in this dataset. These observations motivate follow-up comparisons under the implemented tool and turn budgets. Independent seeds, comparable initialization, and compute matching would help distinguish architecture effects from training-history and resource differences. R2s@80 combines higher point estimates than R2c@80 with fewer recorded tokens; intervals for both metric differences cross zero, leaving the performance ordering uncertain.

**Dataset heterogeneity.** The source-specific analysis is available in source comparisons (`anc/source_comparisons.csv`). The MuSiQue subset contains 44 questions spanning multiple hop counts, including two-hop questions. Source-level comparisons provide exploratory evidence of dataset-specific behavior. A hop-specific analysis would use explicit metadata filters, while a study of policy diversity would require a dedicated diversity measure or mechanism experiment.

### 4.3 Time accounting and compute matching

| Selected policy | Recorded arm clock at checkpoint evaluation (h) | Separate warm-start clock (h) | Sum (h) |
|---|---:|---:|---:|
| R2s@80 | 2.0181 | 0 | 2.0181 |
| R2b@60 | 3.1972 | 0.7731 | 3.9703 |
| R2a@80 | 6.4980 | 0.7731 | 7.2711 |
| R2c@80 | 6.4067 | 1.6876 | 8.0943 |

*Table 3. Values from `runs/track-b/<arm>/evals.jsonl` and warm-start records. The sum is accounting for two recorded stage clocks, not measured end-to-end cost.*

`Clock` accumulates process wall time across saved restarts. Checkpoint-evaluation values cover recorded process time, potentially including initialization, rollout generation, optimization, and evaluation. Separate R0 filtering and incompletely logged provisioning, idle, failure, recovery, and transfer intervals fall outside this accounting. The clocks therefore characterize recorded stage duration; optimizer GPU time and provider billing require separate measurements. Warm starts and skipped groups also affect the training effort represented by a checkpoint label.

R2a@80 and R2c@80 have close arm clocks and different warm-start totals. Table 3 reports observed checkpoint values and preserves those separate stages. R2b@60 and R2s@80 have different training budgets, while inference token usage varies even at a fixed agent count. These measurements contextualize the retrieval results; causal attribution requires comparable training histories and matched resource budgets, and financial evaluation requires measured deployment costs and business outcomes.

## 5. Secondary records and verification boundaries

The repository includes historical Track A and BrowseComp-Plus records, paper sections, generated tables, experiment designs, and transfer logs. However, this checkout's `runs/` contains only `track-b`; raw Track A result directories and prepared BCP evaluation files are absent. The saved transfer records report Recall@10 0.0424 for the five-turn R2a@80 pilot and 0.0167 for the expanded-context pilot, each on 20 BCP questions. These values are **record-level historical observations, not independently recomputed results in this revision**. Their records are included as `anc/track-a/track-b-bcp-pilot-5t.json` and `anc/track-a/track-b-bcp-pilot-16k.json`.

An apparent comparison with WideSeek must also disclose incomplete execution: `anc/track-a/ws-pilot.json` records 20 planned questions but only 11 present results and `complete: false`. The paper excludes it from the main comparison and does not present it as a completed 20-query baseline. Missing result policies and original traces must be resolved before a fair cross-model comparison.

Transfer observations motivate testing longer-document domains, but do not establish that document length alone caused failure or that company-specific fine-tuning solves it. BCP remained outside the Track B training data. No decrypted BCP query or document content is copied into this manuscript or audit outputs.

## 6. Reproducibility and evidence availability

The accompanying offline audit reads the historical artifacts without launching inference or training. Its reproduction command and environment are specified in the ancillary reproduction instructions. The ancillary file set contains the figure-source CSVs and the historical pilot records; these files can be inspected without access to the project repository. The included standalone score-reproduction script checks the main tables and paired intervals directly from the per-query numeric export. The audit requires the repository's `runs/track-b/`, prepared open datasets, and checkpoint copies. It recomputes aggregate means, counts, paired and source-specific intervals, split checks, and figure data. It also rehashes every locally present checkpoint using the repository's sorted relative-path/file-hash digest convention. Of 65 local checkpoint directories, 29 match the saved remote manifest and 36 match only historical `verified.json` receipts because their entries are absent from the current remote manifest. These provide two different levels of provenance. See checkpoint checks (`anc/checkpoint_checks.json`).

The audit reproduces means and counts for all 40 evaluations from 4,000 scored rows, verifies eight prepared-data/registry/title files, and checks the historical manuscript hash. It does **not** rescore saved rankings against qrels: the compact per-query exports contain scores and telemetry, not ranked IDs or complete model trajectories. The completed audit establishes aggregate consistency; it does not establish independent end-to-end metric correctness. See evaluation checks (`anc/evaluation_checks.json`) and audit summary (`anc/audit_summary.json`).

`logs/trackb/bootstrap.json` records ART 0.5.24, PyTorch 2.11.0+cu128, Transformers 5.2.0, PEFT 0.22.0, and Unsloth 2026.3.3; its vLLM version field is null. The training-time vLLM version remains unrecorded; the version proposed in a later R3 runbook describes a separate runtime configuration. The training sampling order uses seed 20261123. Generation and GPU nondeterminism are not fully seeded; one recorded training run per arm is not a multi-seed study.

Versioned code, the manuscript, figures, and numeric audit files are available in the [research Space](https://huggingface.co/spaces/jain98aayush/AgenticSearch-Research). The [release collection](https://huggingface.co/collections/jain98aayush/agenticsearch-paper-adapters-and-open-data-6b0a93bdf9d501e3a821d25c) includes four selected LoRA adapters; the [dataset repository](https://huggingface.co/datasets/jain98aayush/AgenticSearch-OpenMultiHop) provides prepared questions, passage-ID judgments, and frozen split IDs under their source licenses. Model/harness locks and package lockfiles accompany the code. Base weights and the Wikipedia index are linked upstream. Full historical traces are not distributed; independent model reruns remain subject to the lineage limitations above.

Verification on this working tree: `make test` passed 206 tests with two skips (search 6 passed/2 skipped, gateway 72, orchestrator 46, evaluation 60, training 22). These are unit and contract checks, not additional model evaluations.

## 7. Limitations and conclusion

The principal limitations are one model scale, one training trajectory per arm, adaptive development-set reuse, approximate relevance labels, unequal initialization and budgets, incomplete runtime lineage, repeated log entries, and absent raw ranking replay. The results establish a passage-retrieval foundation for future evaluation of answer correctness, citation faithfulness, privacy, production latency, and enterprise applications. Source-stratified analyses offer exploratory insight into dataset-specific behavior; broader samples and statistical adjustment would strengthen comparisons across architectures.

The recorded single-agent training run substantially improves development retrieval. Dynamic forking without messaging and four independent searchers using the same trained checkpoint achieve closely matched observed Recall@10 scores on the 100-question development set, with a higher nDCG@10 point estimate for forking. The paired intervals and resource measurements in Section 4 characterize that comparison. Broader claims would require frozen selections, fresh evaluation, seed variation, and measured compute matching. The present contribution is a reproducible account of the measured policy-training gains and execution tradeoffs.

The commercial relevance is a testable component-level proposition: a specialized retrieval policy could support evidence-dependent business workflows and an ontology-guided application.

## AI assistance disclosure

OpenAI Codex assisted with repository inspection, preparation of the offline audit code, statistical-table and figure generation, literature lookup, manuscript drafting, editing, and preparation of the submission files. The reported model-training and inference measurements are derived from pre-existing experimental artifacts; AI assistance did not generate new model-evaluation results for this manuscript. The author is responsible for reviewing and verifying all content, references, analyses, and claims.

## References

1. Menlo Ventures (2026). *2026: The State of Enterprise AI.* Industry report; survey and market-model estimates. [Source](https://menlovc.com/perspective/2026-the-state-of-enterprise-ai/).
2. Gerosa, M., Hermansen, A., Lai, A., and Lawson, A. (2025). *The State of Sovereign AI.* Linux Foundation Research, Futurewei, and LF AI & Data. [Source](https://www.linuxfoundation.org/research/state-of-sovereign-ai).
3. Stanford Institute for Human-Centered Artificial Intelligence (2025). *The 2025 AI Index Report.* Stanford University. [Source](https://hai.stanford.edu/ai-index/2025-ai-index-report).
4. Open Source Initiative. *The Open Source AI Definition, version 1.0.* Accessed 28 November 2026. [Source](https://opensource.org/ai/open-source-ai-definition).
5. NVIDIA. *Auto Ontology.* Software and project documentation; accessed 28 November 2026. [Source](https://github.com/NVIDIA/auto-ontology).
6. Chen, Z., et al. (2025). *BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent.* [arXiv:2508.06600](https://arxiv.org/abs/2508.06600).
7. Gen-T Team, T-Tech (2026). *T-Search: an open agentic retriever for hard search.* Technical release, 24 July. [Author release](https://t-tech-t-search-blog.hf.space/).
8. Yao, S., et al. (2022/2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* [arXiv:2210.03629](https://arxiv.org/abs/2210.03629).
9. Jin, B., et al. (2025). *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.* [arXiv:2503.09516](https://arxiv.org/abs/2503.09516).
10. Chen, M., et al. (2025). *ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning.* [arXiv:2503.19470](https://arxiv.org/abs/2503.19470).
11. Lan, X., et al. (2026). *SearchSwarm: Towards Delegation Intelligence in Agentic LLMs for Long-Horizon Deep Research.* [arXiv:2606.09730](https://arxiv.org/abs/2606.09730).
12. Xu, Z., et al. (2026). *WideSeek-R1: Exploring Width Scaling for Broad Information Seeking via Multi-Agent Reinforcement Learning.* [arXiv:2602.04634](https://arxiv.org/abs/2602.04634).
13. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
14. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
15. OpenPipe (2025). *ART*, release 0.5.24. [Versioned software package](https://pypi.org/project/openpipe-art/0.5.24/).
16. Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR, pp. 758-759. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114).
17. Lin, J., et al. (2021). *Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations.* SIGIR. [Author-hosted paper](https://cs.uwaterloo.ca/~jimmylin/publications/Lin_etal_SIGIR2021_Pyserini.pdf).
18. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906).
19. Yang, Z., et al. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* EMNLP. [arXiv:1809.09600](https://arxiv.org/abs/1809.09600).
20. Ho, X., et al. (2020). *Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps.* COLING. [arXiv:2011.01060](https://arxiv.org/abs/2011.01060).
21. Trivedi, H., et al. (2022). *MuSiQue: Multihop Questions via Single-hop Question Composition.* TACL. [arXiv:2108.00573](https://arxiv.org/abs/2108.00573).
22. Qwen Team (2025). *Qwen3-4B-Instruct-2507.* [Official model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
