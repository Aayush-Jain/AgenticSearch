# Search swarms for multi-constraint retrieval: a small-compute study

**Status:** Track A write-up (laptop pilots, 20 queries; runs stopped 2026-11-22). Numbers come from `research/records/` and `research/paper/generated/`. Track B (RL) is a plan only.

## Abstract

Deep-research queries such as BrowseComp-Plus combine many constraints. A single search agent tends to run out of context and search budget before it has covered every constraint. We test whether coordinating several search agents recovers more gold evidence than one agent, and more than the same number of independent agents, at comparable compute.

On a laptop with open models (T-Search, a 35B MoE search agent, and a Qwen3-4B coordinator) and BM25 over BrowseComp-Plus, we compare:
- one agent;
- independent agents fused with reciprocal rank fusion;
- a coordinator that splits the question into sub-questions;
- a coordinator that also reads the evidence and launches a follow-up agent.

**Several agents clearly beat one.** On a fixed 20-query BrowseComp-Plus slice, the coordinator with evidence reading and a follow-up agent raises Recall@10 from 0.406 to 0.532 with 3+1 agents, and to 0.557 with 4+1. Both gains have 95% CIs excluding zero.

**Coordination beats independent agents only within noise.** At equal agent counts, coordination leads independent agents by 0.02–0.05 Recall@10 in every comparison, which is under our pre-set 0.1 margin for 20 queries. Reading the evidence mostly improves ranking (nDCG@10 +0.025 to +0.039) rather than coverage. Adding a fourth agent does not help.

We also find that no untrained open model spawns peer agents on its own. We outline a 50 GPU-hour reinforcement-learning study comparing a decentralised swarm with a central coordinator at the same model size and training budget.
