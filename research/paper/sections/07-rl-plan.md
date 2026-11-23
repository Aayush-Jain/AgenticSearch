# 7. Planned study: decentralised vs centralised under equal RL budget

This study is planned and not run yet; the full design is in `research/experiment_plan.md` (Track B).

**Arms:** both use Qwen3-4B-Instruct-2507 with LoRA on one A100-40GB, 50 h in total (about $50–100).
- **Swarm (R2a):** peers search, fork and message, with up to 4 agents.
- **Central coordinator (R2c):** the D2-deep architecture, all 4B, with 3+1 searchers. One LoRA plays both the coordinator and searcher roles.

**Shared conditions:**
- the same team reward: fused Recall@10 against gold passages, quality only;
- the same data: HotpotQA, MuSiQue and 2WikiMultiHopQA over 2018 Wikipedia with BM25;
- equal training hours.

The swarm gets a short warm start from forced-fork episodes, because untrained models never spawn.

**Evaluation:**
- 500 held-out open dev questions, with checkpoints every 20 steps (evaluated on the laptop);
- the swarm with messaging switched off, as an ablation;
- untrained baselines;
- a Qwen + T-Search reference line on the same questions;
- BrowseComp-Plus as a transfer check only.

**Directional signal:**
- the swarm beats the trained coordinator by 0.03–0.05 Recall@10, with a CI excluding zero;
- the gap widens across checkpoints;
- switching messaging off costs at least 0.03.
