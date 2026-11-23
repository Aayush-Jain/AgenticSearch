# 2. Hypotheses

Source of truth: `research/hypotheses.yaml`.

- **H1, decomposition beats independent sampling.** D1 vs C-matched (the same number of agents per query) and vs C.
- **H2, reading plus follow-up beats one-shot planning.** A central coordinator with deep evidence reading and one follow-up agent (D2-deep) beats one agent (B) and independent agents (C, C-matched).
- **H3, messaging adds unique relevant evidence.** E-D1 vs D1.
- **H4, spawning needs training.** Prompt-only models do not spawn peers.
- **H5, decentralised beats centralised under equal training.** At the same model size, agent cap and RL budget, a decentralised swarm trained with a shared team reward beats a central coordinator trained the same way, and the gap widens with training.

**Decision rule on 20 queries:** Recall@10 gaps under 0.1 are ties. Confirm winners on the rest of the dev split before any held-out run.
