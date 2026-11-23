# 1. Introduction

Multi-constraint queries ask for an entity that satisfies several loosely related facts at once. Answering one means covering many search paths and checking evidence against every constraint.

A single agent faces two limits:
- its context fills up with partial evidence;
- its budget (rounds, tokens, deadline) runs out before every constraint is covered.

**Hypothesis:** spreading the work over a swarm should recover more of the gold evidence. The swarm can include any of:
- several agents with divided focus;
- a reader that checks coverage and sends targeted follow-ups;
- eventually, peers that fork and message each other.

This only counts if the gain does not come merely from running more agents.

**Contributions:**
1. A controlled ladder of retrieval systems on one serving stack and one fixed 20-query set:
   - one agent;
   - independent agents;
   - agents with a decomposed plan;
   - a decomposed plan plus a coordinator that reads evidence and adds a follow-up.

   Paired bootstrap comparisons, plus an equal-agent control (C-matched).
2. An automatic experiment record (schema, ledger, generated tables) so every number in this paper traces to a run.
3. Negative results: prompt-only spawning does not happen, and an off-the-shelf wide-search model (WideSeek-R1-4B) fails in this setting.
4. A budgeted RL design (one A100-40GB, 50 h) testing whether a trained decentralised swarm beats a trained central coordinator.
