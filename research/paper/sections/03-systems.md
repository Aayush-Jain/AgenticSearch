# 3. Systems

All variants use the same harness (`t-search-harness@997a0ba`), search service and fusion (RRF, k=60, top 10). The variant registry is `configs/variants.yaml`.

- **A:** BM25 only over the raw question.
- **B:** one T-Search agent on the raw question.
- **C:** `max_agents` independent T-Search agents on the raw question, fused with RRF. Its first agent reuses B's rollout.
- **C-matched:** C restricted to the number of agents D1 used on each query. This is the equal-agent control for D1, derived from C's rows at no extra compute.
- **D1:** Qwen3-4B plans up to `max_agents` foci, one T-Search agent per focus, then RRF.
- **D2:** D1 with one agent held back for a follow-up chosen by an assessor that sees 1,200 characters per document.
- **D2-deep:** D1's full first wave, then:
  - the coordinator splits the question into clues;
  - it reads the top 5 fused documents in 1,000-word chunks (up to 8 per document) against those clues;
  - weighing clue coverage together with the agents' covered and unresolved concepts, it launches at most one follow-up agent.
- **E variants** add messaging between agents. **F variants** let agents spawn peers or children, which no untrained model did (Section 6).

```mermaid
flowchart LR
  q[Question] --> plan["Qwen3-4B plan: up to max_agents foci"]
  plan --> w1[T-Search agent 1]
  plan --> w2[T-Search agent 2]
  plan --> w3[T-Search agent 3]
  w1 --> rrf1[RRF fusion]
  w2 --> rrf1
  w3 --> rrf1
  rrf1 --> read["Deep read: clues x top-5 docs, 1,000-word chunks"]
  read --> assess{"Assessor: gaps left?"}
  assess -->|yes| fu[Follow-up T-Search agent]
  assess -->|no| out[Top-10 ranking]
  fu --> rrf2[RRF over all agents]
  rrf2 --> out
```
