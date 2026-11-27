# astra-dev: Frontier reference - GPT 6.1 Sol via Codex with only our BM25 tool

Status **done** (legacy). Dataset `bcp`, slice `dev:6-10` (0 queries). Updated 2026-11-22T15:32:41+00:00. Generated from runs/astra-dev; edit research/experiments/<exp>.yaml, not this file.

**Rationale:** How far is a frontier model from T-Search with the same tool and search budget? Codex runs gpt-6.1-sol (high) with web search, shell and plugins disabled; the only data source is our BM25 MCP server (at most 70 searches per agent). A closed-book mode measures how much the model answers from memory.

**Constraints:**
- Decrypted BCP queries went to OpenAI for this pilot only, with explicit approval; any other third party needs new approval.
- Every run's event log is audited; a web search, shell command or other tool server invalidates the query.

**Phases:**
- astra: astra-1, astra-n, astra-closed — `sid-eval astra --experiment astra-dev --dataset bcp --slice dev:6-10`

## Setup

| Variant | Model | Quant | Coordinator | Slots | max_agents | Deadline (s) | Harness |
|---|---|---|---|---|---|---|---|

## Results (present queries)

| Variant | n | Recall@10 [95% CI] | nDCG@10 [95% CI] | Agents | Tokens / query |
|---|---|---|---|---|---|

## Operations

- First / last finished query: – / –
- Wall hours: –; summed query hours: –
- Log counts: {'errors': 0, 'batch_failures': 0, 'batch_retries': 0, 'service_restarts': 0}
- Launcher: –

## Verdict

Recall@10 0.889 (one agent) and 0.911 (up to 3 agents) vs T-Search B 0.503 on the same 5 queries; closed-book answered 1 of 5. Frontier reference only - not comparable compute; scored by the separate astra runner (runs/astra-dev/summary.md), so this record has no per-query rows.
- Astra searched about half as much as T-Search (24 vs about 48 searches per query).
- Multi-agent added little (0.911 vs 0.889).
