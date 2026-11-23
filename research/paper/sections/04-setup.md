# 4. Experimental setup

**Data:**
- BrowseComp-Plus (830 queries; 100,195-document corpus). It is evaluation-only: never used for training or tuning prompts.
- Every experiment first runs the fixed 20-query `pilot` slice. The rest of dev confirms winners; the 100-query held-out set is used only for the final comparison.

**Models and serving (one Apple M5 Pro, 64 GB):**
- **Search agents:** T-Search (35B MoE, about 3B active), GGUF Q5_K_M, served by llama.cpp b12521 with 3 slots × 65,536 context, MTP speculative decoding, f16 KV cache.
- **Coordinator:** Qwen3-4B-Instruct-2507 Q8_0 (2 slots × 16,384 context), temperature 0.
- **Retrieval:** BM25 (pyserini), 512-token snippets.
- **Run settings:** per-query deadline 5400 s; `max_agents` 3 (4 in pilot-d4).

**Metrics:**
- Recall@10 under the T-Search protocol (truncate to 10, map to documents, deduplicate) against the evidence qrels;
- nDCG@10, gold-document recall, tokens and agents per query;
- paired bootstrap 95% CIs (10k resamples, seed 20261119).

**Reproducibility:** each experiment has a design file (`research/experiments/`) and an auto-generated record (`research/records/`) that captures:
- model files and hashes, quantization;
- harness commit and sampling settings;
- slots, deadline and caps;
- per-query scores;
- log counts.
