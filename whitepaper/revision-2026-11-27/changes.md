# Changes and verification record

New manuscript: `whitepaper/whitepaper_research_revision_2026-11-27.md`.

The original `whitepaper/whitepaper.md`, its existing figures and scripts, old research records, experiment designs, training code, harness, checkpoints, and data were not edited. Pre-existing working-tree changes were preserved. Nothing was committed, pushed, or published.

## What changed

- Reframed the work as an exploratory development study and added a Related Work section with 17 specific primary-source/model/software references.
- Recomputed all 40 available Track B evaluation aggregates from 4,000 per-query rows; verified counts, query-set identity, duplicates, and recorded failure counts.
- Added absolute-score and paired 95% question-bootstrap intervals with an explicit seed/order/resampling protocol, full-precision CSVs, per-source analysis, and two newly generated figures.
- Removed the universal architecture ranking, “beats every baseline,” strict-dominance, causal gain attribution, unverified cost/ROI, mechanistic diversity, and enterprise-transfer conclusions.
- Exposed the strongest weight-matched control: R2b@60 width-four Recall@10 is 0.6142 versus 0.6125 with forking. The width-three comparison is unresolved; agent counts are not compute matching.
- Documented development reuse, approximate support-to-passage mapping, source/hop counts, distinct base observations, warm starts, clock semantics, seed limitations, and missing raw-ranking replay.
- Rehashed 65 local checkpoint folders: 29 against current manifests and 36 against historical verification receipts. Verified six prepared-dataset files and two corpus registry/title files. This does not independently rebuild the index or prove model lineage.
- Recorded R2a replayed episode-log entries, actual batch/checkpoint counts, R2c's one dropped training episode, actual adapter parameter count/F32 storage/264.3 MB size, and Qwen-versus-Unsloth base metadata inconsistency.
- Separated historical BCP aggregate records from verified results and disclosed the incomplete WideSeek baseline (11 present of 20 planned).
- Created a prospective pending protocol for fresh confirmation, independent training seeds, inference repeats, compute matching, failure reporting, and independent ranking replay. No new model experiment was run.

## Validation

`make test`: 206 passed, 2 skipped. All audited evaluation summary values agree at their recorded rounding precision. Every checked data-file and checkpoint digest agrees with its stated reference. Figures were visually inspected. Local manuscript links and generated tables were checked. The original manuscript SHA-256 is preserved in `baseline.json` and checked again at delivery.

The audit establishes consistency with saved numeric exports, not end-to-end correctness of their originally scored rankings. Remaining historical runtime and duplicate-log ambiguities are disclosed rather than repaired by inventing data.
