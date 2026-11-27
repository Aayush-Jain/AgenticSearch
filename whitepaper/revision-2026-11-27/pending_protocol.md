# Confirmatory protocol draft

Status: PENDING. Written 27 November 2026 after the development results were known. This is a prospective plan for future runs, not a preregistration of historical experiments and not a launch record. No model or GPU job has been started by this revision.

## Required inputs and freeze

Before running, resolve the actual training base/quantization revision, ART/vLLM runtime version, dataset hashes, and complete frozen agent prompts and environment overrides. Preserve the current harness pin. Save a new experiment YAML with actual execution budget, runtime identity, approved launch scope, immutable checkpoint digests, and failure policy; do not change old arm definitions. Publish its hash before scoring. Preserve warm starts and checkpoints.

Candidate fixed checkpoints for inference comparisons are R2s@80, R2b@60, R2a@80, and R2c@80. The single-seed inference evaluation alone cannot settle training-seed robustness. Include R2b@60 with fork disabled at widths one, three, and four, and R2s@80 at widths one, three, and four. Include untrained single and width controls as resources permit. Declare every omitted row before launch.

## Evaluation split

Candidate confirmation set: the 400 IDs in `opendev/dev500` outside `ckpt100`, in existing frozen order. First verify that no external/local run used them for selection; absence of such files in this checkout is insufficient proof. If already used, create an independent source-dev subset with a documented leakage/overlap check instead. Do not inspect its outcomes to alter prompts, checkpoints, seeds, caps, or stopping decisions. The old 100 questions remain development-only and must not be pooled into a supposedly untouched 500-query test estimate.

Predeclare primary endpoint Recall@10 and the primary mechanistic contrast R2b@60 fork minus R2b@60 width-three. This keeps policy weights and mean number of agents close but does not ensure token matching. Report the width-four contrast and nDCG as secondary. The R2b minus R2s contrast addresses whole trained systems, not an isolated forking mechanism. Treat source and hop strata as secondary/exploratory.

## Repeats, seeds, and analysis

Target three inference repeats per query/system, using distinct documented generation seeds where supported. Preserve the pairing of query/repeat identifiers and record unseeded components. Average repeated scores within query before the primary paired query bootstrap; do not count 400 queries times three repeats as 1,200 independent questions. A hierarchical query/repeat bootstrap may supplement this estimate.

For a training-seed study, target at least three independent training runs per arm with documented model, sampler, and generation seeds. Keep initialization and sampled training exposure comparable where feasible. Report all seed-level outcomes, mean and dispersion, and distinguish seed uncertainty from query uncertainty; three seeds provide limited estimation precision. Freeze checkpoint selection on development only, then evaluate those choices once on confirmation data. Never select seeds by their test score.

Use 10,000 question-bootstrap resamples, seed 20261127, sorted common IDs, full-precision scores, 95% percentile intervals, and wins/losses/ties. Specify the primary contrast before launch; if promoting multiple secondary comparisons to confirmatory hypotheses, predeclare a multiplicity procedure rather than selecting those whose intervals exclude zero. No target CI width is guaranteed. A CI containing zero does not demonstrate equivalence.

## Fair resource comparisons

Separate three experiments:

1. Weight-matched inference ablations: same checkpoint, source set, serving engine, cap definitions, and failure handling. Record per-query tokens, model calls, search calls, wall time, and GPU utilization. For token matching, predeclare budget enforcement and count inherited and repeated context; equal mean agents is insufficient.
2. Shared-initialization architecture training: same base/warm-start or explicitly factorial warm-start controls; compare successful updates, sampled episodes, and measured tokens as well as elapsed time. Include R0 filtering, SFT sampling/training, RL, evaluation, initialization, and recovery separately in total-cost accounting.
3. Fixed total-training-budget comparisons: choose checkpoints according to a budget rule frozen before confirmation scores are read. If only sparse checkpoints exist, report nearest achieved budgets and residual mismatch; do not interpolate outcomes and call them measurements.

These are complementary controls. Truncating a forking system after seeing its results is not a valid compute match. A strict dominance claim requires joint uncertainty and a predeclared resource metric.

## Failures and export

Assign immutable run/query/repeat/attempt IDs. Save ranked passage IDs, qrels/version hashes, score components, termination reasons, complete resource telemetry, and replay provenance. Preserve every attempt; make retries explicit. Score valid empty outputs as zero. Predeclare a bounded retry policy for infrastructure errors; report requested, completed, excluded, and missing counts, plus zero-imputation sensitivity if exclusions remain. Do not silently substitute easier queries. Recompute metrics independently from the saved rankings before release.

Do not overwrite append-only historical training logs. Reconcile repeated R2a run IDs against timestamps and successful optimizer/checkpoint events in a separate derived record; retain ambiguous attempts with an explicit status rather than arbitrarily deduplicating them.

## BCP and execution scope

The separate BCP held-out-100 evaluation remains pending its explicit go-ahead. Keep BCP evaluation-only, out of training, and off Colab or other unapproved third parties. The historical pilot must first recover raw outputs and its intended missing-data policy; the WideSeek record is incomplete. No decrypted benchmark text belongs under research or in public artifacts.

This local checkout lacks the runnable base weights and recorded CUDA environment. Provisioning a remote GPU, restoring the environment, and measuring a short open-data timing pilot are prerequisites to a defensible duration estimate. The historical R3 runbook's estimate is not a measurement or a promise for the expanded matrix above. Fill launch approvals and actual budget in the new design before execution.
