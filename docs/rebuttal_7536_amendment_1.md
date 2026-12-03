# REBUTTAL-7536 — Amendment 1: fallback run order (Gabriel, 2026-12-03)

**Status: FROZEN BEFORE ANY E1 OR E2 SCORE (2026-12-03 19:2xZ; `audioldm-7536/scores/` on the GPUQ remote was empty, and no
E1/E2 clip had been generated).** Sidecar `docs/rebuttal_7536_amendment_1.md.sha256`. This amends
`docs/rebuttal_7536_analysis_addendum.md` (sha256 `386c7942…`, unchanged). The E1 and E2 protocols are unchanged.

## Change

Addendum §1 said that if the fallback runs, e0 is followed by e0d and then e2r1. That order is replaced by:

**e0 → e2r1 → e2r2 → e0d** (each followed by its scoring job).

Reason (Gabriel): dense only feeds the interval of the gap-closed ratio ρ, and the rebuttal needs both seed replicates.

Without the fallback (frozen r0 scores delivered by the end of e1b) the order stays e1a → e1b → e2r1 → e2r2. e0d is not run on
that path unless the dense per-prompt scores are missing.

## Reporting of ρ until e0d is scored

`ρ(d) = (recovered2 − P)/(dense − P)`, P ∈ {pruned2_A, pruned2_raw}, is reported as a point estimate. The numerator is the paired
mean of the available per-prompt scores; the denominator uses the **committed dense mean**
(`configs/research/xsev_dense_192_control_result.json`, means `dense_short`, `dense_native`, 192 prompts). The 95 % interval is
marked **pending**. Once e0d is scored (or the frozen dense output is delivered with its committed sha256 `e8029325…`), ρ is
reported as a ratio of means with its prompt-bootstrap interval, as the protocol specifies.

## Nothing else changes

Estimands, readings, scorer, validation gate and reporting format are as in the addendum. Code:
`scripts/research/rebuttal_verdict.py` (`verdict_e1`: committed-dense-mean ρ with a pending interval when dense per-prompt scores
are absent), tested in `tests/research/test_rebuttal_verdict.py`.
