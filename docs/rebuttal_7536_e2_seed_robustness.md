# REBUTTAL-7536-E2 — frozen protocol: generation-seed robustness of the 83 % duration interaction

**Status: FROZEN BEFORE ANY OUTPUT (2026-12-03).** Nothing below may be edited after the first E2 WAV exists; sha256 sidecar
`docs/rebuttal_7536_e2_seed_robustness.md.sha256` committed with it, before any E2 job is queued. Supplementary check for the
ICASSP 2027 rebuttal of paper #7536; it cannot change any frozen result.

## 0. Question

The main 83 % experiment generated one sample per prompt and condition (manuscript, limitations: "One generated sample per
prompt and condition in the main study leaves variation across diffusion seeds unresolved"). The two-seed 65 % data
(Gate 0 / phenomenon, severity 1) do not address the 83 % duration interaction. E2 asks how much the reported R and J move
when only the initial diffusion noise changes.

**Generation-seed robustness, not training-seed reproducibility.** Every replicate uses the same two released/reconstructed
models; only x_T changes. Nothing here speaks to independent training runs.

## 1. Design

* Systems: `pruned2_A` (the submitted P: A′ selection on the dense EMA) and `recovered2` (released recovered, EMA). Same
  builders as the frozen run (`reversal_xsev_gen.build_backbone`).
* Same 192 AudioCaps prompts, `ac_short` 3.84 s and `ac_native` 10.24 s, DDIM 50 / guidance 2.5 / η 0 / fp32 / one sample,
  Tesla T4, torch 1.13.1+cu117.
* Replicates r = 1, 2 by the existing deterministic derivation `seed = int(sha256(GEN_SALT|ytid|r)[:8])`,
  `GEN_SALT = RECOVERY-CROSS-SEVERITY-REP-1|GENERATION|2026-08-30` (the frozen r0 is r = 0 of the same rule; the frozen 64×3
  music cells used r = 0,1,2 of the same rule). Both systems receive the same x_T per (prompt, duration, r).
* Replicate 0 is the frozen generation, retained unchanged. **1 536 new clips**: stage e2r1 (768: both systems × both
  durations × r1) completes before stage e2r2 (768) starts.
* Same compatibility gates as E1 §2 (one smoke job serves both).

## 2. Scorer and bootstrap

As E1 §3: one seed-once 192-clip fused-CLAP call per (system, duration, replicate) cell — never a 576-clip batch — CPU,
B = 10 000, namespace `REBUTTAL-7536|BOOTSTRAP|2026-12-03`, unit = prompt. Prompt-clustered: per prompt, the replicates are
averaged (or differenced) first and the 192 prompt values are resampled, so paired conditions stay together.
→ `configs/research/rebuttal_7536_e2_result.json`.

## 3. Estimands

* Per replicate r ∈ {0,1,2}: `R_r(3.84)`, `R_r(10.24)`, `J_r`, each with its prompt-bootstrap CI.
* **Primary:** pooled over the three replicates, `R̄(d)` and `J̄` from the per-prompt mean of the three paired differences.
* `J(r1,r2) − J_r0` (mean of the two new replicates minus the original, per prompt): sensitivity of the submitted number to
  its particular noise draw.
* Within-prompt seed SD (per system and duration, mean over prompts of the unbiased 3-seed variance), between-prompt SD of the
  3-seed means and its version corrected for the averaging, and the within-prompt SD of the per-prompt J across seeds.

## 4. Pre-specified readings

* **Robust to generation seed:** `lo95(J̄) > 0` **and** every per-replicate `J_r` point estimate > 0. Reported with all three
  `J_r` and their CIs.
* **Seed-sensitive:** `lo95(J̄) > 0` but some `J_r ≤ 0`, or `lo95(J̄) ≤ 0` → stated as such; the manuscript's single-draw
  numbers are then described with the pooled values beside them.
* `J(r1,r2) − J_r0`: CI excludes 0 → the submitted draw sits measurably above/below the new draws (sign stated); otherwise "no
  difference detected" — not evidence of equivalence; "within ±0.025" only if the whole CI lies inside it.
* Variance components are descriptive.
* If e2r1 completes and e2r2 does not: the two-replicate analysis (r0, r1) is the reported result; a partial r2 is not analysed.

## 5. Budget and order

GPUQ, Kaggle T4, free quota. Planning reference ≈ 5 T4-h (Lightning); replaced by the smoke measurement before launch. Order:
[after E1 e1a, or in parallel only if the lane allows] e2r1 → e2r2 → CPU collection/scoring/verdict → ledger
REBUTTAL-7536-E2-RESULT.
