# REBUTTAL-7536 — analysis addendum: decisions of 2026-12-03, scorer validation, estimands and readings

**Status: FROZEN BEFORE ANY E1 OR E2 SCORE (2026-12-03).** The sha256 sidecar `docs/rebuttal_7536_analysis_addendum.md.sha256`
is committed with this file before any E1/E2 clip is scored. Nothing below may be edited after the first score file exists.

This addendum goes with the two frozen protocols, which stay unchanged:
`docs/rebuttal_7536_e1_raw_baseline.md` (sha256 `71697fd6…`) and `docs/rebuttal_7536_e2_seed_robustness.md` (sha256 `462a1da6…`).
It records Gabriel's decisions of 2026-12-03 (Addition A, Addition B, run order) and restates every estimand and reading in one
place. It does not change any definition or reading. Where it is more specific (scorer environment, validation gate, reporting
format) it governs.

## 1. Decisions (Gabriel, 2026-12-03)

* **Full stages approved.** After the smoke job passes: e1a, e1b, e2r1, e2r2, in that order. If the smoke job fails: stop, report,
  queue nothing.
* **Frozen 83 % scores.** Gabriel tries to recover `xsev_sev2_groups_out.json` and the frozen `pruned2_A` / `recovered2` clips from
  the Lightning Studio. If they have not been delivered when e1b finishes, the fallback runs before e2r1: **e0** (`pruned2_A`,
  `recovered2`, r0, 768 clips) first, then **e0d** (`dense`, r0, 384 clips). Dense is only needed for the gap-closed ratio ρ.
* **Lightning is not touched** by the agent.
* **Queue.** Other projects' jobs are not cancelled or modified. This project's pending jobs are moved ahead of other projects'
  pending jobs by changing the order of `queue.json` entries only (`scripts/research/rebuttal_gpuq_order.py`).
* **Scoring** runs as a Kaggle CPU job (`scripts/research/rebuttal_score_job.py`) that writes score files to the same GPUQ
  remote (`audioldm-7536/scores/<cell>.json`). Nothing is scored on the workstation.
* **Not edited:** the rebuttal text, the README, the manuscript.

## 2. Scorer and validation gate (Addition A)

* Environment: the frozen `.venv-metrics` pin set `docs/sa3/metrics_requirements.txt`: torch 2.2.2+cpu, transformers 4.30.2,
  librosa 0.11.0, numpy 1.26.4; fused CLAP `laion/clap-htsat-fused` rev `365dea6ef167def6676140ed93bbc43f84dabb28`. These are the
  versions recorded in the committed xsev scorer provenance. The job refuses to score in any other environment.
* Convention: each (system, context, replicate) cell is **one 192-item call** in AudioCaps prompt_index order 0..191, captions
  from `configs/research/xsev_audiocaps_manifest.json` (the frozen `xsev_score_emit` order), one `np.random.seed(20260826)`
  per call (`gate0_clap_scorer`, `r2_verdict.score_groups`). A cell is never scored shard by shard. A cell with fewer than 192
  verified clips is refused.
* **Gate before any E1 or E2 verdict.** At least one route must hold:
  * **Route 1:** the frozen clips (uploaded as `frozen__<system>__<context>__r0`), scored by the job, reproduce their frozen
    per-prompt scores within **1e-5** (max |difference| per cell). Both durations must be covered. The delivered
    `xsev_sev2_groups_out.json` is used only if its sha256 equals the committed
    `6235857f87b5e9e2cb44cc3c7a3c42627ad234262eb631c2df20fdb737b8f7dc` (`xsev_dense_192_control_result.json`, `inputs`).
  * **Route 2:** the regenerated e0 cells reproduce the four group means in `configs/research/xsev_result.json` (PRIMARY_A
    means of `pruned2_A` and `recovered2` at 3.84 s and 10.24 s) within **1e-4**.
* Status: PASS (a route holds), FAIL (a complete route fails and none holds), PENDING (no route is complete). **FAIL: stop and
  report, no verdict.** Dense e0d means are compared with `xsev_dense_192_control_result.json` for information only.
* Nothing is tuned to pass the gate: no change of thread count, BLAS flags, crop, order or environment.
* Every score file records the 192 WAV sha256 values, the scorer environment, the CPU model and the GPUQ job. All score files
  used in a verdict must come from the same scorer environment (versions), or the verdict is refused.

## 3. Estimands (definitions unchanged from the protocols)

Paired per prompt over the 192 AudioCaps prompts, d ∈ {3.84 s, 10.24 s}. Every estimand is reported with its point estimate,
two-sided 95 % percentile bootstrap interval over prompts (B = 10 000, namespace `REBUTTAL-7536|BOOTSTRAP|2026-12-03`) and n.

**E1** (protocol E1 §4):

| estimand | definition | role |
|---|---|---|
| `R_rawP(d)`, `J_rawP` | recovered2 (EMA) − pruned2_raw; `J = R(10.24) − R(3.84)` | **primary** |
| `R_raw2(d)`, `J_raw2` | recovered2_raw − pruned2_raw | secondary |
| `O_P^A(d)` and `O_P^A(10.24) − O_P^A(3.84)` | pruned2_raw − pruned2_A (convention + seam) | offset |
| `O_P^B(d)` and its duration difference | pruned2_raw − pruned2_B (weight convention only) | offset |
| `O_R(d)` and its duration difference | recovered2_raw − recovered2 | offset |
| `ΔJ` | `J_rawP − J_A` per prompt (= −[O_P^A(10.24) − O_P^A(3.84)]) | change of the paper's J |
| levels | mean CLAP of every system and duration | descriptive |
| `ρ(d)` | (recovered2 − P)/(dense − P), P ∈ {pruned2_A, pruned2_raw}, ratio of means | dense-gap recovery |

Under the e0 route, `pruned2_B` has no per-prompt scores because it is not regenerated. `O_P^B` is then reported as a point
estimate from the committed means, with the interval marked "not available".

**E2** (protocol E2 §3): per replicate r ∈ {0, 1, 2}: `R_r(3.84)`, `R_r(10.24)`, `J_r`. Primary: pooled `R̄(d)`, `J̄` from the
per-prompt mean of the three paired differences. `J(r1,r2) − J_r0`. Within-prompt seed SD, between-prompt SD of the 3-seed means
and its corrected version, within-prompt SD of the per-prompt J. Prompt-clustered: replicates are combined per prompt before the
192 prompts are resampled.

## 4. Readings (unchanged from the protocols)

* E1: `lo95(J_rawP) > 0` → the duration interaction holds against the released raw pruned baseline. Otherwise "not confirmed
  against that baseline", with its interval.
* `ΔJ` and every offset: interval excludes 0 → NEGATIVE / POSITIVE with the signed amount. Interval includes 0 → "no difference
  detected"; **non-significance is never read as equivalence**. "Within the project's SESOI (±0.025)" only if the whole
  interval lies inside ±0.025, still without an equivalence claim.
* `J_raw2` is secondary and does not replace `J_rawP`. Training-run reproducibility is not addressed.
* E2: robust to generation seed iff `lo95(J̄) > 0` and every `J_r` point > 0. Otherwise seed-sensitive, stated as such.
  `J(r1,r2) − J_r0` read with the three labels above. Variance components are descriptive.
* Partial stages follow the protocols (E1 §5, E2 §4). Negative or inconclusive results are retained and reported.

## 5. Reporting

* **E1 is due Friday 2026-12-04 10:00 Montevideo.** Whatever exists then is reported with its status.
* **e1a is reported as soon as it is scored.** If the paired reference scores are not available yet, the points come from the
  committed means: `xsev_result.json` PRIMARY_A means (recovered2, pruned2_A), `pruned2_B = mean(recovered2) − R_B` (exact,
  same 192 prompts), dense from `xsev_dense_192_control_result.json`. Intervals are labelled **pending**, no reading is given,
  and the scorer-validation status is shown (`rebuttal_verdict.py --interim-e1a` →
  `configs/research/rebuttal_7536_e1_interim.json`). The interim report never replaces the final result.
* Final results: `configs/research/rebuttal_7536_e1_result.json` and `_e2_result.json`. The file records the source of the r0
  reference scores (frozen Lightning or regenerated r0), the scorer validation, and the provenance of every score file.

## 6. Code at freeze

`scripts/research/rebuttal_verdict.py` (validation, interim, estimands), `rebuttal_score_job.py`,
`rebuttal_setup_metrics_env.sh`, `rebuttal_gen.py` (stages e1a, e1b, e0, e0d, e2r1, e2r2), `rebuttal_gpuq_submit.sh`,
`rebuttal_gpuq_order.py`, all committed with this file. Tests: `tests/research/test_rebuttal_{gen,verdict,score_job,gpuq_order}.py`.
