# REBUTTAL-7536 — results (living file until E2 is complete)

Updated 2026-12-06 23:30Z. Protocols: `docs/rebuttal_7536_e1_raw_baseline.md`, `docs/rebuttal_7536_e2_seed_robustness.md`,
analysis addendum, Amendments 1–3 (all frozen, sidecars verified). Every number below is a supplementary rebuttal check; it
cannot change any frozen result.

## Provenance common to all results

* Generation: commit `41543a8` (Amendment 3), Tesla T4, torch 1.13.1+cu117, DDIM 50, guidance 2.5, η 0, fp32, one sample,
  x_T shared with the frozen systems (common random numbers). Shard manifests on `erclm:gpuq-test/audioldm-7536/gen/`.
* **CLAP text dropout (disclosed, Amendment 3 §1.8):** the conditioner replaces the caption with the empty-text embedding with
  probability 0.1 per clip, independently; this holds for the frozen r0 clips (decisions unknown) and for the new clips
  (decisions recorded per clip).
* Scorer: fused CLAP `laion/clap-htsat-fused` rev `365dea6e`, frozen environment (torch 2.2.2+cpu, transformers 4.30.2,
  librosa 0.11.0, numpy 1.26.4), one seed-once 192-clip call per cell. Bootstrap over prompts, B = 10 000, namespace
  `REBUTTAL-7536|BOOTSTRAP|2026-12-03`, two-sided 95 % percentile intervals. SESOI 0.025.
* **Source of the reference scores:** the frozen Lightning per-prompt outputs (`xsev_sev2_groups_out.json` sha256 `6235857f…`,
  `xsev_dense192_groups_out.json`), recovered 2026-12-06, sha256 equal to the committed values. e0/e0d not run.

## Scorer gate (Addition A)

| host | route 1 (frozen clips vs frozen per-prompt scores, tol 1e-5) | route 2 | status |
|---|---|---|---|
| `aldm7536-score-E1-colab-5.a1` (Colab CPU) | PASS: max \|Δ\| 5.2e-7, 8.8e-7, 7.2e-7, 7.2e-7 (pruned2_A, recovered2 × 3.84, 10.24 s; n = 192 each) | not used (Amendment 3 §1.7) | **PASS** |

File: `configs/research/rebuttal_7536_scorer_validation__aldm7536-score-E1-colab-5.a1.json`.

## E1 — released raw-weight 83 % pruned baseline (from e1a; e1b pending)

New cell: `pruned2_raw` (released `l1_audioldm-m-full_p1_dp1.ckpt`, raw weights, 688 tensors, hash-checked in memory before
and after every shard), 192 prompts × 2 durations, job `aldm7536-e1a-colab-3` (Colab Pro T4). Caption-less clips (traced):
3.84 s 18/192, 10.24 s 23/192. Result file `configs/research/rebuttal_7536_e1_result.json`.

| estimand | point | 95 % CI | n | reading (E1 §5) |
|---|---|---|---|---|
| **J_rawP** (primary) = R_rawP(10.24) − R_rawP(3.84) | **0.1619** | [0.1332, 0.1890] | 192 | lo95 > 0: **the duration interaction holds against the released raw pruned baseline** |
| R_rawP(3.84) = recovered2 − pruned2_raw | 0.0823 | [0.0637, 0.1018] | 192 | positive |
| R_rawP(10.24) | 0.2442 | [0.2152, 0.2727] | 192 | positive |
| **ΔJ** = J_rawP − J_A | +0.0025 | [−0.0041, 0.0092] | 192 | no difference detected; whole CI within ±0.025 (SESOI), not an equivalence claim |
| O_P^A(3.84) = pruned2_raw − pruned2_A | +0.0026 | [−0.0024, 0.0076] | 192 | unresolved; within SESOI |
| O_P^A(10.24) | +0.0001 | [−0.0054, 0.0057] | 192 | unresolved; within SESOI |
| O_P^A duration difference | −0.0025 | [−0.0092, 0.0041] | 192 | unresolved; within SESOI |
| O_P^B(3.84) = pruned2_raw − pruned2_B (weight convention only) | +0.0037 | [−0.0018, 0.0096] | 192 | unresolved; within SESOI |
| O_P^B(10.24) | +0.0032 | [−0.0025, 0.0089] | 192 | unresolved; within SESOI |
| O_P^B duration difference | −0.0005 | [−0.0081, 0.0069] | 192 | unresolved; within SESOI |
| ρ(3.84), P = pruned2_raw | 0.434 | [0.350, 0.523] | 192 | descriptive (paper's P: 0.442 [0.358, 0.530]) |
| ρ(10.24), P = pruned2_raw | 0.817 | [0.721, 0.924] | 192 | descriptive (paper's P: 0.817 [0.721, 0.924]) |

Reference, recomputed on the same bootstrap: J_A (paper's EMA-reconstructed P) = 0.1594 [0.1302, 0.1867]; J against
pruned2_B = 0.1615 [0.1323, 0.1890].

Pending: e1b (`recovered2_raw`) → J_raw2 (secondary) and O_R; then the full E1 set on one scoring host.

## E2 — generation-seed robustness (pending)

e2r1 and e2r2 queued (Colab Pro, Kaggle personal, Kaggle EAL). Partial rule: if e2r2 does not finish, the (r0, r1) analysis is
reported (E2 §4).

## Skipped or pending

* `score-interim-e1a` not run (Amendment 3 §1.6). e0, e0d not run (frozen scores recovered).
* Partial e1a (≥ 96 prompts) path not needed: e1a complete.
