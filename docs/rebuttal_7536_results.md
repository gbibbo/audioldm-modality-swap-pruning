# REBUTTAL-7536 — results (E1 and E2 complete)

Updated 2026-12-07 08:55Z (E1 full set with e1b; E2 three replicates). Protocols: `docs/rebuttal_7536_e1_raw_baseline.md`, `docs/rebuttal_7536_e2_seed_robustness.md`,
analysis addendum, Amendments 1–3 (all frozen, sidecars verified). Every number below is a supplementary rebuttal check; it
cannot change any frozen result.

## Provenance common to all results

* Generation: commit `41543a8` (Amendment 3; e1a) or `8ac8d67` (E2; generation path identical, `git diff 41543a8 8ac8d67` touches no generation file), Tesla T4, torch 1.13.1+cu117, DDIM 50, guidance 2.5, η 0, fp32, one sample,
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
| `aldm7536-score-E1-colab-5.a1` (Colab CPU; E1 e1a only, superseded) | PASS: max \|Δ\| 5.2e-7, 8.8e-7, 7.2e-7, 7.2e-7 (pruned2_A, recovered2 × 3.84, 10.24 s; n = 192 each) | not used (Amendment 3 §1.7) | **PASS** |
| `aldm7536-score-E1-direct-1.a1` (Colab CPU; E1 full set) | PASS: max \|Δ\| 5.0e-7, 6.3e-7, 6.7e-7, 7.2e-7 | not used | **PASS** |
| `aldm7536-score-E2-direct-1.a1` (Colab CPU; E2 (r0, r1), superseded) | PASS: max \|Δ\| 5.2e-7, 8.8e-7, 7.2e-7, 7.2e-7 | not used | **PASS** |
| `aldm7536-score-E2-direct-2.a1` (Colab CPU; E2 three replicates) | PASS: max \|Δ\| 5.0e-7, 6.3e-7, 6.7e-7, 7.2e-7 | not used | **PASS** |

Files: `configs/research/rebuttal_7536_scorer_validation__<host>.json`.

## E1 — released raw-weight 83 % pruned baseline (full set: e1a + e1b)

New cell: `pruned2_raw` (released `l1_audioldm-m-full_p1_dp1.ckpt`, raw weights, 688 tensors, hash-checked in memory before
and after every shard), 192 prompts × 2 durations, job `aldm7536-e1a-colab-3` (Colab Pro T4). Caption-less clips (traced):
3.84 s 18/192, 10.24 s 23/192.
Second new cell: `recovered2_raw` (released `l1_p1_dp1_finetuned_global_step_999999.ckpt`, raw weights, U-Net hash `ef354629…`
unchanged in every shard), at `41543a8`: 11 shards from `aldm7536-e1b-colab-2` (stopped when the Pi went down) and the 5
missing short shards from `aldm7536-e1b-direct-1` (Colab Pro T4 high-RAM, 2026-12-07). Caption-less clips (traced): 3.84 s
17/192, 10.24 s 22/192.

Scoring host for the full E1 set: `aldm7536-score-E1-direct-1.a1` (Colab CPU, frozen env). It scored all cells on one host,
with scorer gate PASS by route 1 (max |Δ| 5.0e-7, 6.3e-7, 6.7e-7, 7.2e-7). Result file
`configs/research/rebuttal_7536_e1_result.json`. The e1a-only result (host `aldm7536-score-E1-colab-5.a1`) is kept as
`rebuttal_7536_e1_result_e1a_only.json`. Every primary number below is the same on both hosts to the digits shown.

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
| J_raw2 (secondary) = R_raw2(10.24) − R_raw2(3.84), both released files raw | 0.1669 | [0.1399, 0.1937] | 192 | positive; secondary, does not replace J_rawP |
| R_raw2(3.84) = recovered2_raw − pruned2_raw | 0.0568 | [0.0392, 0.0747] | 192 | positive |
| R_raw2(10.24) | 0.2237 | [0.1960, 0.2509] | 192 | positive |
| O_R(3.84) = recovered2_raw − recovered2 | −0.0255 | [−0.0380, −0.0135] | 192 | negative (raw recovered weights score lower than EMA at 3.84 s) |
| O_R(10.24) | −0.0205 | [−0.0478, 0.0071] | 192 | unresolved |
| O_R duration difference | +0.0050 | [−0.0237, 0.0347] | 192 | unresolved |

Reference, recomputed on the same bootstrap: J_A (paper's EMA-reconstructed P) = 0.1594 [0.1302, 0.1867]; J against
pruned2_B = 0.1615 [0.1323, 0.1890].

E1 is complete.

## E2 — generation-seed robustness: three replicates (primary, E2 §3)

**New replicates.** r1 and r2 of `pruned2_A` (P) and `recovered2` (R), 192 prompts × 2 durations each.
* r1: `aldm7536-e2r1-direct-2`, 03:27–05:14Z.
* r2: `aldm7536-e2r2-direct-1`, 05:27–07:20Z.
* Both ran on Colab Pro, Tesla T4 high-RAM, at `8ac8d67`. They were driven from the workstation while the GPUQ dispatcher was offline. Each has 32/32 shards, and the U-Net hash is unchanged in every shard.
* r0 is the frozen submitted draw: the frozen Lightning per-prompt scores, sha256 as committed.

**Traced caption-less clips (p = 0.1 per clip):**

| | P 3.84 s | P 10.24 s | R 3.84 s | R 10.24 s | total |
|---|---|---|---|---|---|
| r1 | 19/192 | 18/192 | 20/192 | 24/192 | 81/768 |
| r2 | 17/192 | 18/192 | 20/192 | 11/192 | 66/768 |

**Scoring host** `aldm7536-score-E2-direct-2.a1` (Colab CPU, frozen scorer env). One host scored all 12 cells: 4 r1, 4 r2 and the 4 frozen r0.
* **Scorer gate on this host: PASS by route 1.** max |Δ| 5.0e-7, 6.3e-7, 6.7e-7, 7.2e-7 (n = 192 each).
* Validation file: `configs/research/rebuttal_7536_scorer_validation__aldm7536-score-E2-direct-2.a1.json`.
* Result file: `configs/research/rebuttal_7536_e2_result.json`.

| estimand | point | 95 % CI | n | reading (E2 §4) |
|---|---|---|---|---|
| J_r0 (submitted draw) | 0.1594 | [0.1313, 0.1875] | 192 | > 0 |
| J_r1 | 0.1726 | [0.1375, 0.2068] | 192 | > 0 |
| J_r2 | 0.1643 | [0.1312, 0.1956] | 192 | > 0 |
| **J̄ pooled (r0, r1, r2)** (primary) | **0.1654** | [0.1441, 0.1861] | 192 | lo95 > 0 and every J_r > 0: **robust to generation seed** |
| R̄(3.84) pooled | 0.0790 | [0.0637, 0.0951] | 192 | positive |
| R̄(10.24) pooled | 0.2445 | [0.2206, 0.2688] | 192 | positive |
| R_r(3.84), r = 0, 1, 2 | 0.0849, 0.0705, 0.0818 | [0.0662, 0.1042], [0.0494, 0.0918], [0.0610, 0.1036] | 192 | |
| R_r(10.24), r = 0, 1, 2 | 0.2443, 0.2430, 0.2461 | [0.2157, 0.2735], [0.2095, 0.2756], [0.2147, 0.2773] | 192 | |
| J over the new draws only (r1, r2) | 0.1684 | [0.1430, 0.1935] | 192 | |
| J(r1, r2) − J_r0 | +0.0090 | [−0.0245, 0.0422] | 192 | no difference detected. CI not inside ±0.025, so no equivalence claim |

**Variance components (descriptive).** Within-prompt seed SD / between-prompt SD of the 3-seed means, corrected for averaging:

| | 3.84 s | 10.24 s |
|---|---|---|
| P (`pruned2_A`) | 0.060 / 0.097 | 0.056 / 0.108 |
| R (`recovered2`) | 0.103 / 0.066 | 0.167 / 0.074 |

The within-prompt SD of the per-prompt J across seeds is 0.181. Every within-seed component includes the CLAP text dropout
(Amendment 3 §1.8).

**Bootstrap.** Namespace `REBUTTAL-7536|BOOTSTRAP|2026-12-03|E2`, B = 10 000, paired over prompts.

**Scorer reproducibility across hosts.** The r1 cells were scored on two hosts (`…-direct-1.a1` and `…-direct-2.a1`). J_r1 is the same to four decimals on both.

**Superseded.** The two-replicate (r0, r1) result was computed at 05:45Z, before r2 finished. It gave J̄ = 0.1660 [0.1424, 0.1895], also robust. It is kept in `configs/research/rebuttal_7536_e2_result_r0r1.json`, scorer host `aldm7536-score-E2-direct-1.a1` (gate PASS route 1). By E2 §4, the three-replicate analysis is the reported result.

## Skipped or pending

* `score-interim-e1a` not run (Amendment 3 §1.6). e0, e0d not run (frozen scores recovered).
* Partial e1a (≥ 96 prompts) path not needed: e1a complete.
