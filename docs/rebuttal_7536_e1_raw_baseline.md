# REBUTTAL-7536-E1 — frozen protocol: the released raw-weight 83 % pruned baseline

**Status: FROZEN BEFORE ANY OUTPUT (2026-12-03).** Nothing below may be edited after the first E1 WAV exists. The sha256
sidecar `docs/rebuttal_7536_e1_raw_baseline.md.sha256` is committed with this file, before any E1 job is queued.
Supplementary sensitivity check for the ICASSP 2027 rebuttal of paper #7536. It cannot change any frozen result.

## 0. Question and what was checked first

A reviewer asked whether the EMA-reconstructed pruned baseline `P` (`pruned2_A`) adequately represents the originally
released raw pruned checkpoint. The submitted manuscript (Sec. 2) compares models "in their evaluation convention, with an
EMA-derived baseline distinct from the original training run's raw-weight initialization".

Audit before generation (2026-12-03, no generation):

* **No raw 83 % pruned clip exists.** Every severity-2 `P` clip in the record is `pruneA(dense_ema)` or `pruneB(dense_ema)`
  (`reversal_xsev_gen.build_backbone`; ledger RECOVERY-CROSS-SEVERITY-REP-1-*, DRAFT5-OPSWEEP-1, REVIEWER2-FOLLOWUP*). The only
  raw-weight baselines ever generated are `dense_raw` (REVIEW3-DENSERAW) and this project's own 20 000-step fine-tunes.
* **The released pruned file has no usable EMA.** `l1_audioldm-m-full_p1_dp1.ckpt` (Zenodo 21977996, md5 `2427ffb5…`): 690 raw
  U-Net tensors (71 077 256 values); its `model_ema.*` shadow is the *dense* EMA for 428 of 690 tensors (e.g.
  `input_blocks.7.0.in_layers.2.weight` raw (192,384,3,3), EMA (576,384,3,3)); `model_ema.num_updates` 589 993. Only the raw
  weights of this file can be evaluated, which is why the paper reconstructs `P` from the dense EMA.
* **Two orphan tensors.** The raw state holds `input_blocks.10.0.skip_connection.{weight,bias}` at dense shape (960,576,1,1).
  In `(1,2,1,1)` that block maps 192→192, so its skip connection is the identity: the architecture has no slot for them and
  the released model's forward pass cannot use them. The loader drops exactly these two keys and loads the other 688 with
  `strict=True`; any other mismatch aborts.
* **The released recovered file has a complete EMA.** `l1_p1_dp1_finetuned_global_step_999999.ckpt` (md5 `5d7da150…`): 688 raw
  tensors (70 523 336 values), 688/688 EMA shadows of matching shape, `global_step` 1 000 000.
* **Known identity (ledger XSEV-PRUNE-OPERATOR):** B′ applied to the dense **raw** weights reproduces the released raw pruned
  U-Net 688/688 bit-exactly. Hence `pruned2_raw` = B′(dense raw) and `pruned2_B` = B′(dense EMA): they differ only in the
  weight convention. `pruned2_A` differs from `pruned2_B` in three decoder-seam tensors. The CPU prep job re-derives the
  688/688 identity and the EMA counts from the downloaded files (`rebuttal_fetch_inputs.py --audit`) before any generation.
* **No silent EMA scope.** `G0.generate` calls `sample_log` (DDIM) directly; `ema_scope` is never entered and `use_ema=False`.
  The adapter also hashes the in-memory U-Net state before the first and after the last clip of every shard and, for the two
  raw systems, checks that hash against the checkpoint's own raw tensors (minus the two orphans). A mismatch aborts the job.

## 1. Systems and design

| system | weights | status |
|---|---|---|
| `pruned2_raw` | released `l1_audioldm-m-full_p1_dp1.ckpt`, raw, 688 tensors | **new, priority 1 (stage e1a, 384 clips)** |
| `recovered2_raw` | released recovered, raw trajectory weights, no EMA | **new, priority 2 (stage e1b, 384 clips)** |
| `recovered2` | released recovered, its own EMA | frozen r0 (reference) |
| `pruned2_A` / `pruned2_B` | A′ / B′ selection on the dense EMA | frozen r0 (reference) |
| `dense` | dense EMA | frozen r0 (reference, gap ratios) |

Same 192 AudioCaps prompts (`configs/research/xsev_audiocaps_manifest.json`, manifest sha256 `4da90661…`), `ac_short` 3.84 s
(latent 96) and `ac_native` 10.24 s (latent 256), replicate 0, frozen `GEN_SALT`, x_T = f(ytid, 0) identical to every frozen
system of the same prompt and duration (common random numbers). DDIM 50, guidance 2.5, η 0, fp32, one sample. Tesla T4,
torch 1.13.1+cu117 from the frozen `poetry.lock`. Maximum 768 new clips; e1a runs to completion before e1b starts.

## 2. Gates before E1 generation (smoke job, no CLAP, no result)

1. **Compatibility:** regenerated frozen r0 clips (`pruned2_A`, `recovered2`, both durations, 4 prompts = 16 clips) vs the
   lossless gh-pages copies of the frozen WAVs. PASS = every clip within 1 int16 LSB (the device rule every previous job met).
   Bit-identity is reported, not required.
2. **Dummy-WAV independence:** the loader WAV `generate()` reads is not part of the condition (text-only CLAP conditioning);
   the same clip generated with two different dummies must be byte-identical.
3. **Idempotency:** a smoke shard run twice through the storage path is generated once.
4. Measured seconds/clip and peak VRAM → `docs/compute_budget.md` before E1 is launched.
A failed gate stops E1. Nothing is tuned to pass a gate.

## 3. Scorer and bootstrap

Fused CLAP `laion/clap-htsat-fused` rev `365dea6e`, transformers 4.30.2, one seed-once 192-clip call per cell in prompt_index
order (`r2_verdict.score_groups`), on CPU. Percentile bootstrap over prompts, B = 10 000, seed namespace
`REBUTTAL-7536|BOOTSTRAP|2026-12-03`, two-sided 95 %. SESOI 0.025 (project-wide). Script `scripts/research/rebuttal_verdict.py`
→ `configs/research/rebuttal_7536_e1_result.json`. Per-prompt scores of the frozen reference systems come from the frozen
Lightning scorer outputs; if those are unrecoverable, from stage e0 (regenerated r0, scored with the same convention) — the
source is recorded in the result and the frozen published numbers are never replaced.

## 4. Estimands (paired per prompt, d ∈ {3.84, 10.24})

* `R_rawP(d) = CLAP(recovered2) − CLAP(pruned2_raw)`, `J_rawP = R_rawP(10.24) − R_rawP(3.84)` — **primary**: the released EMA
  recovered model against the released raw pruned weights.
* `R_raw2(d) = CLAP(recovered2_raw) − CLAP(pruned2_raw)`, `J_raw2` — both released files in their raw convention.
* Offsets: `O_P^A(d) = pruned2_raw − pruned2_A` (convention + seam), `O_P^B(d) = pruned2_raw − pruned2_B` (weight convention
  only), `O_R(d) = recovered2_raw − recovered2`, each with its duration difference `O(10.24) − O(3.84)`.
* `ΔJ = J_rawP − J_A` (per prompt; = −[O_P^A(10.24) − O_P^A(3.84)]) — the change of the paper's J when the original raw
  baseline replaces the EMA reconstruction.
* Absolute CLAP levels of every system; dense-gap recovery ratios `ρ(d) = (recovered − P)/(dense − P)` for P ∈ {pruned2_A,
  pruned2_raw}, ratio of means with bootstrap CI.

## 5. Pre-specified readings

* `lo95(J_rawP) > 0` → the duration interaction holds against the released raw pruned baseline. Otherwise it is reported as
  **not confirmed** against that baseline, with its CI, and the manuscript text changes accordingly.
* `ΔJ`: CI excludes 0 → the baseline convention shifts J by the stated amount (sign reported). CI includes 0 → "no
  difference detected"; this is **not** evidence of equivalence. Only if the whole 95 % CI lies inside ±0.025 is it described as
  "within the project's SESOI", still without an equivalence claim.
* Offsets are reported with the same three labels (negative / positive / unresolved); `O_P^B` is read as the raw-vs-EMA effect
  of the pruned weights, `O_P^A − O_P^B` as the seam part.
* `J_raw2` is secondary: it answers "both released files, raw" and does not replace `J_rawP`.
* If e1a completes and e1b does not, E1 is reported from e1a alone (`J_rawP`, offsets of P). A partial e1a is reported on the
  prompts generated only if ≥ 96 prompts exist at both durations, flagged as partial. No rescue run without a new GO.
* Training-run reproducibility is not addressed by E1.

## 6. Budget and order

Execution on GPUQ (Kaggle T4, free weekly quota; no paid compute). Lightning planning reference ≈ 2.5 T4-h for 768 clips;
the measured smoke rate replaces it before launch. Order: prep (CPU) → smoke (T4) → [Gabriel GO] → e1a → e1b → CPU collection,
scoring, verdict → ledger REBUTTAL-7536-E1-RESULT.
