# REBUTTAL-7536 — Amendment 3: CLAP text dropout, backend qualification, recovered frozen r0 (Gabriel, 2026-12-06)

**Status: FROZEN BEFORE ANY E1 OR E2 CLIP OR SCORE (2026-12-06 ≈ 20:3xZ).** Approved by Gabriel ("lanza inmediatamente los
jobs", after an independent audit whose fixes are included: ledger REBUTTAL-7536-AMENDMENT-3-AUDIT). Sidecar
`docs/rebuttal_7536_amendment_3.md.sha256`, committed before any E1/E2 job is queued. It amends the E1 and E2 protocols,
the analysis addendum, Amendment 1 and Amendment 2, all unchanged. Estimands, readings, SESOI, scorer, bootstrap, seeds,
sampler and tolerances are unchanged except where stated below.

## 0. Findings (ledger REBUTTAL-7536-DETERMINISM-PROBE and its follow-ups; SMOKE-COLAB2-FAIL, SMOKE-3-FAIL, SMOKE-EAL-FAIL)

* The CLAP conditioner keeps its own text dropout at generation: `CLAPAudioEmbeddingClassifierFreev2.unconditional_prob` = 0.1
  (upstream default, not overridden by the frozen config). `gate0_generator.generate` passes `unconditional_prob_cfg=0.0` to
  `get_input`, which does not reach it. Each clip has one decision, `torch.rand(1) < 0.1` on the global CPU RNG; when it is
  True the caption embedding is replaced by the empty-text token. The frozen r0 clips were made this way, so about 1 in 10 of
  them was generated without its caption; which ones depended on the RNG history of the original process.
* Of the 16 smoke reference clips, 15 are captioned and 1 (`recovered2`/`ac_native`/p56) is caption-less (direct test:
  probe-drop). On Colab Pro high-RAM T4, Kaggle T4 (personal) and Kaggle T4 (EAL), every reference clip is reproduced within 1
  LSB whenever the clip's dropout decision equals the reference's; every divergence seen equals the caption-less (or captioned)
  alternative exactly. Run-to-run jitter apart from the dropout is at most 1 LSB; byte identity is never attained.
* The frozen per-prompt scorer outputs and the 768 frozen r0 clips were recovered from the Lightning Studio by Gabriel on
  2026-12-06 (ledger REBUTTAL-7536-FROZEN-RECOVERED): `xsev_sev2_groups_out.json` sha256 `6235857f…` and
  `xsev_dense192_groups_out.json` match the committed hashes; all 768 WAVs match their generation-manifest sha256.

## 1. Changes (Gabriel's decisions of 2026-12-06)

1. **Generation path unchanged (option A).** The CLAP text dropout stays as in the frozen r0 and the published numbers, so new
   clips follow the same procedure as the clips they are paired with. The only code change records each clip's decision in its
   shard row (`clap_text_dropped`, `clap_text_dropout_p`, `clap_text_dropout_calls`) through a pass-through wrapper (the same
   `torch.rand` draw; the audio is unchanged).
2. **Smoke gate 1 (compatibility), reading amended.** A backend is qualified when every reference clip is within 1 LSB of its
   frozen reference whenever its dropout decision equals the reference's, and every other clip sits at the alternative
   (captioned or caption-less) waveform's exact distance from the reference (max |diff| and number of differing samples).
   Qualified on the evidence already recorded, without a new smoke: Colab Pro high-RAM T4 (probe-cond + probe-drop, decisions
   traced: 16/16), Kaggle T4 personal (`smoke-3`: 14/16 within 1 LSB; `recovered2`/`ac_short`/p64 at 12 082 LSB over 57 979
   samples, the traced caption-less distance; p56 at 41 512 LSB over 160 465 samples, the traced captioned distance), Kaggle T4
   EAL (`smoke-eal-1`: 13/16 within 1 LSB; `pruned2_A`/`ac_native`/p52 and p64 at 40 539 and 23 815 LSB, their traced
   caption-less distances; p56 at 41 512). On the Kaggle backends the decision was not traced; the match is inferred from
   these exact distances.
3. **Smoke gate 2 (dummy-WAV independence), amended.** Byte identity is not attainable on these backends. The check runs at the
   start of each backend's stage e1a job (`scripts/research/rebuttal_dummy_check.py`): one clip, two loader dummies, the text
   dropout off for these two clips only; PASS iff max |diff| ≤ 1 LSB. A FAIL ends that job and blocks the backend's chain.
4. **Smoke gate 3 (idempotency)** passed in all three smokes; unchanged.
5. **Generation commit.** The qualifying generation path is that of this amendment's commit; it differs from the smoked commits
   (`dfb4fe7`, `ae05338`, `54b0521`) only by item 1's recording and the dummy check. `SMOKED_SHA` is set to this commit.
6. **Frozen r0 and dense: recovered, so e0 and e0d are not run** (Amendment 1's fallback is not triggered). The r0 per-prompt
   scores of `pruned2_A`, `pruned2_B`, `recovered2` and `dense` come from the recovered Lightning outputs (`frozen_ok`,
   committed sha256), as the protocols intended; a backup copy is kept on the GPUQ remote (`audioldm-7536/frozen/_score_tmp/`).
   Stage order: e1a → e1b → e2r1 → e2r2.
   **Scoring order:** `score-interim-e1a` is not run (its set has no `frozen__*` cell, so it cannot test the scorer gate).
   `score-E1` runs as soon as e1a is complete (E1 may be reported from e1a alone, E1 §5), so the scorer gate is learned early,
   and again after e1b on a new host for the full E1 set; `score-E2` runs after e2r2 (or after e2r1 if e2r2 cannot finish).
   **E2 partial result:** if e2r2 does not finish, `--verdict E2` reports the pre-registered (r0, r1) analysis (E2 §4); the
   verdict code takes the replicates that are fully scored on the host (2 or 3).
7. **Scorer gate: route 1.** The recovered r0 clips are stored as `audioldm-7536/frozen/<system>__<context>__r0.{tar,json}` and
   scored on each verdict host as `frozen__*` cells; route 1 (per prompt, max |diff| ≤ 1e-5, both durations) decides. Route 2
   (regenerated r0 group means within 1e-4) is not attainable when r0 would be regenerated with a fresh dropout draw; it is not
   used. If route 1 FAILs, no verdict is issued (unchanged rule).
8. **Reporting.** Every E1/E2 result states that both the frozen r0 and the new clips include the 10 % CLAP text dropout, and
   reports the traced number of caption-less clips per new cell (frozen r0 decisions are unknown). No reading depends on these
   counts. **What a replicate is:** in E2 a new replicate differs from r0 in x_T **and** in the conditioner's own dropout draw
   (independent, 10 % per clip); E2 §0–1's "only x_T changes" is read accordingly, and the seed variance components and
   `J(r1,r2) − J_r0` include the dropout's variance. Likewise E1's offsets pair fresh dropout draws with the unknown frozen
   ones. The dropout is disclosed in the results file and must be disclosed in the rebuttal; its wording there is Gabriel's
   decision.

## 2. Unchanged

Estimands and readings (E1 §4–5, E2 §3–4), SESOI 0.025, scorer and environment, bootstrap (B = 10 000, namespace
`REBUTTAL-7536|BOOTSTRAP|2026-12-03`), seeds and x_T derivation, DDIM 50 / guidance 2.5 / η 0 / fp32 / T4 / torch
1.13.1+cu117, one scoring host per verdict that passes the scorer gate (Amendment 2 rule 4), the partial-result rules (E1 from
e1a alone; E2 from r0 + r1 if e2r2 does not finish), and the stop conditions.
