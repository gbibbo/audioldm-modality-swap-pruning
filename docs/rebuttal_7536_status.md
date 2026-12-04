# REBUTTAL-7536 status (living file; a new agent can take over from this file alone)

Updated: 2026-12-04 15:25Z (12:25 Montevideo). Montevideo = UTC−3. E1 is due Fri 2026-12-04 13:00Z (10:00 Montevideo).

## Read first

`docs/rebuttal_7536_handoff.md` (practical notes), `docs/rebuttal_7536_execution.md` §3 to §6, the analysis addendum, Amendment 1
and Amendment 2 (all frozen, never edited; sidecars verified 2026-12-03 19:52Z). Compute: gpuq-personal only (Kaggle T4, Colab
T4, their CPU lanes). **gpuq-eal authorised by Gabriel 2026-12-04 15:1xZ** (ledger DECISION-REBUTTAL-7536-EAL-GO; Kaggle lane only). Lightning and paid compute are excluded. The workstation orchestrates and runs the verdict maths.

## Done

* Takeover 19:51Z: tree clean at `b2bb4d4`, five checksum files verified, no clip and no score on the remote
  (`erclm:gpuq-test/audioldm-7536/` held only `inputs/`). No recovered frozen file on this computer.
* Kaggle quota 19:53Z: 18.60 h left of 30 h, reset 2026-12-05 00:00Z. The reading had not moved since 18:4xZ although another
  project's job is running on the lane, so that session may be charged when it ends (worst case about 6.6 h left).
* 19:57Z to 20:02Z: whole chain queued at `b2bb4d4` with `SMOKED_SHA=dfb4fe7` (generation path identical). See the ledger entry
  REBUTTAL-7536-TAKEOVER for the reason.

* 21:35Z: prep done. Audit pass (688/688, pruned sha256 `97dd37af…`, only the 2 known extra keys), `SCORER ENV OK`, 6 tests
  pass, 2 fail for files that are not rebuttal inputs (ledger). Quota 21:42Z: 18.39 h. Colab lane runs another project's
  `traktor-zve-5`, so our Colab CPU scoring waits behind it.

* **2026-12-04 15:10Z (ledger REBUTTAL-7536-NO-GPU): nothing generated, E1 deadline passed.** Colab T4 smoke FAILED
  (signal 9 while building the pipeline, before any gate; likely RAM): Colab does not generate, `e1a-colab-1` blocked.
  Kaggle smoke-3 has never got a GPU: attempt 1 queued at Kaggle for 13 h, attempt 2 (`gpuq-launcher` v157) QUEUED since
  12:19Z. Quota 18.19 h. Only Kaggle T4 can still qualify. Check: `kaggle kernels status gabrielbibb/gpuq-launcher`.

## Queue (order = priority; `→` = depends on)

| job | lane | depends on | state at 21:45Z |
|---|---|---|---|
| `aldm7536-prep-colab-1` | Colab CPU | | **done 21:35Z**: audit pass, scorer env OK |
| `aldm7536-smoke-3` | Kaggle T4 | prep-colab-1 | attempt 2, queued at Kaggle since 12-04 12:19Z |
| `aldm7536-smoke-colab-1` | Colab T4 | prep-colab-1 | **FAILED** (signal 9) → Colab line stopped |
| `aldm7536-e1a-1` | Kaggle T4 | smoke-3 | pending |
| `aldm7536-e1a-colab-1` | Colab T4 | smoke-colab-1 | blocked (left so) |
| `aldm7536-score-interim-e1a-colab-1` | Colab CPU | e1a-1 | pending |
| `aldm7536-e1b-1` | Kaggle T4 | e1a-1 | pending |
| `aldm7536-e0-1` | Kaggle T4 | e1b-1 | pending |
| `aldm7536-score-E1-colab-1` | Colab CPU | e0-1 | pending |
| `aldm7536-e2r1-1` | Kaggle T4 | e0-1 | pending |
| `aldm7536-score-E2-colab-1` | Colab CPU | e2r1-1 | pending |
| `aldm7536-e2r2-1` | Kaggle T4 | e2r1-1 | pending |
| `aldm7536-score-E2-colab-2` | Colab CPU | e2r2-1 | pending |
| `aldm7536-e0d-1` | Kaggle T4 | e2r2-1 | pending |
| `aldm7536-score-E1-colab-2` | Colab CPU | e0d-1 | pending |

`aldm7536-smoke-4` (lane insurance, queued 21:05Z) was cancelled unused at 21:42Z, because prep ended first.

A failed or cancelled job blocks every job that depends on it. Requeue the stage with the next number and requeue its
dependants. Never touch another project's job.

## gpuq-eal line (Kaggle `gbibboeal`, queued 15:2xZ at `ae05338`, generation path identical to `dfb4fe7`)

`aldm7536-smoke-eal-1` → `e1a-eal-1` → `e1b-eal-1` → `e0-eal-1` → `e2r1-eal-1` → `e2r2-eal-1` → `e0d-eal-1` (each depends on the
previous; all `--reverse`; queued with `QUEUE=gpuq-eal SMOKED_SHA=ae05338844d57865d46b2eef5b86caccb6ca1302`). Shards land on
`ealdrive:gpuq/audioldm-7536`; smoke result: `rclone cat ealdrive:gpuq/audioldm-7536/smoke/smoke_result_aldm7536-smoke-eal-1.json`.
After each EAL stage: `bash scripts/research/rebuttal_mirror_eal.sh` (copies complete shard pairs into the project remote), then
queue the scoring job on gpuq-personal **without** a dependency, e.g. `PLATFORM=colab bash scripts/research/rebuttal_gpuq_submit.sh
score-interim-e1a 2` (the score job refuses incomplete required cells). Cancel the matching personal scoring job that would
otherwise wait on the personal Kaggle chain only if it has not started. Status: `cd /c/VS/gpuq-eal && PYTHONPATH=. python -m gpuq status`.

EAL kernel status (shared read access since 15:47Z): `kaggle kernels status gbibboeal/gpuq-launcher`. At 15:47Z both
Kaggle kernels were QUEUED (no T4 from Kaggle).

## Background check

`bash scripts/research/rebuttal_gpuq_watch.sh 240 120` (read-only), started with `run_in_background`. It exits when one of our
jobs ends, when a recovered file appears, or after 120 min. Restart it after each wake-up until the last scoring job ends.

## At every wake-up

1. `cd /c/VS/gpuq-personal && PYTHONPATH=. PYTHONIOENCODING=utf-8 python -m gpuq status | grep -E "^ |aldm7536"`.
2. `kaggle quota`. If it cannot cover the rest, cancel from the end: e0d (and score-E1-colab-2) first, then e2r2 (and
   score-E2-colab-2).
3. Recovered files in `artifacts/icassp_gate0/_score_tmp/` or `artifacts/icassp_gate0/frozen_drop/`: verify
   (`xsev_sev2_groups_out.json` sha256 `6235857f87b5e9e2cb44cc3c7a3c42627ad234262eb631c2df20fdb737b8f7dc`), upload the clips as
   `audioldm-7536/frozen/<system>__<context>__r0.{tar,json}`, run Route 1 of the gate, and cancel e0 and e0d if they have not
   started (then requeue e2r1 and what follows, because they depend on e0).

## Next commands by event

* **prep done:** `python -m gpuq logs aldm7536-prep-colab-1 | grep -E "SCORER ENV|TEST (PASS|FAIL)"`;
  `rclone cat erclm:gpuq-test/audioldm-7536/audit/checkpoint_semantics.json` must give `p1_dp1` sha256 `97dd37af…`.
* **smoke done or failed:** `rclone cat erclm:gpuq-test/audioldm-7536/smoke/smoke_result_aldm7536-smoke-3.json`
  (Colab: `..._smoke-colab-1.json`). Report PASS or FAIL and `speed_sec_per_clip`. A failed smoke blocks that backend's chain:
  leave it blocked and report.
* **score-interim-e1a done:** `.venv/Scripts/python scripts/research/rebuttal_verdict.py --fetch-scores --validate-scorer`, then
  `--interim-e1a` (with `OPENBLAS_CORETYPE=Haswell PYTHONIOENCODING=utf-8`). Commit `configs/research/rebuttal_7536_e1_interim.json`.
* **score-E1 done:** `--fetch-scores --validate-scorer`, then `--verdict E1` (refused unless the gate is PASS).
* **score-E2 done:** the same, then `--verdict E2`.
* **End:** write `docs/rebuttal_7536_results.md` (one table per experiment: estimand, point, 95 % interval, n; gate status;
  source of the reference scores; skipped or pending items).

## Stop conditions (stop the affected line and report)

A smoke job fails; a loaded-weights hash mismatch or a tensor mismatch beyond the 2 known ones; the scorer gate returns FAIL
(generation continues, no verdict); a step would need a change to an estimand, a reading, a tolerance, the scorer environment,
the seeds or the sampler.
