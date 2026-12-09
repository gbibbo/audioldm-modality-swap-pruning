# REBUTTAL-7536 status (living file; a new agent can take over from this file alone)

Updated: 2026-12-09 (Montevideo). **Closed: the author response was submitted by Gabriel on 2026-12-09.**

## 2026-12-09: response submitted, hand-over

* Response: submitted by Gabriel. The last text reviewed and approved is "Gabriel's scannable version 3" (399 words) in
  `docs/rebuttal_7536_draft.md`; the exact submitted text is held in the ICASSP system.
* Hand-over before the Windows working copy is deleted. Now versioned:
  * the paper's per-prompt scorer outputs: `configs/research/paper_score_outputs/` (42 files plus 9 frozen generation
    manifests, `SHA256SUMS`);
  * the 4 frozen r0 cell manifests and the raw log of every direct Colab attempt:
    `configs/research/rebuttal_7536_data/manifests_r0_frozen/` and `runs/`.
* Kept out of Git by rule:
  * WAVs: the paper clips are on the Lightning Studio and in `frozen_7536.tar` (sha256 `562a8e5a…`); the rebuttal clips
    are on `erclm:gpuq-test/audioldm-7536/gen/`;
  * checkpoints (`scripts/research/fetch_public_artifacts.sh`);
  * environments.
* Not done from this PC: stopping the Lightning Studio, because Lightning is unreachable here (CLI 410, SDK 403; see the
  memory note of 2026-12-03). Gabriel stops it from the web UI.

## Read first

`docs/rebuttal_7536_handoff.md` (practical notes), `docs/rebuttal_7536_execution.md` §3 to §6, the analysis addendum, Amendment 1
and Amendment 2 (all frozen, never edited; sidecars verified 2026-12-03 19:52Z). Compute: gpuq-personal only (Kaggle T4, Colab
T4, their CPU lanes). **gpuq-eal authorised by Gabriel 2026-12-04 15:1xZ** (ledger DECISION-REBUTTAL-7536-EAL-GO; Kaggle lane only). **Colab Pro (paid) authorised by Gabriel 2026-12-04 18:0xZ** (ledger DECISION-REBUTTAL-7536-COLAB-PRO; account of the gpuq-personal Colab lane, 100 units). Lightning is excluded. The workstation orchestrates and runs the verdict maths.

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

* **2026-12-04 19:10Z: STOP, Colab Pro smoke FAILED** (ledger REBUTTAL-7536-SMOKE-COLAB2-FAIL): 14/16 reference clips within
  1 LSB, 2/16 (`recovered2`/`ac_native` prompts 56, 64) completely different; dummy-WAV check failed; generation is not
  repeatable run to run in that session. Colab line blocked, waiting for Gabriel. Speed 6.2 s/clip (3.84 s), 9.0 s/clip (10.24 s).

* **2026-12-04 21:40Z and 23:30Z: two diagnostic probes** (ledger REBUTTAL-7536-DETERMINISM-PROBE and its follow-up).
  The smoke's discrete divergences come from the **CLAP conditioner's own 10 % text dropout**, which is still active at
  generation: `unconditional_prob` = 0.1, not reached by `unconditional_prob_cfg=0.0`. With it off (`cond0`), all 16 clips
  repeat within 1 LSB and 15/16 match the references. The reference for `recovered2`/`ac_native`/p56 is, by inference, a
  caption-less clip, confirmed directly by `aldm7536-probe-drop-colab-1` (done 23:42Z): with the caption always dropped, p56 is
  within 1 LSB and the other 15 are not. All 16 references reproduce within 1 LSB on Colab Pro once the dropout decision matches.
* **2026-12-05 01:02Z: Kaggle smoke-3 FAILED** (ledger REBUTTAL-7536-SMOKE-3-FAIL), with the same dropout mechanism:
  `recovered2`/`ac_short`/p64 dropped (12 082 LSB = the drop1 value) and p56 not dropped. Kaggle T4 = Colab Pro T4 wherever the
  decision matches. Personal Kaggle chain blocked, left as is. Kaggle T4s start again (quota reset, 29.76 h).
* **2026-12-05 03:29Z: EAL smoke FAILED** (ledger REBUTTAL-7536-SMOKE-EAL-FAIL), with the same mechanism: p52 and p64 of
  `pruned2_A`/`ac_native` dropped (exact drop1 values), p56 not dropped. EAL chain blocked, left as is. **No line of ours is
  queued or runnable now**: every chain waits on Gabriel's decision.
* **Waiting for Gabriel:** generate with the dropout as is or off, and the smoke reading that goes with that choice. Either
  way it is an amendment, which only Gabriel writes. Until then, no generation is queued on Colab. The Kaggle and EAL smokes
  stay queued as they are (path as is; a pass is about 2 % likely).

## 2026-12-07 03:20Z: Pi offline, Colab Pro driven directly from the workstation (ledger REBUTTAL-7536 Colab Pro driven directly)

The gpuq-personal dispatcher (Pi) is down and cannot be restored today; Kaggle has no T4. The Colab CLI 0.7.4 (gpuq's pin) runs in
WSL on the workstation, signed in to the gpuq-personal Colab Pro account by Gabriel (remote copy-paste flow, 2026-12-07 03:19Z).
`scripts/ops/rebuttal_colab_direct.py` runs one attempt like the dispatcher's Colab lane (gpuq `vm_core` at `d9eb474`, T4 high-RAM,
same remote, same job ref `8ac8d67`, setup and cmd; `REBUTTAL_BACKEND=gpuq-personal/colab-direct`). Logs:
`artifacts/rebuttal_7536/direct/<job>/attempt-NN.log` (+ `.result.json`). Launch from Git Bash:
`wsl.exe -d Ubuntu -- bash -lc 'cd /mnt/c/VS/audioldm && RCLONE_CONF_PATH=<rclone.conf> PYTHONPATH=/mnt/c/VS/gpuq-personal python3 -u scripts/ops/rebuttal_colab_direct.py --session <s> --job-id <id> --ref <sha> --gpu T4 --high-mem --setup "..." --cmd "..."'`.
* Running: `aldm7536-e2r1-direct-1` (session e2r1rev, `--reverse`) and `aldm7536-e2r1-direct-2` (session e2r1fwd, forward).
* Next: `aldm7536-score-E2-direct-1` (CPU, `rebuttal_setup_metrics_env.sh`, `rebuttal_score_job.py --set E2`) → verdict E2 (r0, r1);
  then e2r2 on two sessions + re-score on a new host; e1b's 5 short shards if a session is free.
* Colab balance 83.61 units at 03:19Z.
* 05:50Z: e2r1 done (32/32); score-E2 done on `aldm7536-score-E2-direct-1.a1`, gate PASS route 1; **E2 (r0, r1) result in** (robust,
  J̄ 0.166 [0.142, 0.190]). e2r2 running on `e2r2-direct-1` (forward, machine since ~05:27Z); `e2r2-direct-2` (reverse) retrying.
  When e2r2 is 32/32: score on a NEW host (`--set E2`, job `aldm7536-score-E2-direct-2`), then `--verdict E2 --host <that host>`
  (3 replicates, replaces the 2-replicate result).
* 07:55Z: e2r2 done (32/32); score-E2 #2 on `aldm7536-score-E2-direct-2.a1`, gate PASS route 1; **E2 three-replicate result
  in** (robust, J̄ 0.165 [0.144, 0.186]). E2 is complete. Optional left: e1b (5 short shards of `recovered2_raw`) → full score-E1
  on a new host → J_raw2 (secondary). Rebuttal: reviewer-by-reviewer part waits for the reviews and the length limit.
* 08:55Z: e1b done (16/16) and full score-E1 on `aldm7536-score-E1-direct-1.a1`, gate PASS route 1. **All E1 and E2 runs are
  complete; no job is running and no Colab session is open** (balance 74.83). Left: the reviewer-by-reviewer rebuttal (needs the
  reviews and the length limit) and Gabriel's wording of the dropout disclosure.
* 13:35Z: everything is recorded in the repository: raw data in `configs/research/rebuttal_7536_data/` (scores of every host,
  per-clip manifests, frozen reference scores), README.md updated (Rebuttal checks section), offline verdict reproduction byte
  for byte. Response texts v2, v3 and v4 (with titles) in `docs/rebuttal_7536_draft.md`. Left for Gabriel: choose the version and
  send it, the dropout wording, Arshdeep's two factual checks, whether new results are admitted.
* 17:2xZ: Arshdeep asked for scientific interest, contributions and ICASSP fit. v5 (v3 + those three paragraphs) was built on a
  misreading: his "Version 3" is v4 here (Gabriel's email renumbered v2/v3/v4 as 1/2/3). **v6** = v4 + the three paragraphs,
  397/400 words (17:3xZ), in `docs/rebuttal_7536_draft.md`; v5 kept as an alternative.
* 2026-12-08 16:4xZ: **final response text** = Gabriel's own version (397/400, all claims verified), stored as "FINAL response
  text" in the draft. Left: check the authenticated form's conditions, then submit.

## 2026-12-06 20:4xZ: running under Amendment 3 (frozen, sidecar `e40ac50e…`)

Frozen r0 + dense scores and the 768 frozen r0 clips recovered from Lightning (ledger REBUTTAL-7536-FROZEN-RECOVERED); e0 and
e0d are not run. All chains queued at `41543a8` (`SMOKED_SHA` = same):
* Colab Pro (high-RAM, reverse): `e1a-colab-3` → `score-E1-colab-5` (CPU, the first scorer-gate test) ; `e1a-colab-3` →
  `e1b-colab-2` → `e2r1-colab-2` → `e2r2-colab-2`.
* Kaggle personal (forward): `e1a-2` → `e1b-2` → `e2r1-2` → `e2r2-2`.
* Kaggle EAL (reverse; mirror with `rebuttal_mirror_eal.sh`): `e1a-eal-2` → `e1b-eal-2` → `e2r1-eal-2` → `e2r2-eal-2`.
* Still to queue: `score-E1` after e1b (full E1 set) and `score-E2` after e2r2 (or after e2r1 if e2r2 cannot finish).
  Each e1a job starts with the dummy-WAV check (`diag/<job>/dummy_check.json`). Shard rows carry `clap_text_dropped`.
* Verdicts: `.venv/Scripts/python scripts/research/rebuttal_verdict.py --fetch-scores --validate-scorer`, then `--verdict E1`
  / `--verdict E2` (OPENBLAS_CORETYPE=Haswell PYTHONIOENCODING=utf-8). Old chains (`*-colab-1/2`, `*-1`, `*-eal-1`) stay
  blocked and unused.

## Queue before 2026-12-06 (historical). Main line was: Colab Pro high-RAM T4

Colab line (gpuq-personal, queued 18:0xZ at `54b0521`, `SMOKED_SHA` = that commit, `HIGH_MEM=1`, generation path identical to
`dfb4fe7`): `smoke-colab-2` → `e1a-colab-2` → `score-interim-e1a-colab-2` (CPU) ; `e1a-colab-2` → `e1b-colab-1` → `e0-colab-1`
→ `score-E1-colab-3` (CPU) ; `e0-colab-1` → `e2r1-colab-1` → `score-E2-colab-3` ; `e2r1-colab-1` → `e2r2-colab-1` →
`score-E2-colab-4` ; `e2r2-colab-1` → `e0d-colab-1` → `score-E1-colab-4` (full E1 with dense). All job ids prefixed `aldm7536-`.

Kaggle lines (kept as extra capacity; both kernels QUEUED at Kaggle since 12-02 for every T4 job): personal `smoke-3` →
`e1a-1` → `e1b-1` → `e0-1` → `e2r1-1` → `e2r2-1` → `e0d-1`; EAL `smoke-eal-1` → `e1a-eal-1` → … → `e0d-eal-1` (forward /
reverse shard walks; a stage done by any backend is skipped by the others; EAL shards need `rebuttal_mirror_eal.sh`).

Stopped or cancelled: `smoke-colab-1` FAILED (signal 9, 12.7 GB VM) so `e1a-colab-1` is blocked; the five scoring jobs bound to
the Kaggle chain (`score-*-colab-1/-2`) were cancelled before starting; `smoke-4` cancelled unused.

Colab Pro balance: `ssh asr-rp5 'docker exec gpuq colab usage'`. gpuq-personal must be at `d9eb474` or later for `--high-mem`
(`gpuq status` first line shows the dispatcher sha).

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
