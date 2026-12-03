# REBUTTAL-7536 handoff (2026-12-03 19:48Z = 16:48 Montevideo). Only what the runbook (execution doc §6) does not say.

**Live jobs (gpuq-personal only; gpuq-eal stays out).** At 19:48Z:
- `aldm7536-prep-colab-1`: Colab CPU, running since 19:41Z.
- `aldm7536-smoke-3`: Kaggle T4, pending (depends on prep).
- `aldm7536-smoke-colab-1`: Colab T4, pending (depends on prep).

All three are pinned to `dfb4fe7`. Lanes: Kaggle runs another project's `almvad-ensayogpu-lora-1` (attempt 2, 572 min; it ends by
Kaggle's 12-h cap, ≈ 22:20Z); Colab has given no GPU since this morning. Our cancelled jobs, never started: `prep-1`/`smoke-1`
(`d4981c8`) and `prep-2`/`smoke-2` (`bc88316`). `gpuq status` can list a cancelled job as pending until the dispatcher
updates; the `cancel` flag in `queue.json` (branch `jobs`) is what counts.

**Next three steps** (Git Bash, from `C:\VS\audioldm`):
1. When a smoke job ends, read its result:
   `rclone cat erclm:gpuq-test/audioldm-7536/smoke/smoke_result_aldm7536-smoke-3.json` (or `..._smoke-colab-1.json`).
   PASS = every value of `pass` is true. The job exits 3 on a failed gate, so anything that depends on it becomes blocked.
   Report the qualified backends and `speed_sec_per_clip` (rule 6). A failed backend is not used; both failing → stop and report.
2. Before queueing, read `kaggle quota` (account `gabrielbibb`) and report it. At 18:4xZ: 18.60 h left, reset 2026-12-05 00:00Z.
3. Queue e1a on every qualified backend, then the interim scoring:
   `export SMOKED_SHA=dfb4fe7aad9be6c3481a5047f97abf1943809b0a`
   `bash scripts/research/rebuttal_gpuq_submit.sh e1a 1 aldm7536-smoke-3`
   `PLATFORM=colab bash scripts/research/rebuttal_gpuq_submit.sh e1a 1 aldm7536-smoke-colab-1`
   `PLATFORM=colab bash scripts/research/rebuttal_gpuq_submit.sh score-interim-e1a 1 aldm7536-e1a-1`
   Make the scoring job depend on one backend's e1a job: each backend's stage job ends only once every shard is complete.
   Colab CPU runs even while that lane has no GPU, so Colab scoring does not hold up the Kaggle lane.

**Not written elsewhere.**
- **Runbook §6 is outdated in two places.** Scoring stages are now `score-interim-e1a`, `score-E1`, `score-E2`, one host per
  verdict (Amendment 2). Without the frozen scores the fallback order is e0 → e2r1 → e2r2 → e0d (Amendment 1).
- **Background status check** (stopped at handoff so two agents never act at once). A bash loop, started with
  `run_in_background`, runs `PYTHONPATH=. python -m gpuq status` in `C:\VS\gpuq-personal` every 240 s. It prints status
  changes and exits on the first actionable event: a smoke job done/failed/blocked, or prep failed. That exit re-invokes the
  agent. It is read-only. Its script lived in the old session's scratchpad: recreate it.
- **Checks to do when prep finishes.** In `python -m gpuq logs aldm7536-prep-colab-1`, look for `SCORER ENV OK` or `SCORER ENV
  FAIL` (the frozen scorer env build) and the `TEST PASS`/`TEST FAIL` lines. `audioldm-7536/audit/checkpoint_semantics.json`
  must give `p1_dp1` sha256 `97dd37af…` (local stream hash).
- **Rare race between backends.** If two backends store the same shard at the same moment, the json and tar can mismatch.
  `shard_done` is then false, and scoring refuses the cell until any rerun of the stage regenerates that shard.
- **Running Python locally (Windows).** Use `.venv/Scripts/python` with `OPENBLAS_CORETYPE=Haswell PYTHONIOENCODING=utf-8`;
  otherwise the tests fail with UnicodeEncodeError. The submit script runs the reorder helper (`rebuttal_gpuq_order.py`) on its
  own; it prints the order before and after.
- **If Gabriel delivers the frozen files.** No uploader for the frozen clips exists yet. Upload them as
  `audioldm-7536/frozen/<system>__<context>__r0.{tar,json}` (json rows: `prompt_index`, `wav`, `wav_sha256`).
  `xsev_sev2_groups_out.json` goes in `artifacts/icassp_gate0/_score_tmp/` and must hash to `6235857f…`.
- **Deadline and housekeeping.** E1 is due Fri 2026-12-04 10:00 Montevideo (13:00Z); report e1a as soon as it is scored. The
  timestamp hook is inactive on Windows: Montevideo = UTC−3. Do not touch Lightning (its login was changed by an SDK probe).
  C: has 1.37 GB free: delete nothing.
