# REBUTTAL-7536 handoff (2026-12-03 19:48Z = 16:48 Montevideo). Only what the runbook (execution doc §6) does not say.

**Live jobs (gpuq-personal only; gpuq-eal stays out), all pinned to `dfb4fe7`, at 19:48Z:** `aldm7536-prep-colab-1` (Colab CPU,
running since 19:41Z); `aldm7536-smoke-3` (Kaggle T4, pending, depends on prep); `aldm7536-smoke-colab-1` (Colab T4, pending,
depends on prep). Kaggle runs another project's `almvad-ensayogpu-lora-1` (attempt 2, 572 min, ends by Kaggle's 12-h cap,
≈ 22:20Z). Colab has given no GPU since this morning. Our cancelled jobs, never started: `prep-1`/`smoke-1` (`d4981c8`),
`prep-2`/`smoke-2` (`bc88316`). `gpuq status` may list a cancelled job as pending until the dispatcher updates; the `cancel`
flag in `queue.json` (branch `jobs`) is what counts.

**Next three steps** (Git Bash, from `C:\VS\audioldm`):
1. When a smoke job ends: `rclone cat erclm:gpuq-test/audioldm-7536/smoke/smoke_result_aldm7536-smoke-3.json` (or
   `..._smoke-colab-1.json`). PASS = every value of `pass` is true; a failed gate exits 3, so dependants become blocked.
   Report qualified backends + `speed_sec_per_clip` (rule 6). A failed backend is unused; both fail → stop and report.
2. Before queueing: `kaggle quota` (account `gabrielbibb`), and report it. At 18:4xZ: 18.60 h left, reset 2026-12-05 00:00Z.
3. Queue e1a on each qualified backend, then the interim scoring:
   `export SMOKED_SHA=dfb4fe7aad9be6c3481a5047f97abf1943809b0a`
   `bash scripts/research/rebuttal_gpuq_submit.sh e1a 1 aldm7536-smoke-3`
   `PLATFORM=colab bash scripts/research/rebuttal_gpuq_submit.sh e1a 1 aldm7536-smoke-colab-1`
   `PLATFORM=colab bash scripts/research/rebuttal_gpuq_submit.sh score-interim-e1a 1 aldm7536-e1a-1`
   Depend on one backend's e1a job: each backend's stage job ends only when every shard is complete. Colab CPU runs even
   while the lane has no GPU, so Colab scoring does not hold up the Kaggle lane.

**Not written elsewhere.**
- Runbook §6 is outdated: scoring stages are now `score-interim-e1a`, `score-E1`, `score-E2` (one host per verdict,
  Amendment 2); the fallback order is e0 → e2r1 → e2r2 → e0d (Amendment 1).
- Background status check (stopped at handoff so two agents never act at once): a read-only bash loop, started with
  `run_in_background`, runs `PYTHONPATH=. python -m gpuq status` in `C:\VS\gpuq-personal` every 240 s and prints changes. It
  exits on the first smoke done/failed/blocked or a failed prep, which re-invokes the agent. Its script was in the old
  session's scratchpad: recreate it.
- When prep ends: `python -m gpuq logs aldm7536-prep-colab-1` should show `SCORER ENV OK` (or `FAIL`) and the `TEST PASS`/`FAIL`
  lines. `audioldm-7536/audit/checkpoint_semantics.json` must give `p1_dp1` sha256 `97dd37af…` (local stream hash).
- Rare race: two backends storing one shard at the same moment can mismatch json and tar. `shard_done` is then false, and
  scoring refuses the cell until a rerun of the stage regenerates it.
- Local Python (Windows): `.venv/Scripts/python` with `OPENBLAS_CORETYPE=Haswell PYTHONIOENCODING=utf-8`, or tests hit a
  UnicodeEncodeError. The submit script runs the reorder helper itself and prints the order before and after.
- Frozen files from Gabriel: no uploader exists yet. Clips go to `audioldm-7536/frozen/<system>__<context>__r0.{tar,json}`
  (rows: `prompt_index`, `wav`, `wav_sha256`); `xsev_sev2_groups_out.json` goes in `artifacts/icassp_gate0/_score_tmp/`
  (sha256 `6235857f…`).
- E1 due Fri 2026-12-04 10:00 Montevideo (13:00Z); report e1a as soon as it is scored. The timestamp hook is inactive on Windows
  (Montevideo = UTC−3). Do not touch Lightning (an SDK probe changed its login). C: has 1.37 GB free: delete nothing.
