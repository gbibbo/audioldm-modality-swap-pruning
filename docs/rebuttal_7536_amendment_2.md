# REBUTTAL-7536 — Amendment 2: compute backends (Gabriel, 2026-12-03)

**Status: FROZEN BEFORE ANY E1 OR E2 SCORE (2026-12-03 ≈ 19:4xZ; `audioldm-7536/scores/` on the GPUQ remote was empty, and no
E1/E2 clip existed).** Sidecar `docs/rebuttal_7536_amendment_2.md.sha256`. This amends the analysis addendum (`386c7942…`) and
Amendment 1 (`8b834f57…`), both unchanged. Estimands, readings, scorer, validation gate and run order are unchanged.

## Change (Gabriel)

"The compute available for this work is the local computer, gpuq-personal and gpuq-eal. I authorise all three. This replaces 'no
EAL queue' and 'do not score locally'. Lightning and paid compute stay excluded." Rules:

1. Qualify each generation backend first. A queue, a GPU type or the local GPU may generate E1, E2 or e0 clips only after it
   passes the same smoke test as Kaggle T4, with the reference clips reproduced within 1 sample step. A backend that fails is not
   used for generation. That is not a stop condition for the others.
2. Run in parallel. Submit the smoke job to gpuq-eal now, without waiting for the Kaggle lane. Split each stage by shard across
   the qualified backends so the chain finishes as early as possible. The stage order stays as the priority order. Record the
   backend of every shard in its manifest.
3. gpuq-eal: queue behind the jobs already there; do not reorder, cancel or modify any job that is not ours. The reorder
   permission applies to gpuq-personal only.
4. Scoring may run on the local computer or on a queue CPU, in the frozen scorer environment only. All cells that enter one
   verdict are scored on the same host, and that host must pass the scorer gate.
5. Local computer: use it for everything it can finish in time, including generation if it has a GPU that passes rule 1. Do not
   delete anything to free disk space. If space is short, use a queue.
6. The smoke report lists which backends qualified and the measured speed of each.

## Application at freeze time

* **Local computer.** It has no CUDA GPU (AMD Radeon integrated graphics only), so it generates nothing. C: has 1.37 GB free and
  there is no other drive. The frozen scorer environment (≈ 2 GB), the CLAP model (≈ 0.6 GB) and the audio do not fit, so it
  scores nothing (rule 5: use a queue). It runs the orchestration, the read-only queue checks, and the estimands computed from
  the KB-sized score files.
* **Generation backends.** Only T4 can qualify, because the protocols fix Tesla T4 and torch 1.13.1+cu117. Each backend has its
  own smoke job: gpuq-personal **Kaggle T4** and gpuq-personal **Colab T4** (the same personal Google account; one account per
  platform). PASS means all 16 reference clips within 1 LSB, dummy-WAV independence and idempotency. The smoke result records
  the backend and its measured s/clip.
* **gpuq-eal is authorised but not used until Gabriel confirms one point.** Its Kaggle account (`gbibboeal`) and its Google
  account are Gabriel's own, registered with his work e-mail. They are second accounts on the same two platforms as
  gpuq-personal. Gabriel's first message says "Do not use multiple accounts to circumvent provider quotas". The gpuq
  documentation (HOW_IT_WORKS, "One account each, your own") records that Colab forbids "using multiple accounts to work around
  access or resource usage restrictions" and that Kaggle forbids having more than one account. Splitting this workload across
  both accounts to finish sooner is that case.
  If Gabriel decides to use gpuq-eal, the following apply:
  * rule 3: queue behind the existing jobs, with no reordering;
  * the EAL remote is mirrored into the project remote by the workstation;
  * every shard manifest names its backend.
* **Split (rule 2).** The stage stays the unit of priority. The qualified backends run the same stage on the shared remote
  (`erclm:gpuq-test/audioldm-7536`): Kaggle walks the shards forward and Colab in reverse. Each backend skips shards that are
  already complete. A shard that another backend completed during generation is discarded, so the first complete copy stays.
  Every shard manifest records `backend = {queue, platform, gpu, job, attempt}`.
* **Scoring (rule 4).**
  * A scoring job scores a whole verdict set (E1 or E2, including the gate cells: e0 r0 or the frozen clips) in one session, in
    the frozen environment. It stores the files under its host tag, `audioldm-7536/scores/<job>.a<attempt>/`.
  * The gate is evaluated on that host. A verdict uses only that host's files and refuses any cell scored elsewhere.
  * The final E1 result, with dense, is scored as one full set after e0d.
  * The interim e1a report is not a verdict. It states its host and whether that host has passed the gate.
  * Queue CPU: gpuq-personal Kaggle CPU or Colab CPU.
* **Prep** runs on the gpuq-personal Colab lane as a CPU job, because that lane starts CPU jobs while it has no GPU. The audit
  loads one checkpoint at a time to fit 12 GB of RAM; its checks are unchanged.

## Code

`scripts/research/rebuttal_gen.py` (`backend_tag`, `--reverse`, first-copy-wins at store time), `rebuttal_smoke.py` (backend
and s/clip in `smoke_result_<job>.json`), `rebuttal_fetch_inputs.py` (sequential audit), `rebuttal_score_job.py` (`--set`,
host tag), `rebuttal_verdict.py` (`--host`, per-host validation, mixed-host refusal), `rebuttal_gpuq_submit.sh` (`PLATFORM`,
`REBUTTAL_BACKEND`, scoring sets, gpuq-eal refused), `rebuttal_gpuq_order.py` (both lanes, gpuq-personal only). Tests
`tests/research/test_rebuttal_{gen,verdict,score_job,gpuq_order}.py`: 13/13, 23/23, 10/10, 5/5.
