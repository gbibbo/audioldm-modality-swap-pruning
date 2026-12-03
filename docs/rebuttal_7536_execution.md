# REBUTTAL-7536 — environment restoration and GPUQ execution record (living document)

Scope: the ICASSP 2027 rebuttal checks E1 (`docs/rebuttal_7536_e1_raw_baseline.md`) and E2
(`docs/rebuttal_7536_e2_seed_robustness.md`). This file is the operational record; the two protocols are the frozen science.

## 1. Submitted manuscript

* Submitted PDF `20260915030747_499926_7536.pdf`, title *Post-Pruning Recovery in Text-to-Audio Diffusion Depends on Requested
  Duration and Prompt Set*, ICASSP 2027 paper #7536, **sha256 `ae012a1299232b99fb97c38fe9b1c1f017adae3d625a12e8accb487f71a35c49`**.
  Kept locally by Gabriel, not committed.
* **No commit corresponds to it.** The latest manuscript in Git (`icassp/icassp_operating_point.pdf`, sha256 `436785e7…`, marker
  `draft17-plumbley-clarity`, commit `5941509`, 2026-09-15) is titled *… Depends on the Inference Setting*. No branch contains
  the submitted title (`git log --all -S`, `git grep` over all remote refs). The submitted version is therefore a later edit
  made outside the repository; Draft 17 must not be called the submitted version. The public README and manuscript are left
  untouched until Gabriel reviews any change.
* Numbers in the submitted text checked against the committed result JSONs: R 0.085 / 0.244, J 0.159 [0.131, 0.187]
  (`xsev_result.json` PRIMARY_A), B/EMA J 0.161 [0.132, 0.190] (SENSITIVITY_B). Its limitations paragraph states the open
  point E2 addresses ("One generated sample per prompt and condition … leaves variation across diffusion seeds unresolved").
  The repository's `verify_draft*_numbers.py` scripts check only their own drafts and cannot run against Draft 17 or the
  submitted PDF (marker check), so they were not used as evidence.

## 2. Environment on this computer (Windows 11, 2026-12-03)

* Repository `C:\VS\audioldm`, branch `rebuttal/icassp2027-7536` from `main` @ `62da0dd`; local identity `Gabriel Bibbó
  <gabobibbo@gmail.com>` (the project's history identity, not the EAL one); `core.autocrlf=false` so the frozen sha256
  sidecars still verify (all 12 protocol sidecars OK; `xsev_result.json.sha256` records a 12-hex prefix, which matches).
* `.venv`: uv CPython **3.10.20**, CPU wheels at the `poetry.lock` versions (torch 1.13.1+cpu, torchaudio 0.13.1, torchvision
  0.14.1, numpy 1.23.5, scipy 1.9.3, librosa 0.9.2, transformers 4.30.2, pytorch-lightning 2.1.1, wandb 0.16.0, …; the
  `+cu117` build is used on the GPU machines). The repo is put on the path by a `.pth` file (Lightning used `poetry install`'s
  editable root). The `OPENBLAS_CORETYPE=Haswell` guard is set in every command; the Ryzen 5850U is not the Sapphire Rapids
  CPU that needed it, but the frozen scripts set it anyway.
* Scoring is never done on this computer (Gabriel 2026-12-03; C: has < 2 GB free). The frozen scorer environment
  (`.venv-metrics`: torch **2.2.2+cpu**, transformers 4.30.2, librosa 0.11.0, numpy 1.26.4, the full pin set
  `docs/sa3/metrics_requirements.txt`, the versions in every committed xsev scorer provenance) is built on the Kaggle CPU machine
  by `scripts/research/rebuttal_setup_metrics_env.sh`. The torch 1.13.1 environment above is the *generation* environment only.
  The checkpoints (11 GB) are not stored here either; the prep job fetches and caches them on the GPUQ remote.
* CPU tests (`tests/research/`, 2026-12-03): 25 PASS; not runnable here for missing inputs: `test_conditioning_paths`
  (CLAP conditioner .pt), `test_random_masks` and `test_materialize_channel_mult` (dense/severity-1 checkpoints),
  `test_reversal_v1_1` (AudioCaps train.csv, part of the 31 GB dataset). The first two run in the prep job.

## 3. Artifacts: recovered, re-fetchable, missing

| artifact | where it was | status |
|---|---|---|
| dense, pruned dp1, recovered dp1, ranking pkl | Zenodo 21977996 | re-fetchable, md5 published; ranking fetched + md5 OK locally |
| CLAP conditioner, VAE, HiFi-GAN 16k | Zenodo 14342967 `checkpoints.tar` (7.8 GB) | re-fetchable, tar md5 published |
| 48 frozen r0 clips of `pruned2_A`/`recovered2` (12 prompts × 2 durations) | gh-pages, lossless FLAC, source sha256 in `public_audio_examples_manifest.json` | **recovered** (reference for the compatibility gate) |
| frozen per-clip WAVs of the 83 % runs | Lightning Studio / `/teamspace/jobs/*/artifacts` | **not reachable** (see §5) |
| frozen per-prompt CLAP outputs `artifacts/icassp_gate0/_score_tmp/{xsev_sev2,xsev_dense192,…}_groups_out.json` | Lightning Studio, gitignored | **not reachable**; needed for every paired E1/E2 estimand |
| AudioCaps dataset (31 GB) | Zenodo 14342967 | not needed for E1/E2 generation or scoring |

Released raw pruned checkpoint (the file whose EMA is unusable), hashed 2026-12-03 by streaming it from Zenodo 21977996
through sha256 and md5 in memory (nothing written to disk): `l1_audioldm-m-full_p1_dp1.ckpt`, 3 192 129 326 bytes, md5
`2427ffb5955d56980f81dadeae189bbc` (= published), **sha256 `97dd37af9bdfa67068992e5f06f2b9a7151e608ab795b7e2e755fc745db542be`**.
The loader drops exactly `model.diffusion_model.input_blocks.10.0.skip_connection.weight` and `...skip_connection.bias`.
The prep job's `--audit` recomputes the sha256 on the downloaded copy.

Committed per-prompt vectors exist only for severity 1 (`reversal_v1_1_result.json`, `op_duration_discriminator_1_result.json`).
For severity 2 only means and CIs are committed, so paired contrasts against the frozen r0 need the Lightning scorer outputs or
the fallback stage `e0` (regenerate r0 of `pruned2_A`, `recovered2`, `dense`: 1 152 clips, then rescore all with the frozen
convention). The fallback never replaces a published number; the result JSON records which source was used.

## 4. GPUQ

* Queues on this computer: `C:\VS\gpuq` (upstream code), `C:\VS\gpuq-personal` (**Gabriel's personal queue**, ops repo
  `gbibbo/gpuq-personal`, dispatcher on the Raspberry Pi, Colab + Kaggle user `gabrielbibb`, storage `erclm:gpuq-test`),
  `C:\VS\gpuq-eal` (**Edge Audio Labs queue**, `gedgeaudiolabs/gpuq`, EAL accounts and Drive). This project uses only the
  personal queue: it is independent research and no authorisation to use EAL compute or storage for it is on record.
* Dispatcher state read 2026-12-03 16:21Z (`gpuq status`, read-only): dispatcher at `1f88584`; Colab lane idle, resting for
  lack of a GPU (`no_gpu` since 2026-12-03 07:xx); Kaggle lane busy with another project's job (`almvad-ensayogpu-lora-1`,
  attempt 2, > 6 h against a 0.4 h timeout, overdue already notified), then `almvad-lora-piloto-1` (7 h) waiting behind it.
  Jobs queued here run after those (first ready, first served).
* Backend choice: **Kaggle T4 only** (`--platform kaggle`). Reasons: every frozen clip is a Tesla T4 clip and the cu117 wheels
  carry no SASS for Kaggle's P100; GPUQ keeps a job on the platform of its first attempt, and Colab currently gives no GPU and
  reclaims VMs that run rclone. Kaggle gives about 30 GPU-h a week and 12 h per session, free. No paid compute is involved.
* Storage: GPUQ's `Remote.from_env()` (`GPUQ_REMOTE` = `erclm:gpuq-test`), project folder `audioldm-7536/`:
  `inputs/` (verified checkpoint cache), `audit/`, `gen/<system>__<context>__r<k>/shard_XX.{tar,json}`, `gen/_stages/`,
  `smoke/`. Uploads use `Remote.put` (write `.part`, rename, verify size + md5). A shard counts as done only when its json exists,
  lists exactly its 24 prompts and the tar matches the json's size and md5; the json is written after the tar.
* Scheduling (gpuq code, `jobs.pick`): one job at a time per lane; a free lane takes the first runnable job in `queue.json`
  order; there is no priority command, and `queue.json` may be edited directly (HOW_IT_WORKS). With Gabriel's permission
  (2026-12-03) `scripts/research/rebuttal_gpuq_order.py` moves this project's pending jobs just before the first pending
  Kaggle-eligible job of another project, through gpuq's own read-modify-write. It changes the order of entries only: nothing is
  cancelled or edited, and the running job is untouched. `rebuttal_gpuq_submit.sh` runs it after every `gpuq add`.
* Kaggle GPU quota (`kaggle quota`, account `gabrielbibb`, read 2026-12-03 18:4xZ): **18.60 h left of 30 h**, 11.40 h used,
  reset 2026-12-05 00:00Z (Friday 21:00 Montevideo). The running `almvad-ensayogpu-lora-1` keeps drawing from it until it ends.
* Pinning: `scripts/research/rebuttal_gpuq_submit.sh` refuses a dirty tree or an unpushed HEAD and queues `--ref <full SHA>`.
  Every shard json carries git SHA, GPUQ job/attempt/platform, GPU name, torch/CUDA/cuDNN versions, peak VRAM, manifest
  sha256, the in-memory U-Net sha256 before and after, and per-clip seed, settings and WAV sha256.

## 4b. Amendment 2 (2026-12-03): backends

Authorised: the local computer, gpuq-personal, gpuq-eal (Lightning and paid compute excluded). Local computer: no CUDA GPU and
1.37 GB free, so no generation and no scoring. gpuq-personal: Kaggle T4 and Colab T4 lanes; each generates only after its own
smoke PASS. They split each stage on the shared remote (Kaggle forward, Colab `--reverse`), and the backend is recorded per
shard. Scoring: one host per verdict set (`score-E1`, `score-E2`), gated on that host; `score-interim-e1a` for the early
report. gpuq-eal: held (its Kaggle and Google accounts are Gabriel's second accounts; see Amendment 2), and the submit script
refuses it. Colab jobs: `PLATFORM=colab bash scripts/research/rebuttal_gpuq_submit.sh <stage> <n> [deps]` → `aldm7536-<stage>-colab-<n>`.

## 5. Lightning (not used)

The Lightning CLI on this computer (2026.8.18) answered 410 to `studio list`. A read-only probe with the current SDK
(2026.12.2, isolated uv env) went through the SDK's login flow, which saved a new login in the Windows keychain
(`~/.lightning/login.json`) and removed `~/.lightning/credentials.json`; `whoami` then returned 403. No Studio was started,
nothing was billed, no file was read. Lightning is not touched again without Gabriel. Recovering the frozen `_score_tmp`
outputs from the Studio drive is the cheapest way to avoid stage e0.

## 6. Runbook (as of 2026-12-03, after Gabriel's GO)

Order (Gabriel 2026-12-03, fallback order per Amendment 1): prep → smoke → [smoke PASS, quota reported] → e1a → score-e1a
(interim report) → e1b → score-e1b → [frozen scores not delivered: e0 → score-e0] → e2r1 → score-e2r1 → e2r2 → score-e2r2
→ [fallback only: e0d → score-e0d; until then ρ uses the committed dense means, interval pending]. A failed smoke stops
everything: nothing further is queued. Queue from `C:\VS\audioldm` in Git Bash; each call pins the pushed HEAD and reorders:

```bash
bash scripts/research/rebuttal_gpuq_submit.sh prep 2                                   # Kaggle CPU: inputs, audit, scorer-env check, tests
bash scripts/research/rebuttal_gpuq_submit.sh smoke 2 aldm7536-prep-2                  # T4: exits non-zero if any gate fails
# after the smoke PASS (SMOKED_SHA = the commit the smoke ran at; generation path must be identical):
export SMOKED_SHA=<sha>
bash scripts/research/rebuttal_gpuq_submit.sh e1a 1 aldm7536-smoke-2
bash scripts/research/rebuttal_gpuq_submit.sh score-e1a 1 aldm7536-e1a-1               # Kaggle CPU, frozen scorer env
bash scripts/research/rebuttal_gpuq_submit.sh e1b 1 aldm7536-e1a-1
bash scripts/research/rebuttal_gpuq_submit.sh score-e1b 1 aldm7536-e1b-1
# only if the frozen r0 scores are not delivered by the end of e1b (Amendment 1: e0, then E2, dense last):
bash scripts/research/rebuttal_gpuq_submit.sh e0 1 aldm7536-e1b-1
bash scripts/research/rebuttal_gpuq_submit.sh score-e0 1 aldm7536-e0-1
# E2 (after e1b, or after e0 on the fallback path):
bash scripts/research/rebuttal_gpuq_submit.sh e2r1 1 aldm7536-e1b-1                   # (dependency aldm7536-e0-1 on the fallback path)
bash scripts/research/rebuttal_gpuq_submit.sh score-e2r1 1 aldm7536-e2r1-1
bash scripts/research/rebuttal_gpuq_submit.sh e2r2 1 aldm7536-e2r1-1
bash scripts/research/rebuttal_gpuq_submit.sh score-e2r2 1 aldm7536-e2r2-1
# fallback only, last:
bash scripts/research/rebuttal_gpuq_submit.sh e0d 1 aldm7536-e2r2-1
bash scripts/research/rebuttal_gpuq_submit.sh score-e0d 1 aldm7536-e0d-1
```

GPUQ runs jobs in queue order, so a scoring job queued before the next generation job runs first. An interrupted stage is
resumed by queueing the same stage again with the next number (`... e1a 2`): finished shards and finished score files are
skipped. Follow with `cd C:\VS\gpuq-personal && python -m gpuq status | logs <job>`. Afterwards, on this computer (it reads
KB-sized score files and scores no audio):

```bash
python scripts/research/rebuttal_verdict.py --fetch-scores --validate-scorer      # Addition A gate -> rebuttal_7536_scorer_validation.json
python scripts/research/rebuttal_verdict.py --interim-e1a                         # points from committed means, intervals pending
python scripts/research/rebuttal_verdict.py --verdict E1                          # refused unless the gate is PASS; then --verdict E2
```

If Gabriel delivers the frozen outputs: put `xsev_sev2_groups_out.json` in `artifacts/icassp_gate0/_score_tmp/` (its sha256 must
be `6235857f…`, as committed). Upload the frozen clips as `audioldm-7536/frozen/<system>__<context>__r0.{tar,json}`, then run
`score-frozen` for route 1 of the gate.
