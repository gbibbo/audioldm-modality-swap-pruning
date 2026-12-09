# REBUTTAL-7536 raw data (ICASSP 2027 paper #7536)

This directory holds the raw per-clip records behind the two rebuttal checks E1 and E2: per-prompt CLAP
scores, generation manifests, and stage records. The verdict files are one level up
(`configs/research/rebuttal_7536_e1_result.json`, `rebuttal_7536_e2_result.json`) and are
reproducible from the scores here. Results and their reading are in `docs/rebuttal_7536_results.md`.

Not here:

* the WAVs. They stay on the project remote under `audioldm-7536/gen/`, as one tar per shard, each
  recorded with its md5 in the manifest.
* model checkpoints.
* credentials.

The total size is about 10 MB: about 3 MB of JSON plus about 6.5 MB of job logs.

## Layout

```text
scores/<host>/            per-prompt CLAP cosines, one file per cell, scored on one host
  _host.json              host record: cells scored, start/end time, code SHA, CPU flags
  <system>__<context>__r<k>.json         a new cell (results[0].cosines: 192 values, prompt order)
  frozen__<system>__<context>__r0.json   the frozen submitted clips, rescored on this host for the scorer gate
manifests/<cell>/shard_NN.json   generation manifest of one shard
  backend, provenance     job, GPU, CUDA/torch, git SHA (clean), U-Net sha256 before/after, peak VRAM
  rows[]                  one row per clip: prompt_index, ytid, system, context, duration_s,
                          replicate_index, seed, DDIM/guidance/eta, clap_text_dropped, wav, wav_sha256
  tar                     md5 and size of the shard tar on the remote
stages/<stage>__<job>.json       stage completion record (shards, skipped, finished_utc, provenance)
frozen_reference/                the frozen per-prompt scores of the submitted paper (Lightning scorer outputs), byte-identical
  xsev_sev2_groups_out.json      sha256 6235857f…; P (pruned2_A) and P+FT (recovered2), r0; the gate's reference and E2's r0
  xsev_dense192_groups_out.json  sha256 e8029325…; dense control (not used by the rebuttal verdicts)
manifests_r0_frozen/<cell>.json  the 4 frozen r0 cells (pruned2_A, recovered2 x 2 contexts) as recovered from the
                                 Lightning Studio on 2026-12-06: prompt_index, ytid, wav, wav_sha256, and the sha256
                                 of the source generation manifest and transfer tar
runs/<job>/attempt-NN.log        the raw log of each direct Colab attempt (setup, generation or scoring), as captured
runs/<job>/attempt-NN.result.json   outcome, finished_utc, code SHA, ops SHA, GPU
SHA256SUMS_r0_and_runs           sha256 of every file in manifests_r0_frozen/ and runs/
```

The other per-prompt scorer outputs of the paper are in `configs/research/paper_score_outputs/`.

Both sha256 values are the ones committed in `configs/research/xsev_dense_192_control_result.json` (`inputs`).
The verdict script reads these files at `artifacts/icassp_gate0/_score_tmp/`, which is gitignored. The copies here are
the versioned record.

Cell names: `<system>__<context>__r<replicate>`.

* system:
  * `pruned2_A`: the paper's P at 83 %, rebuilt from the dense EMA weights.
  * `recovered2`: the released P+FT, EMA weights.
  * `pruned2_raw`: the released pruned U-Net, raw weights.
  * `recovered2_raw`: the released P+FT, raw weights.
* context: `ac_short` = AudioCaps prompts at 3.84 s; `ac_native` = the same prompts at 10.24 s.
* replicate: `r0` is the submitted generation seed; `r1` and `r2` are the two new seeds of E2.

## What came from where

| stage | job | ref | cells | shards |
|---|---|---|---|---|
| e1a | `aldm7536-e1a-colab-3` | `41543a8` | `pruned2_raw` × 2 contexts, r0 | 16 |
| e1b | `aldm7536-e1b-colab-2` (11 shards) + `aldm7536-e1b-direct-1` (5 shards) | `41543a8` | `recovered2_raw` × 2 contexts, r0 | 16 |
| e2r1 | `aldm7536-e2r1-direct-2` | `8ac8d67` | `pruned2_A`, `recovered2` × 2 contexts, r1 | 32 |
| e2r2 | `aldm7536-e2r2-direct-1` | `8ac8d67` | `pruned2_A`, `recovered2` × 2 contexts, r2 | 32 |

The generation path is identical at `41543a8` and `8ac8d67`. Every run used the same settings:

* Tesla T4 (Colab Pro, high-RAM), torch 1.13.1+cu117;
* DDIM 50, guidance 2.5, η 0, fp32;
* initial noise shared with the frozen r0 systems.

| scoring host | used for | gate (route 1) |
|---|---|---|
| `aldm7536-score-E1-colab-5.a1` | E1, e1a only (superseded by the full set) | PASS |
| `aldm7536-score-E1-direct-1.a1` | **E1 full set** (`rebuttal_7536_e1_result.json`) | PASS |
| `aldm7536-score-E2-direct-1.a1` | E2 (r0, r1) (superseded by three replicates) | PASS |
| `aldm7536-score-E2-direct-2.a1` | **E2 three replicates** (`rebuttal_7536_e2_result.json`) | PASS |

The scorer is fused CLAP `laion/clap-htsat-fused`, rev `365dea6e`, run in the frozen CPU environment. For the gate, each host rescores the frozen r0
clips and must match the frozen per-prompt scores within 1e-5. All four hosts did, with a largest difference of 8.8e-7.

## CLAP text dropout

AudioLDM's CLAP text conditioner keeps its training-time caption dropout at inference: with probability 0.1 per clip it
replaces the caption with the empty-text embedding. This is disclosed under Amendment 3 §1.8. Every new clip records the
decision in `rows[].clap_text_dropped`; 227 of the 2 304 new clips (9.9 %) are caption-less. The frozen r0 clips went
through the same mechanism, but their decisions were not recorded.

## Reproduce the verdicts (CPU)

Run from the repository root (Git Bash on Windows; use `.venv/bin/python` on Linux). This works offline from the files
in this directory. The verdict maths is deterministic: bootstrap namespace `REBUTTAL-7536|BOOTSTRAP|2026-12-03`, B = 10 000.

```bash
export OPENBLAS_CORETYPE=Haswell PYTHONIOENCODING=utf-8
mkdir -p artifacts/rebuttal_7536/scores artifacts/icassp_gate0/_score_tmp
cp -r configs/research/rebuttal_7536_data/scores/* artifacts/rebuttal_7536/scores/
cp configs/research/rebuttal_7536_data/frozen_reference/*.json artifacts/icassp_gate0/_score_tmp/
.venv/Scripts/python scripts/research/rebuttal_verdict.py --validate-scorer --host aldm7536-score-E1-direct-1.a1
.venv/Scripts/python scripts/research/rebuttal_verdict.py --verdict E1 --host aldm7536-score-E1-direct-1.a1
.venv/Scripts/python scripts/research/rebuttal_verdict.py --validate-scorer --host aldm7536-score-E2-direct-2.a1
.venv/Scripts/python scripts/research/rebuttal_verdict.py --verdict E2 --host aldm7536-score-E2-direct-2.a1
git status --short configs/research/    # expected: no change to the four rewritten JSON files
```

Checked on 2026-12-07: all four commands pass the gate and rewrite `rebuttal_7536_e1_result.json`,
`rebuttal_7536_e2_result.json` and both validation files byte for byte. With the GPUQ package on `PYTHONPATH` and
`GPUQ_REMOTE=erclm:gpuq-test`, `--fetch-scores` downloads the same score files from the project remote instead.
