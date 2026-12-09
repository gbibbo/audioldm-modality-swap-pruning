# Per-prompt scorer outputs of the paper (ICASSP 2027 paper #7536)

This directory holds the per-prompt scorer outputs behind the numbers of the submitted paper:

* the CLAP cosines;
* the Human-CLAP outputs (`*_hc_groups_out.json`);
* the shuffled-caption and real-audio anchor groups.

The result files one level up (`configs/research/*_result.json`) are computed from these outputs. Every `--verdict` mode of
the analysis scripts reads only these files. No WAV or GPU is needed.

The files were produced on the Lightning Studio and recovered from it on 2026-12-06 (ledger
REBUTTAL-7536-FROZEN-RECOVERED). They are byte-identical to that recovery. `SHA256SUMS` lists every file. Two of them,
`xsev_sev2_groups_out.json` and `xsev_dense192_groups_out.json`, also appear in
`configs/research/rebuttal_7536_data/frozen_reference/`, where the rebuttal scorer gate uses them.

## Layout

```text
score_tmp/<group>_groups_in.json    the scoring request: WAV file names, captions and prompt order
score_tmp/<group>_groups_out.json   the scorer output: one cosine per clip, in prompt order
score_tmp/ext2x2_scoring_provenance.json, _score_in.json, _score_out.json   scorer provenance and the last call
frozen_r0_gen_manifests/gen_manifest_<system>_<context>.json   generation manifests of the frozen severity-2 battery
                                    (pruned2_A, pruned2_B, recovered2 x ac_native, ac_short, music): seed,
                                    recipe, provenance and one row per clip
```

## Restore and rerun a verdict (CPU, offline)

```bash
mkdir -p artifacts/icassp_gate0/_score_tmp
cp configs/research/paper_score_outputs/score_tmp/*.json artifacts/icassp_gate0/_score_tmp/
(cd configs/research/paper_score_outputs && sha256sum -c SHA256SUMS)
.venv/bin/python scripts/research/native_crop_analysis.py --verdict      # rewrites native_crop_analysis_result.json
```

The other analyses follow the same pattern. Their `--verdict` mode reads the outputs; their `--emit` and `--score` modes
need the WAVs. The analyses are:

* `xsev_score_verdict.py` (no flags; it reads only the outputs);
* `xsev_dense_192_verdict.py --verdict`;
* `draft5_opsweep_verdict.py --exp {sweep,pubrecipe} --verdict`;
* `draft5_floor_ceiling.py --verdict`;
* `r2_verdict.py --verdict`.

Check run on 2026-12-09: `native_crop_analysis.py --verdict` from these files reproduced the committed result file
exactly, apart from line endings (Windows writes CRLF).

## Where the WAVs are

The WAVs are not in Git. Generated audio is never committed.

* **Frozen severity-2 battery (the paper's clips):** on the Lightning Studio `/teamspace/jobs/reversal-xsev-gen-*`. The
  768 r0 clips of `pruned2_A` and `recovered2` at both AudioCaps durations are also in the 2026-12-06 transfer tar
  `frozen_7536.tar`, sha256 `562a8e5a5a4dbabfc246c70740ee6ccad6f2f49e92cc20f7872ad1a18de2a2e9`. The per-clip WAV sha256
  values are in `configs/research/rebuttal_7536_data/manifests_r0_frozen/`.
* **Rebuttal clips (E1, E2):** on the project remote under `audioldm-7536/gen/`; see
  `configs/research/rebuttal_7536_data/README.md`.

To regenerate any clip, use the seed, recipe and code SHA recorded in its generation manifest.
