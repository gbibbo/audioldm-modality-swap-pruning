#!/usr/bin/env python3
"""REBUTTAL-7536 Amendment 3, smoke gate 2 as amended: dummy-WAV independence, checked at the start of a backend's first
generation job (stage e1a), before any E1/E2 clip is made.

gate0_generator.generate() reads one loader WAV through AudioDataset; the conditioning is text only, so its content must not
matter. The frozen smoke asked for byte identity, which this backend cannot give even for two runs of the same clip (run-to-run
jitter up to 1 LSB, ledger REBUTTAL-7536-DETERMINISM-PROBE), and its two generations could also differ by a CLAP text-dropout
decision. Here: one clip (recovered2 / ac_short / the first AudioCaps prompt, r0) is generated with the usual dummy and with a
440 Hz dummy, with the conditioner's text dropout off for these two clips only (unconditional_prob = 0), so the comparison is
about the loader WAV alone. PASS = max |diff| <= 1 int16 LSB. FAIL exits 3: the job fails and its dependants are blocked.
This process makes no E1/E2 clip; the generation that follows is a new process with the conditioner as configured.
Result: audioldm-7536/diag/<job>/dummy_check.json on the GPUQ remote.
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, os.getcwd()); sys.path.insert(0, "scripts/research")
import numpy as np
import soundfile as sf
from gpuq.storage import Remote
import rebuttal_gen as RG

JOB = os.environ.get("GPUQ_JOB_ID", "local")
scratch = Path(os.environ.get("GPUQ_SCRATCH", "artifacts/rebuttal_7536/scratch")) / "dummy_check"
gen = RG.Generator(str(scratch))
import audioldm_train.conditional_models as CM

gen.load("recovered2", "ac_short")
n_set = 0
for m in gen.model.cond_stage_models:
    if isinstance(m, CM.CLAPAudioEmbeddingClassifierFreev2):
        m.unconditional_prob = 0.0; n_set += 1
if n_set != 1:
    raise SystemExit(f"DUMMY CHECK FAIL: expected one CLAP conditioner, found {n_set}")
p = RG.prompts()[0]
(scratch / "a").mkdir(parents=True, exist_ok=True); (scratch / "b").mkdir(exist_ok=True)
ra, fa = gen.clip("ac_short", p, 0, "recovered2", str(scratch / "a"))
man = "artifacts/icassp_gate0/kim193_train_manifest.json"
old = open(man).read()
w2 = "artifacts/icassp_gate0/rebuttal_dummy_b.wav"
sf.write(w2, (0.3 * np.sin(2 * np.pi * 440 * np.arange(61440) / 16000)).astype(np.float32), 16000, subtype="PCM_16")
try:
    json.dump({"data": [{"wav": w2, "caption": "x"}]}, open(man, "w"))
    rb, fb = gen.clip("ac_short", p, 0, "recovered2", str(scratch / "b"))
finally:
    open(man, "w").write(old)
ya, _ = sf.read(fa, dtype="int16"); yb, _ = sf.read(fb, dtype="int16")
d = int(np.abs(ya.astype(int) - yb.astype(int)).max()) if ya.shape == yb.shape else 99999
ok = d <= 1 and not ra["clap_text_dropped"] and not rb["clap_text_dropped"]
res = {"job": JOB, "attempt": os.environ.get("GPUQ_ATTEMPT"), "rule": "Amendment 3: same clip, two loader dummies, text dropout "
       "off for these two clips only; PASS iff max |diff| <= 1 LSB", "pass": ok, "max_abs_diff_lsb": d,
       "n_samples_diff": int((ya != yb).sum()) if ya.shape == yb.shape else -1, "bit_identical": bool(d == 0),
       "clip": {"system": "recovered2", "context": "ac_short", "prompt_index": p["prompt_index"], "replicate": 0},
       "rows": [ra, rb], "provenance": gen.prov()}
Remote.from_env().put_json(res, f"{RG.PREFIX}/diag/{JOB}/dummy_check.json")
print("DUMMY CHECK", "PASS" if ok else "FAIL", json.dumps({k: res[k] for k in ("max_abs_diff_lsb", "n_samples_diff", "bit_identical")}),
      flush=True)
sys.exit(0 if ok else 3)
