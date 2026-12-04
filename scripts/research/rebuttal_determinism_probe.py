#!/usr/bin/env python3
"""REBUTTAL-7536 determinism probe (diagnostic only; Gabriel 2026-12-04: "hacé la prueba de determinismo").

Why: the Colab Pro smoke (aldm7536-smoke-colab-2) failed. 14/16 frozen reference clips were within 1 LSB, 2/16 diverged
completely, and two clips regenerated in the same session got different WAV hashes. This probe asks two questions on one T4:
  Q1  Is generation repeatable run to run, without and with deterministic cuDNN / torch settings?
  Q2  With deterministic settings, are the 16 reference clips within 1 LSB of the frozen FLACs?
It produces no E1/E2 clip and qualifies no backend; it changes nothing in the generation path (the settings are applied in
this process only). Every clip of the 16-clip smoke set (pruned2_A, recovered2 x ac_short, ac_native x 4 prompts) is made in
two sweeps; each sweep reloads every pipeline, so repeats are across loads, as in the failed smoke.

  --mode baseline   the generation path as it is (as the smoke ran)
  --mode det        torch.backends.cudnn.deterministic = True, cudnn.benchmark = False,
                    torch.use_deterministic_algorithms(True, warn_only=True), CUBLAS_WORKSPACE_CONFIG=:4096:8 (set before torch)
  --mode cond0      the conditioner's text dropout off (unconditional_prob = 0.0 after every load); trace in every mode
  --mode drop1      the caption always dropped (unconditional_prob = 1.0 after every load): which references are caption-less clips
  --compare         read the result files of --modes and print the summary
Results: audioldm-7536/diag/<job>/<mode>.json on the GPUQ remote. Each clip row records sha256, max |diff| to the reference
and to the other sweep, and a hash of the torch / CUDA / numpy RNG states just before the clip (does global RNG state matter).
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("baseline", "det", "cond0", "drop1"))
ap.add_argument("--modes", default="baseline,det", help="modes compared by --compare")
ap.add_argument("--compare", action="store_true")
ap.add_argument("--scratch", default=os.environ.get("GPUQ_SCRATCH", "artifacts/rebuttal_7536/scratch"))
a = ap.parse_args()
if a.mode == "det":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must precede the CUDA context

sys.path.insert(0, os.getcwd()); sys.path.insert(0, "scripts/research")
import numpy as np
from gpuq.storage import Remote

JOB = os.environ.get("GPUQ_JOB_ID", "local")
DIAG = f"audioldm-7536/diag/{JOB}"


def rng_hash(torch):
    h = hashlib.sha256()
    h.update(torch.get_rng_state().numpy().tobytes())
    h.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    h.update(np.random.get_state()[1].tobytes())
    return h.hexdigest()[:16]


def probe(mode, remote):
    import soundfile as sf
    import rebuttal_gen as RG
    import rebuttal_smoke as SM
    gen = RG.Generator(a.scratch)
    torch = gen.torch
    if mode == "det":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    # trace (all modes, behaviour unchanged): the CLAP conditioner's own text dropout. Upstream default unconditional_prob=0.1,
    # not overridden by the frozen config (research_pruning/diagnostics/conditioning.py); forward() replaces the caption
    # embedding by the empty-text token when torch.rand(1) < unconditional_prob (global CPU RNG).
    import audioldm_train.conditional_models as CM
    _md = CM.CLAPAudioEmbeddingClassifierFreev2.make_decision
    events = []

    def traced(self, prob):
        r = _md(self, prob); events.append((float(prob), bool(r))); return r
    CM.CLAPAudioEmbeddingClassifierFreev2.make_decision = traced
    if mode in ("cond0", "drop1"):                      # unconditional_prob = 0 (or 1) on the conditioner after every load
        _load = gen.load

        def load0(sysn, ctx):
            _load(sysn, ctx)
            for m in gen.model.cond_stage_models:
                if isinstance(m, CM.CLAPAudioEmbeddingClassifierFreev2):
                    m.unconditional_prob = 0.0 if mode == "cond0" else 1.0
        gen.load = load0
    ref = SM.reference_table()
    all_p = {p["prompt_index"]: p for p in RG.prompts()}
    avail = sorted({k[2] for k in ref if k[0] == "recovered2" and k[1] == "ac_short"})[:SM.NPROMPTS]
    flac = {}
    out = Path(a.scratch) / f"probe_{mode}"; out.mkdir(parents=True, exist_ok=True)
    rows, wavs = [], {}
    for sweep in (1, 2):
        for sysn in ("pruned2_A", "recovered2"):
            for ctx in ("ac_short", "ac_native"):
                gen.cur = None                                   # force a reload in every sweep
                gen.load(sysn, ctx)
                for pi in avail:
                    if (sysn, ctx, pi) not in ref:
                        continue
                    st = rng_hash(torch); events.clear()
                    d = out / f"s{sweep}"; d.mkdir(exist_ok=True)
                    row, f = gen.clip(ctx, all_p[pi], 0, sysn, str(d))
                    y, _ = sf.read(f, dtype="int16")
                    key = (sysn, ctx, pi)
                    if key not in flac:
                        flac[key] = SM.fetch_flac(ref[key][0])
                    x = flac[key]
                    dref = int(np.abs(x.astype(int) - y.astype(int)).max()) if x.shape == y.shape else 99999
                    r = {"sweep": sweep, "system": sysn, "context": ctx, "prompt_index": pi, "wav_sha256": row["wav_sha256"],
                         "max_abs_diff_ref_lsb": dref, "n_diff_ref": int((x != y).sum()) if x.shape == y.shape else -1,
                         "rng_state_hash_before": st, "gen_seconds": row["gen_seconds"],
                         "clap_dropout_calls": [list(e) for e in events], "text_dropped": any(r for _p, r in events)}
                    if sweep == 2:
                        y1 = wavs[key]
                        r["max_abs_diff_sweep1_lsb"] = int(np.abs(y1.astype(int) - y.astype(int)).max())
                        r["same_as_sweep1"] = bool(np.array_equal(y1, y))
                    wavs[key] = y
                    rows.append(r)
                    print(mode, json.dumps(r), flush=True)
    s2 = [r for r in rows if r["sweep"] == 2]
    res = {"mode": mode, "job": JOB, "attempt": os.environ.get("GPUQ_ATTEMPT"), "provenance": gen.prov(),
           "settings": {"cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
           "rows": rows,
           "summary": {"n_clips_per_sweep": len(s2),
                       "repeatable_all": all(r["same_as_sweep1"] for r in s2),
                       "n_repeatable": sum(r["same_as_sweep1"] for r in s2),
                       "max_diff_between_sweeps_lsb": max(r["max_abs_diff_sweep1_lsb"] for r in s2),
                       "within_1_lsb_of_reference": {f"sweep{k}": sum(r["max_abs_diff_ref_lsb"] <= 1 for r in rows if r["sweep"] == k)
                                                     for k in (1, 2)},
                       "bit_identical_to_reference": {f"sweep{k}": sum(r["max_abs_diff_ref_lsb"] == 0 for r in rows if r["sweep"] == k)
                                                      for k in (1, 2)},
                       "text_dropped_clips": [f"s{r['sweep']} {r['system']}/{r['context']}/p{r['prompt_index']} ref_diff={r['max_abs_diff_ref_lsb']}"
                                              for r in rows if r["text_dropped"]],
                       "beyond_1_lsb_clips": [f"s{r['sweep']} {r['system']}/{r['context']}/p{r['prompt_index']} dropped={r['text_dropped']}"
                                              for r in rows if r["max_abs_diff_ref_lsb"] > 1]}}
    remote.put_json(res, f"{DIAG}/{mode}.json")
    print("PROBE", mode, json.dumps(res["summary"]), flush=True)


def compare(remote):
    out = {m: remote.get_json(f"{DIAG}/{m}.json")["summary"] for m in a.modes.split(",")}
    print("PROBE COMPARE", json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    remote = Remote.from_env()
    if a.compare:
        compare(remote)
    else:
        probe(a.mode, remote)
