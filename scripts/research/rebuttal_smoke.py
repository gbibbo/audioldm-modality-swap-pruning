#!/usr/bin/env python3
"""REBUTTAL-7536 smoke stage (T4, one small job, no result). Run through rebuttal_gen.py --stage smoke.

  1. compatibility: regenerate frozen r0 clips (pruned2_A, recovered2; both durations; 4 prompts) and compare
     sample by sample with the lossless FLACs published on gh-pages. Source WAV sha256s come from
     configs/research/public_audio_examples_manifest.json. The reference run was a T4 with torch 1.13.1+cu117.
  2. dummy-WAV independence: one clip twice with two different dummy WAVs must be identical.
  3. raw smoke: pruned2_raw and recovered2_raw, 2 prompts x 2 durations (weight fingerprint check runs inside).
  4. interruption: the same shard is run twice through the stage code against the GPUQ remote; the second
     run must skip it.
  5. numbers for the estimate: seconds per clip per system and duration, peak VRAM.
Nothing here is scored with CLAP and nothing is a result of E1 or E2.
"""
import io, json, os, time
from pathlib import Path

import numpy as np

REF = "configs/research/public_audio_examples_manifest.json"
NPROMPTS = 4
GH = "https://raw.githubusercontent.com/gbibbo/audioldm-modality-swap-pruning/gh-pages/"


def reference_table():
    """{(system, context, prompt_index): (flac path on gh-pages, source wav sha256)} for the 83 % AudioCaps clips."""
    d = json.load(open(REF, encoding="utf-8"))
    out = {}
    for ex in d["examples"].values():
        for e in ex:
            for a in e["audio"]:
                b = a["source_wav_basename"]
                for sysn in ("pruned2_A", "recovered2"):
                    for ctx in ("ac_short", "ac_native"):
                        if b.startswith(f"{sysn}_{ctx}_p") and b.endswith("_r0.wav"):
                            pi = int(b.split("_p")[1].split("_")[0])
                            out[(sysn, ctx, pi)] = (a["file"], a["source_sha256"])
    return out


def fetch_flac(path):
    import soundfile as sf, urllib.request
    with urllib.request.urlopen(GH + path, timeout=120) as r:
        x, sr = sf.read(io.BytesIO(r.read()), dtype="int16")
    return x


def run(scratch):
    import rebuttal_gen as RG
    from gpuq.storage import Remote
    remote = Remote.from_env()
    gen = RG.Generator(scratch)
    ref = reference_table()
    all_p = {p["prompt_index"]: p for p in RG.prompts()}
    res = {"compat": [], "raw_smoke": [], "timing": {}, "provenance": None, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    import soundfile as sf
    out = Path(scratch) / "smoke"; out.mkdir(parents=True, exist_ok=True)
    avail = sorted({k[2] for k in ref if k[0] == "recovered2" and k[1] == "ac_short"})
    # 1 compatibility
    for sysn in ("pruned2_A", "recovered2"):
        for ctx in ("ac_short", "ac_native"):
            for pi in avail[:NPROMPTS]:
                if (sysn, ctx, pi) not in ref:
                    continue
                gen.load(sysn, ctx)
                row, f = gen.clip(ctx, all_p[pi], 0, sysn, str(out))
                y, _ = sf.read(f, dtype="int16"); x = fetch_flac(ref[(sysn, ctx, pi)][0])
                d = np.abs(x.astype(int) - y.astype(int)) if x.shape == y.shape else np.array([99999])
                res["compat"].append({"system": sysn, "context": ctx, "prompt_index": pi, "source_wav_sha256_frozen": ref[(sysn, ctx, pi)][1],
                                      "wav_sha256_here": row["wav_sha256"], "bit_identical": bool(d.max() == 0 and x.shape == y.shape),
                                      "max_abs_diff_lsb": int(d.max()), "n_samples_diff": int((d > 0).sum()), "gen_seconds": row["gen_seconds"]})
                print("compat", res["compat"][-1], flush=True)
    # 2 dummy independence (recovered2 / ac_short is loaded last for recovered2; use the first reference prompt)
    gen.load("recovered2", "ac_short")
    pi0 = avail[0]; a, fa = gen.clip("ac_short", all_p[pi0], 0, "recovered2", str(out))
    man = "artifacts/icassp_gate0/kim193_train_manifest.json"; old = open(man).read()
    w2 = "artifacts/icassp_gate0/rebuttal_dummy_b.wav"
    sf.write(w2, (0.3 * np.sin(2 * np.pi * 440 * np.arange(61440) / 16000)).astype(np.float32), 16000, subtype="PCM_16")
    json.dump({"data": [{"wav": w2, "caption": "x"}]}, open(man, "w"))
    (out / "b").mkdir(exist_ok=True)
    b, fb = gen.clip("ac_short", all_p[pi0], 0, "recovered2", str(out / "b")); open(man, "w").write(old)
    res["dummy_wav_independent"] = a["wav_sha256"] == b["wav_sha256"]
    # 3 raw smoke
    for sysn in ("pruned2_raw", "recovered2_raw"):
        for ctx in ("ac_short", "ac_native"):
            gen.load(sysn, ctx); gen.torch.cuda.reset_peak_memory_stats()
            secs = []
            for pi in avail[:2]:
                row, f = gen.clip(ctx, all_p[pi], 0, sysn, str(out)); secs.append(row["gen_seconds"])
            res["raw_smoke"].append({"system": sysn, "context": ctx, "sec_per_clip": secs, "peak_vram_gb": round(gen.torch.cuda.max_memory_allocated() / 2**30, 2),
                                     "unet_sha256": gen.fp0})
            print("raw", res["raw_smoke"][-1], flush=True)
    # 4 interruption / idempotency through the real storage, on a throwaway smoke cell
    RG.STAGES["_smoke_cell"] = [("recovered2", "ac_short", 0)]
    n_gen = [0]

    def tiny(s, c, r, ps):
        n_gen[0] += 1
        gen.load(s, c); rows, files = [], []
        for p in ps:
            row, f = gen.clip(c, p, r, s, str(out)); rows.append(row); files.append(f)
        return rows, files, {**gen.prov(), "smoke": True}
    saved = (RG.PREFIX, RG.prompts, RG.SHARD)
    RG.PREFIX = f"{saved[0]}/smoke/{os.environ.get('GPUQ_JOB_ID', 'local')}-{os.environ.get('GPUQ_ATTEMPT', '1')}-{int(time.time())}"; RG.prompts = lambda: [all_p[i] for i in avail[:2]]
    try:
        for k in (0, 1):
            RG.run_stage("_smoke_cell", remote, tiny, scratch)
        res["second_pass_regenerated_shards"] = n_gen[0] - 1
    finally:
        RG.PREFIX, RG.prompts, RG.SHARD = saved
    secs = {}
    for r in res["compat"]:
        secs.setdefault(f"{r['system']}/{r['context']}", []).append(r["gen_seconds"])
    res["timing"] = {k: {"mean": float(np.mean(v)), "max": float(np.max(v)), "n": len(v)} for k, v in secs.items()}
    res["provenance"] = gen.prov()
    res["pass"] = {"compat_all_within_1_lsb": all(r["max_abs_diff_lsb"] <= 1 for r in res["compat"]) and len(res["compat"]) > 0,
                   "dummy_wav_independent": res["dummy_wav_independent"], "idempotent": res["second_pass_regenerated_shards"] == 0}
    res["backend"] = RG.backend_tag(gen._gpu)
    res["speed_sec_per_clip"] = {**{f"{k} (EMA, frozen reference)": v["mean"] for k, v in res["timing"].items()},
                                 **{f"{r['system']}/{r['context']} (raw)": r["sec_per_clip"] for r in res["raw_smoke"]}}
    remote.put_json(res, f"{RG.PREFIX}/smoke/smoke_result_{os.environ.get('GPUQ_JOB_ID', 'local')}.json")
    print(json.dumps({k: v for k, v in res.items() if k != "compat"}, indent=1))
    ok = all(res["pass"].values())
    print("SMOKE", "PASS" if ok else "FAIL", res["pass"])
    return 0 if ok else 3          # a failed gate fails the job, so nothing that depends on it can start
