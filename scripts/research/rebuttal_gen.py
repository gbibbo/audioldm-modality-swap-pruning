#!/usr/bin/env python3
"""REBUTTAL-7536 generation adapter (GPU job entry, GPUQ). Protocols: docs/rebuttal_7536_e1_raw_baseline.md and
docs/rebuttal_7536_e2_seed_robustness.md.

Nothing scientific lives here: weights come from reversal_xsev_gen.build_backbone, seeds and x_T from
reversal_xsev_gen.gen_seed / make_x_T, sampling from gate0_generator.generate. This file only splits a stage into
deterministic shards, stores each finished shard on the GPUQ remote, and skips shards already there, so a lost
machine costs at most one shard.

Stages (complete before the next one starts, so an interruption never leaves a half replicate as the last word):
  e1a   pruned2_raw    x {ac_short, ac_native} x r0      384 clips   (E1 first priority)
  e1b   recovered2_raw x {ac_short, ac_native} x r0      384 clips
  e2r1  {pruned2_A, recovered2} x {ac_short, ac_native} x r1   768 clips
  e2r2  same, r2                                               768 clips
  e0    fallback, only if the frozen r0 scores are not recovered: replicate 0 of pruned2_A, recovered2 (768 clips)
  e0d   fallback, after e0: replicate 0 of dense (384 clips), only for the dense-gap ratios (Gabriel 2026-12-03: dense last)
  smoke reference-clip compatibility + raw-weight smoke + timing (small, not a result)

Run:  python scripts/research/rebuttal_gen.py --stage e1a
      python scripts/research/rebuttal_gen.py --stage e1a --dry-plan      (no torch, prints the shard table)
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, tarfile, time
from pathlib import Path

os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
sys.path.insert(0, "scripts/research"); sys.path.insert(0, os.getcwd())

AC_MANIFEST = "configs/research/xsev_audiocaps_manifest.json"
PREFIX = "audioldm-7536"                       # folder of this project under GPUQ_REMOTE; nothing else writes here
SHARD = 24                                     # prompts per shard: 8 shards per (system, context, replicate) cell
CTXS = ("ac_short", "ac_native")
STAGES = {
    "e1a": [("pruned2_raw", c, 0) for c in CTXS],
    "e1b": [("recovered2_raw", c, 0) for c in CTXS],
    "e2r1": [(s, c, 1) for s in ("pruned2_A", "recovered2") for c in CTXS],
    "e2r2": [(s, c, 2) for s in ("pruned2_A", "recovered2") for c in CTXS],
    # NOT part of E1/E2. Only if the frozen replicate-0 scores on Lightning cannot be recovered: regenerates r0 of the EMA
    # systems so the paired estimands can be computed, and validates the scorer (group means vs xsev_result.json). It never
    # replaces a frozen number. Dense is a separate, later stage: it only enters the dense-gap ratios.
    "e0": [(s, c, 0) for s in ("pruned2_A", "recovered2") for c in CTXS],
    "e0d": [("dense", c, 0) for c in CTXS],
}
FRAMES = {"ac_short": 61472, "ac_native": 163872}


def cell_name(system, context, rep):
    return f"{system}__{context}__r{rep}"


def prompts():
    return sorted(json.load(open(AC_MANIFEST, encoding="utf-8"))["prompts"], key=lambda p: p["prompt_index"])


def shards(items, size=SHARD):
    return [(i // size, items[i:i + size]) for i in range(0, len(items), size)]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def shard_rel(cell, k):
    return f"{PREFIX}/gen/{cell}/shard_{k:02d}"


def shard_done(remote, cell, k, want_indices):
    """True iff the shard's json is stored, covers exactly these prompts, and the tar has the size and md5 it records."""
    rel = shard_rel(cell, k)
    man = remote.get_json(rel + ".json")
    if not man or sorted(r["prompt_index"] for r in man["rows"]) != sorted(want_indices):
        return False
    st = remote.stat(rel + ".tar")
    return bool(st) and st["size"] == man["tar"]["size"] and (not st.get("md5") or st["md5"] == man["tar"]["md5"])


def store_shard(remote, cell, k, rows, files, prov, scratch):
    """tar first, json last: the json is the completion marker, so it must never exist without its tar."""
    tar = Path(scratch) / f"{cell}_shard_{k:02d}.tar"
    with tarfile.open(tar, "w") as t:
        for f in files:
            t.add(f, arcname=os.path.basename(f))
    meta = remote.put(tar, shard_rel(cell, k) + ".tar")
    remote.put_json({"cell": cell, "shard": k, "rows": rows, "tar": meta, "provenance": prov,
                     "backend": backend_tag(prov.get("gpu_name") if isinstance(prov, dict) else None)}, shard_rel(cell, k) + ".json")
    for f in list(files) + [tar]:
        os.unlink(f)


def backend_tag(gpu=None):
    """Which backend made a shard (Amendment 2, rule 2): queue (set by the submit script), platform, GPU, GPUQ job and attempt."""
    return {"queue": os.environ.get("REBUTTAL_BACKEND", "unknown"), "platform": os.environ.get("GPUQ_PLATFORM"), "gpu": gpu,
            "job": os.environ.get("GPUQ_JOB_ID"), "attempt": os.environ.get("GPUQ_ATTEMPT")}


def run_stage(stage, remote, generate_cell_shard, scratch, log=print, reverse=False):
    """generate_cell_shard(system, context, rep, shard_prompts) -> (rows, files, provenance). Pure orchestration.
    Several qualified backends may run the same stage on the shared remote (Amendment 2): one walks the shards forward, the
    other in reverse, each skips shards already complete, and a shard that became complete while it was being generated
    elsewhere is not stored again (the first complete copy stays)."""
    todo = [(s, c, r, k, ps) for (s, c, r) in STAGES[stage] for k, ps in shards(prompts())]
    if reverse:
        todo = todo[::-1]
    n_skip = 0
    for s, c, r, k, ps in todo:
        cell = cell_name(s, c, r)
        idx = [p["prompt_index"] for p in ps]
        if shard_done(remote, cell, k, idx):
            n_skip += 1
            continue
        rows, files, prov = generate_cell_shard(s, c, r, ps)
        if sorted(x["prompt_index"] for x in rows) != idx or len(files) != len(ps):
            raise SystemExit(f"{cell} shard {k}: incomplete ({len(rows)} rows for {len(ps)} prompts)")
        if shard_done(remote, cell, k, idx):
            log(f"{cell} shard {k:02d} was completed by another backend meanwhile; this copy is discarded", flush=True)
            for f in files:
                os.unlink(f)
            continue
        store_shard(remote, cell, k, rows, files, prov, scratch)
        log(f"stored {cell} shard {k:02d} ({len(rows)} clips)", flush=True)
    log(f"STAGE {stage} COMPLETE: {len(todo)} shards, {n_skip} already stored", flush=True)
    return len(todo), n_skip


# --------------------------------------------------------------------------------------------------- real generation
class Generator:
    """One pipeline in memory; swaps the U-Net when the system changes. Same setup as reversal_xsev_gen.main()."""

    def __init__(self, scratch):
        import torch
        import reversal_xsev_gen as XG
        import gate0_generator as G0
        self.torch, self.XG, self.G0, self.scratch = torch, XG, G0, Path(scratch)
        if not torch.cuda.is_available():
            raise SystemExit("PREFLIGHT FAIL: no CUDA device (the frozen clips are T4 clips)")
        gpu = torch.cuda.get_device_name(0)
        if "T4" not in gpu:
            raise SystemExit(f"PREFLIGHT FAIL: device is {gpu}; the frozen clips are Tesla T4 clips (cu117 has no SASS for P100)")
        self.dev = torch.device("cuda")
        self._gpu = gpu
        torch.load = G0._cpu_load
        import audioldm_train.modules.latent_diffusion.ddim as _ddim
        _oi, dev = _ddim.DDIMSampler.__init__, self.dev
        _ddim.DDIMSampler.__init__ = lambda s, m, schedule="linear", device=None, **k: _oi(s, m, schedule=schedule, device=dev, **k)
        self.cache = {}                                     # system -> loaded pipeline state
        self.cur = None
        # Amendment 3 (2026-12-06): record the CLAP conditioner's own text-dropout decision of every clip. Pass-through
        # wrapper: the original make_decision runs unchanged (same torch.rand draw), so the generated audio is unchanged.
        import audioldm_train.conditional_models as _cm
        _md, self._drops = _cm.CLAPAudioEmbeddingClassifierFreev2.make_decision, []
        if not getattr(_md, "_rebuttal_trace", False):
            def _traced(m, probability, _orig=_md, _log=self._drops):
                r = _orig(m, probability); _log.append((float(probability), bool(r))); return r
            _traced._rebuttal_trace = True
            _cm.CLAPAudioEmbeddingClassifierFreev2.make_decision = _traced

    def ensure_dummy(self):
        """generate() reads one WAV through the dataset loader; conditioning is text only, so its content is unused
        (checked by the smoke stage, which generates the same clip with two different dummies)."""
        p = "artifacts/icassp_gate0/kim193_train_manifest.json"
        if not os.path.exists(p):
            import numpy as np, soundfile as sf
            os.makedirs(os.path.dirname(p), exist_ok=True)
            w = "artifacts/icassp_gate0/rebuttal_dummy.wav"
            sf.write(w, np.zeros(61440, dtype=np.float32), 16000, subtype="PCM_16")
            json.dump({"data": [{"wav": w, "caption": ""}], "dummy": True}, open(p, "w"))

    def fingerprint(self, unet):
        h = hashlib.sha256()
        for k, v in sorted(unet.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def load(self, system, context):
        if self.cur == (system, context):
            return
        import yaml
        from measure_tgen import build_model
        XG, torch = self.XG, self.torch
        self.model = self.cur = None; import gc; gc.collect(); torch.cuda.empty_cache()   # never two pipelines at once
        cfg = yaml.load(open(XG.CONFIG), Loader=yaml.FullLoader)
        _m, _r, T, duration, _salt, _y, _i = XG.CTX[context]
        cfg["preprocessing"]["audio"]["duration"] = duration
        self.ensure_dummy()
        model, _ = build_model(cfg, self.dev); model = model.float()
        unet, ck = XG.build_backbone(system, cfg, self.dev)
        model.model.diffusion_model = unet.to(self.dev).eval()
        model._gate0_config = cfg; model.latent_t_size = T; model.use_ema = False; model.eval()
        self.model, self.ck, self.cfg, self.cur = model, ck, cfg, (system, context)
        self.fp0 = self.fingerprint(model.model.diffusion_model)
        if system in ("pruned2_raw", "recovered2_raw"):
            path = XG.PRUNED_DP1 if system == "pruned2_raw" else XG.REC_DP1
            sd = XG.G0._orig_load(path, map_location="cpu"); sd = sd.get("state_dict", sd)
            raw = {k[len("model.diffusion_model."):]: v for k, v in sd.items()
                   if k.startswith("model.diffusion_model.") and k[len("model.diffusion_model."):] not in XG.PRUNED_DP1_ORPHANS}
            h = hashlib.sha256()
            for k, v in sorted(raw.items()):
                h.update(k.encode()); h.update(v.float().contiguous().numpy().tobytes())
            if h.hexdigest() != self.fp0:
                raise SystemExit(f"PREFLIGHT FAIL: {system} U-Net in memory is not the checkpoint's raw weights")
        torch.cuda.reset_peak_memory_stats()

    def clip(self, context, p, rep, system, outdir):
        import numpy as np, soundfile as sf
        XG = self.XG
        pre = __import__("yaml").safe_load(open(XG.PREREG))["gate0"]["data"]
        C, F = pre.get("latent_c", 8), pre.get("latent_f_size", 16)
        x_T = XG.make_x_T(context, p["ytid"], rep, C, XG.CTX[context][2], F).to(self.dev)
        t0 = time.perf_counter()
        self._drops.clear()
        w = np.asarray(self.G0.generate(self.model, p["caption"], x_T, 50, 2.5, 0.0)).squeeze().astype(np.float32)
        drops = list(self._drops)
        sec = time.perf_counter() - t0
        path = os.path.join(outdir, f"{system}_{context}_p{p['prompt_index']}_r{rep}.wav")
        sf.write(path, w, 16000, subtype="PCM_16")
        if sf.info(path).frames != FRAMES[context] or not np.isfinite(w).all():
            raise SystemExit(f"bad output {path}")
        return {"ytid": p["ytid"], "prompt_index": p["prompt_index"], "replicate_index": rep,
                "seed": XG.gen_seed(context, p["ytid"], rep), "system": system, "context": context,
                "checkpoint": self.ck, "ddim": 50, "guidance": 2.5, "eta": 0.0, "latent_t": XG.CTX[context][2],
                "duration_s": XG.CTX[context][3], "n_samples": int(w.shape[-1]), "device": f"cuda:{self._gpu}",
                "gen_seconds": round(sec, 3), "wav": os.path.basename(path), "wav_sha256": sha256(path),
                "clap_text_dropout_p": drops[0][0] if drops else None, "clap_text_dropout_calls": len(drops),
                "clap_text_dropped": any(d for _p, d in drops)}, path

    def prov(self):
        t = self.torch
        return {**self.G0._git_info(), **self.G0._env_info(self.dev), "gpuq_code_sha": os.environ.get("GPUQ_CODE_SHA"),
                "gpuq_job": os.environ.get("GPUQ_JOB_ID"), "gpuq_attempt": os.environ.get("GPUQ_ATTEMPT"),
                "platform": os.environ.get("GPUQ_PLATFORM"), "gpu_name": self._gpu, "backend": backend_tag(self._gpu),
                "unet_sha256_before": self.fp0,
                "peak_vram_gb": round(t.cuda.max_memory_allocated() / 2**30, 3),
                "cudnn": t.backends.cudnn.version(), "manifest_sha256": sha256(AC_MANIFEST)}

    def shard(self, system, context, rep, ps):
        self.load(system, context)
        out = self.scratch / f"{cell_name(system, context, rep)}"
        out.mkdir(parents=True, exist_ok=True)
        rows, files = [], []
        for p in ps:
            row, f = self.clip(context, p, rep, system, str(out))
            rows.append(row); files.append(f)
        fp1 = self.fingerprint(self.model.model.diffusion_model)
        if fp1 != self.fp0:
            raise SystemExit(f"{system}/{context}: U-Net weights changed during generation (EMA swap?)")
        return rows, files, {**self.prov(), "unet_sha256_after": fp1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES) + ["smoke"])
    ap.add_argument("--dry-plan", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="walk the stage's shards backwards (second backend, Amendment 2)")
    ap.add_argument("--scratch", default=os.environ.get("GPUQ_SCRATCH", "artifacts/rebuttal_7536/scratch"))
    a = ap.parse_args()
    if a.dry_plan:
        rows = [(cell_name(*c), k, len(ps)) for c in STAGES.get(a.stage, []) for k, ps in shards(prompts())]
        print("\n".join(f"{c} shard {k:02d} {n}" for c, k, n in rows)); print("clips", sum(n for *_x, n in rows)); return 0
    os.makedirs(a.scratch, exist_ok=True)
    if a.stage == "smoke":
        import rebuttal_smoke
        return rebuttal_smoke.run(a.scratch)
    from gpuq.storage import Remote
    remote, gen = Remote.from_env(), Generator(a.scratch)
    n, skipped = run_stage(a.stage, remote, gen.shard, a.scratch, reverse=a.reverse)
    remote.put_json({"stage": a.stage, "shards": n, "backend": backend_tag(gen._gpu), "reverse": a.reverse, "skipped_on_this_attempt": skipped, "provenance": gen.prov() if skipped < n else None,
                     "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f"{PREFIX}/gen/_stages/{a.stage}__{os.environ.get('GPUQ_JOB_ID', 'local')}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
