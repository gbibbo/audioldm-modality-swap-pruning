#!/usr/bin/env python3
"""REBUTTAL-7536 scoring job: GPUQ, Kaggle CPU, frozen scorer environment (.venv-metrics, docs/sa3/metrics_requirements.txt).

Gabriel 2026-12-03: nothing is scored on the workstation; every score is made by this job and stored on the GPUQ remote.
Convention (frozen xsev scoring, scripts/research/xsev_score_emit.py + r2_verdict.score_groups):
  * one group = one (system, context, replicate) cell = the 192 AudioCaps prompts, items in prompt_index order 0..191,
    caption from configs/research/xsev_audiocaps_manifest.json;
  * each group is ONE seed-once fused-CLAP call (laion/clap-htsat-fused rev 365dea6e, np.random.seed(20260826) once per
    call); a cell is never scored shard by shard, and a cell with fewer than 192 verified clips is refused.
For each cell: read its 8 shard manifests, refuse unless all are complete, download and verify every tar (md5, by
gpuq.storage) and every WAV (sha256 in the manifest), score, store audioldm-7536/scores/<cell>.json. A cell whose score
file already names the same 192 WAV hashes is skipped, so a rerun or a second attempt scores nothing twice.
Frozen clips, if recovered: audioldm-7536/frozen/<system>__<context>__r0.{tar,json} (json rows: prompt_index, wav,
wav_sha256) are scored as cell frozen__<system>__<context>__r0, same convention (scorer validation, route 1).

Amendment 2, rule 4: all cells that enter one verdict are scored on the same host, and that host must pass the scorer gate.
So a job scores a whole verdict SET in one session and stores it under its host tag (GPUQ job id + attempt):
audioldm-7536/scores/<host>/<cell>.json, plus <host>/_host.json. A new attempt is a new host and scores the set again.
  interim-e1a  pruned2_raw (required), recovered2_raw (if complete)                      -> interim report, no verdict
  E1           pruned2_raw (required), recovered2_raw, pruned2_A r0, recovered2 r0, dense r0, frozen__* (each if complete)
  E2           pruned2_A / recovered2 r1 (required), r2, r0, frozen__* (each if complete)
The gate cells (e0 r0 or frozen__*) are in E1 and E2, so the verdict host validates itself.

  .venv-metrics/bin/python scripts/research/rebuttal_score_job.py --set interim-e1a
"""
from __future__ import annotations

import argparse, hashlib, json, os, platform, sys, tarfile, time

os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "scripts/research")
import rebuttal_gen as RG                                   # stage table, prompts, shard layout (no torch at import)

SCORE_PREFIX = f"{RG.PREFIX}/scores"
FROZEN_PREFIX = f"{RG.PREFIX}/frozen"
FROZEN_CELLS = [f"frozen__{s}__{c}__r0" for s in ("pruned2_A", "recovered2") for c in RG.CTXS]
FROZEN_ENV = {"torch": "2.2.2+cpu", "transformers": "4.30.2", "librosa": "0.11.0", "numpy": "1.26.4"}
CONVENTION = ("one seed-once fused-CLAP call per 192-clip cell, AudioCaps prompt_index 0..191, captions from the xsev "
              "manifest (frozen xsev convention); never shard by shard")


def C(system, ctx, rep):
    return RG.cell_name(system, ctx, rep)


SETS = {   # name -> (required cells, optional cells); optional cells are scored only if complete on the remote
    "interim-e1a": ([C("pruned2_raw", c, 0) for c in RG.CTXS], [C("recovered2_raw", c, 0) for c in RG.CTXS]),
    "E1": ([C("pruned2_raw", c, 0) for c in RG.CTXS],
           [C(s, c, 0) for s in ("recovered2_raw", "pruned2_A", "recovered2", "dense") for c in RG.CTXS] + FROZEN_CELLS),
    "E2": ([C(s, c, 1) for s in ("pruned2_A", "recovered2") for c in RG.CTXS],
           [C(s, c, r) for r in (2, 0) for s in ("pruned2_A", "recovered2") for c in RG.CTXS] + FROZEN_CELLS),
}


def host_tag():
    job = os.environ.get("GPUQ_JOB_ID")
    return f"{job}.a{os.environ.get('GPUQ_ATTEMPT', '1')}" if job else f"local-{platform.node()}"


def score_rel(cell, host):
    return f"{SCORE_PREFIX}/{host}/{cell}.json"


def wav_digest(rows):
    """sha256 over 'prompt_index:wav_sha256' in prompt_index order: names exactly the audio a score file belongs to."""
    rows = sorted(rows, key=lambda r: r["prompt_index"])
    return hashlib.sha256("\n".join(f"{r['prompt_index']}:{r['wav_sha256']}" for r in rows).encode()).hexdigest()


def cell_rows(remote, cell):
    """The 192 manifest rows of a cell, from the shard jsons (or the frozen json), without downloading audio.
    Raises unless every shard is complete: a partial cell is never scored."""
    want = [p["prompt_index"] for p in RG.prompts()]
    if cell.startswith("frozen__"):
        man = remote.get_json(f"{FROZEN_PREFIX}/{cell[len('frozen__'):]}.json")
        if not man:
            raise SystemExit(f"{cell}: no frozen manifest on the remote")
        rows = man["rows"]
    else:
        rows = []
        for k, ps in RG.shards(RG.prompts()):
            idx = [p["prompt_index"] for p in ps]
            if not RG.shard_done(remote, cell, k, idx):
                raise SystemExit(f"{cell} shard {k:02d} is not complete on the remote: a partial cell is never scored")
            rows += remote.get_json(RG.shard_rel(cell, k) + ".json")["rows"]
    if sorted(r["prompt_index"] for r in rows) != want:
        raise SystemExit(f"{cell}: {len(rows)} clips; the scoring unit is the full 192-prompt group")
    return sorted(rows, key=lambda r: r["prompt_index"])


def fetch_audio(remote, cell, dest):
    """Download and unpack the cell's tars into dest, then check every WAV's sha256 against its manifest row."""
    os.makedirs(dest, exist_ok=True)
    tars = ([f"{FROZEN_PREFIX}/{cell[len('frozen__'):]}.tar"] if cell.startswith("frozen__")
            else [RG.shard_rel(cell, k) + ".tar" for k, _ps in RG.shards(RG.prompts())])
    for i, rel in enumerate(tars):
        local = os.path.join(dest, f"_part{i:02d}.tar")
        remote.get(rel, local)                                # gpuq.storage verifies size + md5 of the download
        with tarfile.open(local) as t:
            for m in t.getmembers():
                if not m.isfile() or os.path.basename(m.name) != m.name:
                    raise SystemExit(f"{rel}: unexpected member {m.name!r}")
            t.extractall(dest)
        os.unlink(local)


def host_info():
    info = {"platform": platform.platform(), "python": platform.python_version(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE")}
    try:
        txt = open("/proc/cpuinfo").read()
        info["cpu_model"] = next((l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith("model name")), None)
        flags = next((l.split(":", 1)[1].split() for l in txt.splitlines() if l.startswith("flags")), [])
        info["avx2"], info["avx512f"] = "avx2" in flags, "avx512f" in flags
    except OSError:
        pass
    for k in ("GPUQ_JOB_ID", "GPUQ_ATTEMPT", "GPUQ_PLATFORM", "GPUQ_CODE_SHA"):
        info[k] = os.environ.get(k)
    return info


def check_env():
    import numpy, torch, transformers, librosa
    have = {"torch": torch.__version__, "transformers": transformers.__version__, "librosa": librosa.__version__, "numpy": numpy.__version__}
    if have != FROZEN_ENV:
        raise SystemExit(f"PREFLIGHT FAIL: scorer environment {have} is not the frozen one {FROZEN_ENV}")
    return {**have, "torch_threads": torch.get_num_threads()}


def score_cells(cells, remote, scratch, host, log=print, score_fn=None, env=None):
    """score_fn(groups, out_path, extra) is r2_verdict.score_groups in the job; tests inject a stub."""
    if score_fn is None:
        import r2_verdict as V
        score_fn, env = V.score_groups, check_env()
    caption = {p["prompt_index"]: p["caption"] for p in RG.prompts()}
    done = []
    for cell in cells:
        rows = cell_rows(remote, cell)
        dig = wav_digest(rows)
        old = remote.get_json(score_rel(cell, host))
        if old and old.get("wav_digest") == dig and old.get("results", [{}])[0].get("n") == 192:
            log(f"skip {cell}: already scored on this host for these 192 WAVs ({dig[:12]})", flush=True)
            done.append(cell)
            continue
        dest = os.path.join(scratch, "score", cell)
        fetch_audio(remote, cell, dest)
        for r in rows:
            if RG.sha256(os.path.join(dest, r["wav"])) != r["wav_sha256"]:
                raise SystemExit(f"{cell}: sha256 mismatch for {r['wav']}")
        items = [{"caption": caption[r["prompt_index"]], "wav": os.path.join(dest, r["wav"]), "prompt_index": r["prompt_index"]} for r in rows]
        gin = hashlib.sha256(json.dumps([[it["prompt_index"], it["caption"], r["wav_sha256"]] for it, r in zip(items, rows)]).encode()).hexdigest()
        out = os.path.join(scratch, f"{cell}.score.json")
        t0 = time.time()
        score_fn([{"name": cell, "items": items, "reps": 1}], out,
                       {"cell": cell, "wav_digest": dig, "wav_sha256": [r["wav_sha256"] for r in rows], "items_sha256": gin,
                        "convention": CONVENTION, "env": env, "host": host_info(), "host_tag": host})
        d = json.load(open(out)); d["score_seconds"] = round(time.time() - t0, 1); json.dump(d, open(out, "w"), indent=1)
        remote.put(out, score_rel(cell, host))
        log(f"stored {score_rel(cell, host)} matched_mean {d['results'][0]['matched_mean']:.6f} ({d['score_seconds']} s)", flush=True)
        for f in os.listdir(dest):
            os.unlink(os.path.join(dest, f))
        done.append(cell)
    return done


def complete(remote, cell):
    try:
        cell_rows(remote, cell); return True
    except SystemExit:
        return False


def run_set(name, remote, scratch, host, log=print, score_fn=None, env=None):
    req, opt = SETS[name]
    missing = [c for c in req if not complete(remote, c)]
    if missing:
        raise SystemExit(f"set {name}: required cells not complete on the remote: {missing}")
    cells = req + [c for c in opt if complete(remote, c)]
    log(f"set {name} on host {host}: {len(cells)} cells: {', '.join(cells)}", flush=True)
    done = score_cells(cells, remote, scratch, host, log=log, score_fn=score_fn, env=env)
    rec = {"host": host, "set": name, "cells": done, "host_info": host_info(), "env": env if env else None,
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    remote.put_json(rec, f"{SCORE_PREFIX}/{host}/_host.json")
    remote.put_json(rec, f"{SCORE_PREFIX}/_hosts/{host}.json")          # flat index: lets the workstation list the hosts
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--scratch", default=os.environ.get("GPUQ_SCRATCH", "artifacts/rebuttal_7536/scratch"))
    a = ap.parse_args()
    from gpuq.storage import Remote
    remote = Remote.from_env()
    os.makedirs(a.scratch, exist_ok=True)
    done = run_set(a.set, remote, a.scratch, host_tag())
    print("SCORING COMPLETE on host", host_tag(), ":", ", ".join(done), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
