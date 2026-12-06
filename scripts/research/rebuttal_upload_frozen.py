#!/usr/bin/env python3
"""REBUTTAL-7536: put the recovered frozen r0 clips on the GPUQ remote for route 1 of the scorer gate.

Source: Gabriel's Lightning Studio, 2026-12-06 (ledger REBUTTAL-7536-FROZEN-RECOVERED). The tar he built there holds
_score_tmp/*.json, the generation manifests and the 4 x 192 r0 WAVs of pruned2_A and recovered2 (ac_short, ac_native).
This script reads the unpacked copy, checks every WAV against its generation-manifest sha256 and the 192 prompt indices,
then stores per cell (the layout rebuttal_score_job.py reads):
  erclm:gpuq-test/audioldm-7536/frozen/<system>__<context>__r0.tar   (flat WAVs)
  erclm:gpuq-test/audioldm-7536/frozen/<system>__<context>__r0.json  (rows: prompt_index, ytid, wav, wav_sha256; written last)
A cell whose json already exists on the remote is skipped. No audio is scored here.
  python scripts/research/rebuttal_upload_frozen.py artifacts/icassp_gate0/frozen_drop/x
"""
import hashlib, json, os, subprocess, sys, tarfile

SRC = sys.argv[1] if len(sys.argv) > 1 else "artifacts/icassp_gate0/frozen_drop/x"
DST = "erclm:gpuq-test/audioldm-7536/frozen"
OUT = os.path.join(os.path.dirname(SRC.rstrip("/")), "upload")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rclone(*a):
    return subprocess.run(["rclone", *a], check=True, capture_output=True, text=True).stdout


os.makedirs(OUT, exist_ok=True)
have = set(rclone("lsf", DST).split()) if subprocess.run(["rclone", "lsf", DST], capture_output=True).returncode == 0 else set()
for system in ("pruned2_A", "recovered2"):
    for ctx in ("ac_short", "ac_native"):
        cell = f"{system}__{ctx}__r0"
        if f"{cell}.json" in have:
            print("skip (already on the remote)", cell); continue
        man_p = f"{SRC}/manifests/gen_manifest_{system}_{ctx}.json"
        man = json.load(open(man_p))
        rows = sorted(man["rows"], key=lambda r: r["prompt_index"])
        if [r["prompt_index"] for r in rows] != list(range(192)) or {r["replicate_index"] for r in rows} != {0}:
            raise SystemExit(f"{cell}: manifest is not the 192-prompt r0 cell")
        files = []
        for r in rows:
            w = f"{SRC}/wavs/{system}__{ctx}/{os.path.basename(r['wav'])}"
            if sha(w) != r["wav_sha256"]:
                raise SystemExit(f"{cell}: sha256 mismatch for {r['wav']}")
            files.append(w)
        tar = f"{OUT}/{cell}.tar"
        with tarfile.open(tar, "w") as t:
            for w in files:
                t.add(w, arcname=os.path.basename(w))
        out_rows = [{"prompt_index": r["prompt_index"], "ytid": r.get("ytid"), "wav": os.path.basename(r["wav"]), "wav_sha256": r["wav_sha256"]}
                    for r in rows]
        meta = {"cell": f"frozen__{cell}", "rows": out_rows, "source": "Lightning Studio gabriel-allgd-deploy-model-devbox, "
                "/teamspace/jobs/reversal-xsev-gen-1 (frozen r0), recovered 2026-12-06",
                "gen_manifest_sha256": sha(man_p), "tar_sha256": sha(tar), "n": len(out_rows)}
        jp = f"{OUT}/{cell}.json"
        json.dump(meta, open(jp, "w"), indent=1)
        rclone("copyto", tar, f"{DST}/{cell}.tar")          # tar first, json last (the json marks completion)
        rclone("copyto", jp, f"{DST}/{cell}.json")
        print("uploaded", cell, len(out_rows), "clips, tar sha256", meta["tar_sha256"][:12])
print(rclone("lsl", DST))
