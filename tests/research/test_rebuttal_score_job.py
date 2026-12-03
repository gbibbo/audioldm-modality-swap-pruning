#!/usr/bin/env python3
"""REBUTTAL-7536 scoring-job tests (CPU, no torch, no CLAP): full-cell refusal, one 192-item call per cell in prompt_index
order, per-WAV sha256 check, idempotent rerun. The real scorer is replaced by a stub that records its calls."""
import json, os, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts/research"))
for cand in (os.environ.get("GPUQ_PATH"), REPO.parent / "gpuq-personal", REPO.parent / "gpuq"):
    if cand and os.path.isdir(os.path.join(str(cand), "gpuq")):
        sys.path.insert(0, str(cand)); break
import rebuttal_gen as RG
import rebuttal_score_job as SJ
from gpuq.storage import LocalRemote

R = []


def check(name, ok):
    R.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name)


def gen_stub(s, c, r, ps):
    files, rows = [], []
    for p in ps:
        f = Path(tempfile.gettempdir()) / f"{s}_{c}_p{p['prompt_index']}_r{r}.wav"; f.write_bytes(f"{s}{c}{r}{p['ytid']}".encode())
        files.append(str(f)); rows.append({"prompt_index": p["prompt_index"], "wav": f.name, "wav_sha256": RG.sha256(f)})
    return rows, files, {"stub": True}


class Scorer:
    def __init__(self): self.calls = []
    def __call__(self, groups, out, extra):
        g = groups[0]; self.calls.append((len(groups), g["name"], [it["prompt_index"] for it in g["items"]]))
        json.dump({"results": [{"name": g["name"], "n": len(g["items"]), "cosines": [0.1] * len(g["items"]), "matched_mean": 0.1,
                                "prompt_index": [it["prompt_index"] for it in g["items"]]}], **extra}, open(out, "w"))


def main():
    env = {"torch": "stub"}
    with tempfile.TemporaryDirectory() as d:
        rem = LocalRemote(os.path.join(d, "remote")); scratch = os.path.join(d, "scratch"); os.makedirs(scratch)
        cells = [RG.cell_name(*c) for c in RG.STAGES["e1a"]]
        RG.run_stage("e1a", rem, gen_stub, scratch, log=lambda *a, **k: None)
        sc = Scorer(); SJ.score_cells(cells, rem, scratch, "h1", log=lambda *a, **k: None, score_fn=sc, env=env)
        check("one call per cell, one group of 192 per call", [(n, len(o)) for n, _c, o in sc.calls] == [(1, 192), (1, 192)])
        check("items in prompt_index order 0..191", all(o == list(range(192)) for _n, _c, o in sc.calls))
        stored = rem.get_json(SJ.score_rel(cells[0], "h1"))
        check("score file stored with the 192 WAV hashes it belongs to", stored and stored["wav_digest"] and len(stored["wav_sha256"]) == 192)
        again = Scorer(); SJ.score_cells(cells, rem, scratch, "h1", log=lambda *a, **k: None, score_fn=again, env=env)
        check("a rerun scores nothing", again.calls == [])
        # a missing shard: the cell is refused, nothing is scored
        rem.delete(RG.shard_rel(cells[1], 5) + ".json"); rem.delete(SJ.score_rel(cells[1], "h1"))
        part = Scorer()
        try:
            SJ.score_cells([cells[1]], rem, scratch, "h1", log=lambda *a, **k: None, score_fn=part, env=env); refused = False
        except SystemExit:
            refused = True
        check("a cell with a missing shard is refused (never scored shard by shard)", refused and part.calls == [])
        # regenerate the shard with different audio under the same manifest name -> the tampered WAV fails its sha256
        RG.run_stage("e1a", rem, gen_stub, scratch, log=lambda *a, **k: None)
        man = rem.get_json(RG.shard_rel(cells[1], 5) + ".json"); man["rows"][0]["wav_sha256"] = "0" * 64
        rem.put_json(man, RG.shard_rel(cells[1], 5) + ".json")
        bad = Scorer()
        try:
            SJ.score_cells([cells[1]], rem, scratch, "h1", log=lambda *a, **k: None, score_fn=bad, env=env); caught = False
        except SystemExit:
            caught = True
        check("a WAV whose sha256 differs from its manifest stops the job before scoring", caught and bad.calls == [])
        other = Scorer(); SJ.score_cells([cells[0]], rem, scratch, "h2", log=lambda *a, **k: None, score_fn=other, env=env)
        check("another host scores the cell again (no reuse across hosts)", len(other.calls) == 1)
        rem.delete(RG.shard_rel(cells[1], 5) + ".json"); RG.run_stage("e1a", rem, gen_stub, scratch, log=lambda *a, **k: None)  # repair
        st = Scorer(); done = SJ.run_set("interim-e1a", rem, scratch, "h3", log=lambda *a, **k: None, score_fn=st, env=env)
        check("a set scores its complete required cells and skips incomplete optional ones",
              done == cells and rem.get_json(f"{SJ.SCORE_PREFIX}/h3/_host.json")["cells"] == cells)
        try:
            SJ.run_set("E2", rem, scratch, "h4", log=lambda *a, **k: None, score_fn=Scorer(), env=env); stopped = False
        except SystemExit:
            stopped = True
        check("a set whose required cells are missing is refused", stopped)
        check("the frozen route lists the four EMA r0 cells", SJ.FROZEN_CELLS == ["frozen__pruned2_A__ac_short__r0", "frozen__pruned2_A__ac_native__r0",
                                                                                "frozen__recovered2__ac_short__r0", "frozen__recovered2__ac_native__r0"])
    ok = all(R); print("RESULT:", "PASS" if ok else "FAIL", f"{sum(R)}/{len(R)}"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
