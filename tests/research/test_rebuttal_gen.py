#!/usr/bin/env python3
"""REBUTTAL-7536 adapter tests (CPU, no torch, no checkpoints): plan sizes, deterministic shards, seeds, resume, corruption."""
import json, os, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts/research"))
for cand in (os.environ.get("GPUQ_PATH"), REPO.parent / "gpuq-personal", REPO.parent / "gpuq"):
    if cand and os.path.isdir(os.path.join(str(cand), "gpuq")):
        sys.path.insert(0, str(cand)); break
import rebuttal_gen as RG
from research_pruning.manifest_validator import derive_paired_seed
from gpuq.storage import LocalRemote

R = []


def check(name, ok):
    R.append((name, bool(ok))); print(("PASS " if ok else "FAIL ") + name)


class Stub:
    def __init__(self, die_after=None): self.n, self.die = 0, die_after
    def __call__(self, s, c, r, ps):
        if self.die is not None and self.n >= self.die: raise KeyboardInterrupt
        self.n += 1; files, rows = [], []
        for p in ps:
            f = Path(tempfile.gettempdir()) / f"{s}_{c}_p{p['prompt_index']}_r{r}.wav"; f.write_bytes(f"{s}{c}{r}{p['ytid']}".encode())
            files.append(str(f)); rows.append({"prompt_index": p["prompt_index"]})
        return rows, files, {"stub": True}


def main():
    clips = {st: sum(len(ps) for _c in RG.STAGES[st] for _k, ps in RG.shards(RG.prompts())) for st in RG.STAGES}
    check("plan sizes e1a 384, e1b 384, e2r1 768, e2r2 768, e0 768 (A, recovered), e0d 384 (dense)",
          clips == {"e1a": 384, "e1b": 384, "e2r1": 768, "e2r2": 768, "e0": 768, "e0d": 384})
    check("e0 runs pruned2_A and recovered2 before dense", [c[0] for c in RG.STAGES["e0"]] == ["pruned2_A"] * 2 + ["recovered2"] * 2
          and {c[0] for c in RG.STAGES["e0d"]} == {"dense"})
    check("E2 is 1536 new clips, E1 768", clips["e2r1"] + clips["e2r2"] == 1536 and clips["e1a"] + clips["e1b"] == 768)
    check("shards are deterministic and cover 0..191 once",
          [i for _k, ps in RG.shards(RG.prompts()) for i in [p["prompt_index"] for p in ps]] == list(range(192)))
    s = {r: derive_paired_seed("RECOVERY-CROSS-SEVERITY-REP-1|GENERATION|2026-08-30", "-DmjkgWa-rw", r) for r in range(3)}
    check("replicates 0,1,2 give three different seeds", len(set(s.values())) == 3)
    with tempfile.TemporaryDirectory() as d:
        rem = LocalRemote(d); st = Stub(die_after=5)
        try:
            RG.run_stage("e1a", rem, st, d)
        except KeyboardInterrupt:
            pass
        check("interrupted after 5 shards leaves 5 completed shards", sum(1 for _ in Path(d).rglob("*.json")) == 5)
        again = Stub(); n, skipped = RG.run_stage("e1a", rem, again, d)
        check("resume regenerates only the missing 11 of 16 shards", (n, skipped, again.n) == (16, 5, 11))
        third = Stub(); RG.run_stage("e1a", rem, third, d); check("a finished stage regenerates nothing", third.n == 0)
        tar = next(Path(d).rglob("pruned2_raw__ac_short__r0/shard_03.tar")); tar.write_bytes(b"corrupt")
        fix = Stub(); RG.run_stage("e1a", rem, fix, d); check("a corrupted tar is detected and only that shard is redone", fix.n == 1)
        js = json.loads(next(Path(d).rglob("pruned2_raw__ac_short__r0/shard_03.json")).read_text()); js["rows"] = js["rows"][:-1]
        next(Path(d).rglob("pruned2_raw__ac_short__r0/shard_03.json")).write_text(json.dumps(js))
        bad = Stub(); RG.run_stage("e1a", rem, bad, d); check("a short manifest is not accepted as complete", bad.n == 1)
    # Amendment 2: two backends on one remote, opposite directions, first complete copy wins, backend recorded
    with tempfile.TemporaryDirectory() as d:
        rem = LocalRemote(d); os.environ["REBUTTAL_BACKEND"] = "gpuq-personal/kaggle"
        fwd = Stub(die_after=6)
        try:
            RG.run_stage("e1a", rem, fwd, d, log=lambda *a, **k: None)
        except KeyboardInterrupt:
            pass
        os.environ["REBUTTAL_BACKEND"] = "gpuq-personal/colab"
        rev = Stub(); n, sk = RG.run_stage("e1a", rem, rev, d, log=lambda *a, **k: None, reverse=True)
        check("reverse backend finishes the 10 shards the forward one left, skips its 6", (n, sk, rev.n) == (16, 6, 10))
        b0 = rem.get_json(RG.shard_rel("pruned2_raw__ac_short__r0", 0) + ".json")["backend"]["queue"]
        b15 = rem.get_json(RG.shard_rel("pruned2_raw__ac_native__r0", 7) + ".json")["backend"]["queue"]
        check("each shard manifest names the backend that made it", (b0, b15) == ("gpuq-personal/kaggle", "gpuq-personal/colab"))
    with tempfile.TemporaryDirectory() as d:
        rem = LocalRemote(d)
        class Racer(Stub):
            def __call__(self, s, c, r, ps):
                out = super().__call__(s, c, r, ps)
                if self.n == 1:                                   # the other backend stores this very shard first
                    od = Path(d) / "other"; od.mkdir(exist_ok=True); files = []
                    for p in ps:
                        f = od / f"o_{p['prompt_index']}.wav"; f.write_bytes(b"other backend"); files.append(str(f))
                    RG.store_shard(rem, RG.cell_name(s, c, r), 0, [{"prompt_index": p["prompt_index"]} for p in ps], files, {"other": True}, d)
                return out
        RG.STAGES["_t"] = [("pruned2_raw", "ac_short", 0)]
        RG.run_stage("_t", rem, Racer(), d, log=lambda *a, **k: None)
        check("a shard completed elsewhere during generation is not overwritten", rem.get_json(RG.shard_rel("pruned2_raw__ac_short__r0", 0) + ".json")["provenance"] == {"other": True})
        del RG.STAGES["_t"]
    ok = all(v for _n, v in R); print("RESULT:", "PASS" if ok else "FAIL", f"{sum(v for _n, v in R)}/{len(R)}"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
