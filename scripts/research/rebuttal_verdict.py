#!/usr/bin/env python3
"""REBUTTAL-7536 collection, CPU scoring and estimands. Protocols: docs/rebuttal_7536_e1_raw_baseline.md (E1),
docs/rebuttal_7536_e2_seed_robustness.md (E2). Never edits a frozen result; writes configs/research/rebuttal_7536_*.json.

  --collect <cell ...>   download the finished shards of these cells from the GPUQ remote and verify every sha256
  --score <cell ...>     one seed-once 192-clip fused-CLAP call per cell (frozen convention, r2_verdict.score_groups)
  --verdict E1|E2        estimands on the paired per-prompt scores, bootstrap over prompts
Per-prompt scores of the frozen replicate 0 come from the Lightning outputs (r2_verdict.FROZEN_OUT, D192_OUT) or,
if those are lost, from the regenerated r0 cells scored here (stage e0).
"""
import argparse, json, os, re, sys, tarfile
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "scripts/research")
import numpy as np
import rebuttal_gen as RG
import r2_verdict as V

NS = "REBUTTAL-7536|BOOTSTRAP|2026-12-03"
ROOT = "artifacts/rebuttal_7536"
SCORES = f"{ROOT}/scores"
SESOI = V.SESOI
CTX = {"3.84": "ac_short", "10.24": "ac_native"}


def cell_dir(cell): return f"{ROOT}/wav/{cell}"


def collect(cells):
    from gpuq.storage import Remote
    remote = Remote.open(os.environ.get("GPUQ_REMOTE", "erclm:gpuq-test"), config=os.environ.get("RCLONE_CONFIG"))
    for cell in cells:
        os.makedirs(cell_dir(cell), exist_ok=True); rows = []
        for k, ps in RG.shards(RG.prompts()):
            rel = RG.shard_rel(cell, k)
            if not RG.shard_done(remote, cell, k, [p["prompt_index"] for p in ps]):
                raise SystemExit(f"{cell} shard {k} is not complete on the remote")
            man = remote.get_json(rel + ".json"); tar = f"{ROOT}/tmp.tar"; remote.get(rel + ".tar", tar)
            with tarfile.open(tar) as t: t.extractall(cell_dir(cell))
            os.unlink(tar); rows += man["rows"]
        for r in rows:
            if RG.sha256(f"{cell_dir(cell)}/{r['wav']}") != r["wav_sha256"]:
                raise SystemExit(f"sha256 mismatch {r['wav']}")
        json.dump({"cell": cell, "rows": rows}, open(f"{cell_dir(cell)}/manifest.json", "w"), indent=1)
        print(cell, len(rows), "clips verified")


def score(cells):
    os.makedirs(SCORES, exist_ok=True)
    for cell in cells:
        rows = {r["prompt_index"]: r for r in json.load(open(f"{cell_dir(cell)}/manifest.json"))["rows"]}
        ps = RG.prompts()
        if len(rows) != 192: raise SystemExit(f"{cell}: {len(rows)} clips, the frozen scoring unit is 192")
        items = [{"caption": p["caption"], "wav": f"{cell_dir(cell)}/{rows[p['prompt_index']]['wav']}", "prompt_index": p["prompt_index"]} for p in ps]
        V.score_groups([{"name": cell, "items": items, "reps": 1}], f"{SCORES}/{cell}.json", {"cell": cell})


def vec(cell):
    """per-prompt cosines of a new cell in prompt_index order."""
    r = json.load(open(f"{SCORES}/{cell}.json"))["results"][0]
    if r["prompt_index"] != [p["prompt_index"] for p in RG.prompts()]: raise SystemExit(f"{cell}: order")
    return np.asarray(r["cosines"], float)


def frozen(system, ctx):
    """replicate 0 of an EMA system: the frozen Lightning score if present, else the regenerated r0 cell (stage e0)."""
    if os.path.exists(V.FROZEN_OUT) and system != "dense":
        return np.asarray(V.frozen_pp(f"{system}__{ctx}"), float)
    if system == "dense" and os.path.exists(V.D192_OUT):
        return np.asarray(V.frozen_pp(f"dense__{ctx}"), float)
    return vec(RG.cell_name(system, ctx, 0))


def src(system):
    return "frozen Lightning scores" if (os.path.exists(V.FROZEN_OUT) if system != "dense" else os.path.exists(V.D192_OUT)) else "regenerated r0 (stage e0)"


def label(c):
    if c["hi"] < 0: return "NEGATIVE (95% CI < 0)"
    if c["lo"] > 0: return "POSITIVE (95% CI > 0)"
    return "WITHIN +-SESOI" if -SESOI < c["lo"] and c["hi"] < SESOI else "UNRESOLVED (no equivalence claim)"


def ratio_ci(boot, num, den): return {**boot.ratio(num, den), "note": "ratio of means, dense gap may be small; read with the absolute scores"}


def verdict_e1(P, Rr, Re, PA, PB, D):
    """All inputs {duration: per-prompt vector of 192}. P raw pruned, Rr raw recovered, Re EMA recovered, PA/PB EMA
    pruned reconstructions, D dense EMA. Pure function, tested on synthetic data."""
    n = len(P["3.84"]); B = V.Boot(NS + "|E1", n); ci = lambda v: {**B.ci(v), "label": None}
    out = {"levels": {}, "R": {}, "J": {}, "offsets": {}, "rho": {}, "vs_original": {}}
    for d in CTX:
        out["levels"][d] = {k: float(np.mean(x[d])) for k, x in
                            dict(pruned_raw=P, recovered_raw=Rr, recovered_ema=Re, pruned_A_ema=PA, pruned_B_ema=PB, dense_ema=D).items() if x}
    R = {"R_emaRec_vs_rawPruned": (Re, P), "R_rawRec_vs_rawPruned": (Rr, P), "R_emaRec_vs_prunedA(original)": (Re, PA), "R_emaRec_vs_prunedB": (Re, PB)}
    pp = {}
    for name, (a, b) in R.items():
        if not a or not b: continue
        out["R"][name] = {d: ci(a[d] - b[d]) for d in CTX}
        pp[name] = (a["10.24"] - b["10.24"]) - (a["3.84"] - b["3.84"])
        out["J"][name] = ci(pp[name])
    off = {"rawPruned_minus_prunedA": (P, PA), "rawPruned_minus_prunedB": (P, PB), "rawRec_minus_emaRec": (Rr, Re)}
    for name, (a, b) in off.items():
        if not a or not b: continue
        out["offsets"][name] = {**{d: ci(a[d] - b[d]) for d in CTX}, "delta_10.24_minus_3.84": ci((a["10.24"] - b["10.24"]) - (a["3.84"] - b["3.84"]))}
    # change of J when the original EMA pruned baseline is replaced by the released raw pruned weights, same recovered model
    if PA and "R_emaRec_vs_rawPruned" in pp:
        out["vs_original"]["J_rawPrunedBaseline_minus_J_original"] = ci(pp["R_emaRec_vs_rawPruned"] - pp["R_emaRec_vs_prunedA(original)"])
    if D:
        out["rho"] = {d: {"original_A": ratio_ci(B, Re[d] - PA[d], D[d] - PA[d]) if PA else None,
                          "rawPruned_emaRec": ratio_ci(B, Re[d] - P[d], D[d] - P[d])} for d in CTX}
    def mark(x):
        if isinstance(x, dict):
            if "lo" in x and "label" in x: x["label"] = label(x)
            for v in x.values(): mark(v)
    mark(out)
    return out


def verdict_e2(PA, Re):
    """PA, Re: {duration: [r0, r1, r2] per-prompt vectors (192,)}. Pure function, tested on synthetic data."""
    n = len(PA["3.84"][0]); B = V.Boot(NS + "|E2", n)
    d3, d10 = "3.84", "10.24"
    diff = {d: [np.asarray(Re[d][r]) - np.asarray(PA[d][r]) for r in range(3)] for d in CTX}          # (3, n)
    J = [diff[d10][r] - diff[d3][r] for r in range(3)]
    out = {"per_seed": {f"r{r}": {"R_3.84": B.ci(diff[d3][r]), "R_10.24": B.ci(diff[d10][r]), "J": B.ci(J[r])} for r in range(3)}}
    pooled = {d: np.mean(diff[d], 0) for d in CTX}
    out["pooled_3_replicates"] = {"R_3.84": B.ci(pooled[d3]), "R_10.24": B.ci(pooled[d10]), "J": B.ci(pooled[d10] - pooled[d3])}
    out["new_replicates_only"] = {"R_3.84": B.ci(np.mean(diff[d3][1:], 0)), "R_10.24": B.ci(np.mean(diff[d10][1:], 0)), "J": B.ci(np.mean(J[1:], 0))}
    out["J_new_minus_J_r0"] = B.ci(np.mean(J[1:], 0) - J[0])
    within = {}
    for name, X in (("pruned_A", PA), ("recovered", Re)):
        for d in CTX:
            M = np.stack(X[d], 1)                                      # (n, 3)
            vw = float(np.mean(np.var(M, axis=1, ddof=1)))             # seed variance inside a prompt, unbiased
            vt = float(np.var(np.mean(M, axis=1), ddof=1))             # variance of the 3-seed prompt means
            within[f"{name}__{d}"] = {"sd_within_prompt": vw ** 0.5, "sd_between_prompts_of_mean": vt ** 0.5,
                                      "sd_between_prompts_corrected": max(0.0, vt - vw / 3) ** 0.5}
    out["variability"] = within
    JM = np.stack(J, 1)                                                # (n, 3) per-prompt J by seed
    out["variability"]["J_per_prompt_sd_within_seed_replicates"] = float(np.mean(np.std(JM, axis=1, ddof=1)))
    for k, v in (("J_r0", J[0]), ("R_3.84_r0", diff[d3][0]), ("R_10.24_r0", diff[d10][0])):
        out["r0_" + k] = B.ci(v)
    Js = [out["per_seed"][f"r{r}"]["J"] for r in range(3)]
    out["J_by_seed_signs"] = {"point": [j["point"] for j in Js], "all_lo95_gt_0": all(j["lo"] > 0 for j in Js),
                              "any_seed_contradicts_sign": any(j["point"] <= 0 for j in Js)}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--collect", nargs="*"); ap.add_argument("--score", nargs="*"); ap.add_argument("--verdict")
    a = ap.parse_args()
    if a.collect: collect(a.collect)
    if a.score: score(a.score)
    if a.verdict:
        e1_out, e2_out = None, None
        meta = {"frozen_r0_source": {s: src(s) for s in ("pruned2_A", "recovered2", "dense")}, "namespace": NS, "B": V.B, "unit": "prompt (192, AudioCaps)",
                "SESOI": SESOI, "class": "pre-specified rebuttal follow-up; cannot change any frozen verdict"}
        if a.verdict == "E1":
            P = {d: vec(RG.cell_name("pruned2_raw", c, 0)) for d, c in CTX.items()}
            Rr = {d: vec(RG.cell_name("recovered2_raw", c, 0)) for d, c in CTX.items()} if os.path.exists(f"{SCORES}/{RG.cell_name('recovered2_raw', 'ac_native', 0)}.json") else None
            g = lambda s: {d: frozen(s, c) for d, c in CTX.items()}
            def safe(s):
                try: return g(s)
                except (SystemExit, FileNotFoundError, KeyError): return None
            e1_out = verdict_e1(P, Rr, g("recovered2"), g("pruned2_A"), safe("pruned2_B"), safe("dense"))
            out = {"artifact": "rebuttal_7536_e1", **meta, "protocol": "docs/rebuttal_7536_e1_raw_baseline.md", **e1_out}
        else:
            g = lambda s, c: [frozen(s, c), vec(RG.cell_name(s, c, 1)), vec(RG.cell_name(s, c, 2))]
            e2_out = verdict_e2({d: g("pruned2_A", c) for d, c in CTX.items()}, {d: g("recovered2", c) for d, c in CTX.items()})
            out = {"artifact": "rebuttal_7536_e2", **meta, "protocol": "docs/rebuttal_7536_e2_seed_robustness.md", **e2_out}
        path = f"configs/research/rebuttal_7536_{a.verdict.lower()}_result.json"; json.dump(out, open(path, "w"), indent=1); print("wrote", path)


if __name__ == "__main__":
    main()
