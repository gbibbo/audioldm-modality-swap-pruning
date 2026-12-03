#!/usr/bin/env python3
"""REBUTTAL-7536 estimand tests on synthetic scores with known truth (CPU)."""
import os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; os.chdir(REPO); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts/research"))
import numpy as np, rebuttal_verdict as RV
R = []
def check(n, ok): R.append(ok); print(("PASS " if ok else "FAIL ") + n)

def main():
    rng = np.random.default_rng(0); n = 192
    d3, d10 = "3.84", "10.24"; base = {d3: .015, d10: .055}; gain = {d3: .085, d10: .244}
    u = rng.normal(0, .08, n); mk = lambda d, off, s=0.04: base[d] + off + u + rng.normal(0, s, n)
    PA = {d: mk(d, 0) for d in (d3, d10)}; P = {d: PA[d] - .01 + rng.normal(0, .004, n) for d in (d3, d10)}
    Re = {d: PA[d] + gain[d] + rng.normal(0, .02, n) for d in (d3, d10)}; Rr = {d: Re[d] - .005 + rng.normal(0, .004, n) for d in (d3, d10)}
    D = {d: PA[d] + gain[d] + .05 + rng.normal(0, .02, n) for d in (d3, d10)}
    o = RV.verdict_e1(P, Rr, Re, PA, None, D)
    j0, jr = o["J"]["R_emaRec_vs_prunedA(original)"], o["J"]["R_emaRec_vs_rawPruned"]
    check("J original recovers the simulated 0.159", abs(j0["point"] - (gain[d10] - gain[d3])) < .01 and j0["lo"] > 0)
    check("J with the raw baseline is J_original minus the duration difference of the pruned offset",
          abs(jr["point"] - j0["point"] - o["vs_original"]["J_rawPrunedBaseline_minus_J_original"]["point"]) < 1e-9)
    check("pruned offset recovered (-0.01)", abs(o["offsets"]["rawPruned_minus_prunedA"][d10]["point"] + .01) < .002)
    check("labels never call a non-significant difference equivalent", o["offsets"]["rawRec_minus_emaRec"][d3]["label"] in ("NEGATIVE (95% CI < 0)", "WITHIN +-SESOI", "UNRESOLVED (no equivalence claim)"))
    check("no B' result -> no B' key", "R_emaRec_vs_prunedB" not in o["R"])
    e = {d: [PA[d] + rng.normal(0, .03, n) for _ in range(3)] for d in (d3, d10)}
    r = {d: [e[d][k] + gain[d] + rng.normal(0, .03, n) for k in range(3)] for d in (d3, d10)}
    v = RV.verdict_e2(e, r)
    check("E2 pooled J near truth, CI above 0", abs(v["pooled_3_replicates"]["J"]["point"] - .159) < .015 and v["pooled_3_replicates"]["J"]["lo"] > 0)
    w = v["variability"]["recovered__10.24"]["sd_within_prompt"]
    check("within-prompt seed SD recovered (0.0424)", abs(w - (.03**2 + .03**2) ** .5) < .01)
    check("between-prompt SD is corrected for the 3-seed averaging", v["variability"]["recovered__10.24"]["sd_between_prompts_corrected"] < v["variability"]["recovered__10.24"]["sd_between_prompts_of_mean"])
    check("three seeds reported separately", set(v["per_seed"]) == {"r0", "r1", "r2"})
    print("RESULT:", "PASS" if all(R) else "FAIL", f"{sum(R)}/{len(R)}"); return 0 if all(R) else 1
if __name__ == "__main__": sys.exit(main())
