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
    check("without B' per-prompt scores the B' offset is a committed-mean point with a pending interval",
          o["offsets"]["rawPruned_minus_prunedB"][d3]["lo"] is None and o["offsets"]["rawPruned_minus_prunedB"][d3]["label"] == "pending")
    nd = RV.verdict_e1(P, Rr, Re, PA, None, None); cmd = RV.committed_means()
    want = float(np.mean(Re[d10] - PA[d10])) / (cmd[("dense", d10)] - float(np.mean(PA[d10])))
    check("amendment 1: no dense per-prompt scores -> rho from the committed dense mean, interval pending",
          abs(nd["rho"][d10]["original_A"]["point"] - want) < 1e-12 and nd["rho"][d10]["original_A"]["lo"] is None
          and nd["rho"][d3]["rawPruned_emaRec"]["label"] == "pending")
    check("with dense per-prompt scores rho has a real interval", o["rho"][d10]["original_A"]["lo"] is not None)
    # ---- Addition A scorer validation and the interim e1a report, on synthetic score files
    import json, tempfile
    cm = RV.committed_means(); order = [p["prompt_index"] for p in RV.RG.prompts()]
    def write(cell, vals):
        json.dump({"results": [{"name": cell, "n": len(vals), "cosines": list(map(float, vals)), "prompt_index": order}],
                   "env": {"torch": "2.2.2+cpu", "transformers": "4.30.2", "librosa": "0.11.0", "numpy": "1.26.4"}},
                  open(f"{RV.SCORES}/{cell}.json", "w"))
    def around(mean, shift=0.0):
        x = rng.normal(0, .05, n); return x - x.mean() + mean + shift
    saved = RV.SCORES, RV.VALIDATION
    with tempfile.TemporaryDirectory() as d:
        RV.SCORES, RV.VALIDATION, RV.HOST = d, f"{d}/validation.json", "hostA"
        check("no validation file -> verdict refused (validated() is False)", RV.validated() is False)
        write("pruned2_A__ac_short__r0", around(cm[("pruned2_A", "3.84")]))
        write("recovered2__ac_short__r0", around(cm[("recovered2", "3.84")]))
        check("two of four e0 cells -> PENDING", RV.validate_scorer()["status"] == "PENDING")
        write("pruned2_A__ac_native__r0", around(cm[("pruned2_A", "10.24")], 5e-5))
        write("recovered2__ac_native__r0", around(cm[("recovered2", "10.24")]))
        check("four e0 means within 1e-4 -> PASS (route 2)", RV.validate_scorer()["status"] == "PASS")
        write("pruned2_A__ac_native__r0", around(cm[("pruned2_A", "10.24")], 2e-4))
        v2 = RV.validate_scorer()
        check("one e0 mean off by 2e-4 -> FAIL, never PASS", v2["status"] == "FAIL" and v2["route2_e0_group_means"]["state"] == "FAIL")
        check("route 1 needs the delivered frozen scores with the committed sha256", v2["route1_frozen_clips"]["frozen_out_delivered_and_sha256_matches"] is False)
        Pn = {d3: around(.010), d10: around(.040)}
        it = RV.interim_e1(Pn, None, validated=False)
        jp = (cm[("recovered2", d10)] - .040) - (cm[("recovered2", d3)] - .010)
        check("interim J_rawP point = committed recovered means minus raw pruned means", abs(it["J"]["R_emaRec_vs_rawPruned"]["point"] - jp) < 1e-9)
        check("interim intervals are pending and n = 192", it["J"]["R_emaRec_vs_rawPruned"]["lo"] is None and it["J"]["R_emaRec_vs_rawPruned"]["n"] == 192)
        check("interim committed J_A equals xsev_result J point", abs(it["J"]["R_emaRec_vs_prunedA(original)"]["point"] - it["J"]["R_emaRec_vs_prunedA(original)"]["committed_J_point"]) < 1e-9)
        it2 = RV.interim_e1(Pn, {d3: Pn[d3] + .05, d10: Pn[d10] + .2}, validated=False)
        check("with e1b scored, R_raw2 has a real CI but no label before validation",
              it2["J"]["R_rawRec_vs_rawPruned"]["lo"] is not None and it2["J"]["R_rawRec_vs_rawPruned"]["label"] is None)
        v4 = RV.validate_scorer(); json.dump({**v4, "status": "PASS"}, open(RV.VALIDATION, "w"))
        check("a PASS recorded for another host does not validate this one", RV.validated() is True and (setattr(RV, "HOST", "hostB") or RV.validated() is False))
        RV.HOST = "hostA"; f = json.load(open(f"{d}/pruned2_A__ac_short__r0.json")); f["host_tag"] = "hostB"; json.dump(f, open(f"{d}/pruned2_A__ac_short__r0.json", "w"))
        try:
            RV.provenance(["pruned2_A__ac_short__r0"]); mixed = False
        except SystemExit:
            mixed = True
        check("a cell scored on another host is refused (rule 4)", mixed)
    RV.SCORES, RV.VALIDATION = saved
    print("RESULT:", "PASS" if all(R) else "FAIL", f"{sum(R)}/{len(R)}"); return 0 if all(R) else 1
if __name__ == "__main__": sys.exit(main())
