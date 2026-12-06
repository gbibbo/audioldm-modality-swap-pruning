#!/usr/bin/env python3
"""REBUTTAL-7536 scorer validation and estimands (CPU, workstation). Protocols: docs/rebuttal_7536_e1_raw_baseline.md (E1),
docs/rebuttal_7536_e2_seed_robustness.md (E2), docs/rebuttal_7536_analysis_addendum.md (decisions of 2026-12-03). Never edits
a frozen result; writes configs/research/rebuttal_7536_*.json.

Audio is never scored here (Gabriel 2026-12-03): every score file is made by scripts/research/rebuttal_score_job.py on a
Kaggle CPU machine in the frozen scorer environment and stored on the GPUQ remote. This script only reads those files.

  --fetch-scores         download every scoring host's files (audioldm-7536/scores/<host>/...) from the GPUQ remote (KB)
  --host <tag>           the scoring host to use; default: the latest host that scored the set the action needs.
                         Amendment 2, rule 4: every cell of one verdict comes from ONE host, and that host passed the gate
  --validate-scorer      Addition A gate: route 1 frozen clips vs frozen per-prompt scores (max |diff| <= 1e-5), route 2
                         regenerated r0 (stage e0) group means vs configs/research/xsev_result.json (|diff| <= 1e-4)
  --interim-e1a          points from the committed means as soon as pruned2_raw is scored; intervals marked pending
  --verdict E1|E2        paired estimands, bootstrap over prompts; refused unless the scorer validation is PASS
Per-prompt scores of the frozen replicate 0 come from the Lightning outputs (r2_verdict.FROZEN_OUT, D192_OUT; sha256
checked against the values committed in xsev_dense_192_control_result.json) or, if those are lost, from the regenerated
r0 cells (stages e0, e0d).
"""
import argparse, hashlib, json, os, sys
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "scripts/research")
import numpy as np
import rebuttal_gen as RG
import r2_verdict as V

NS = "REBUTTAL-7536|BOOTSTRAP|2026-12-03"
ROOT = "artifacts/rebuttal_7536"
HOST = None
SCORES = f"{ROOT}/scores/_none"
SESOI = V.SESOI
CTX = {"3.84": "ac_short", "10.24": "ac_native"}
XSEV = "configs/research/xsev_result.json"
D192 = "configs/research/xsev_dense_192_control_result.json"
VALIDATION = "configs/research/rebuttal_7536_scorer_validation__none.json"
TOL_PER_PROMPT, TOL_GROUP_MEAN = 1e-5, 1e-4                     # Gabriel 2026-12-03, Addition A
N = 192


def remote_open():
    try:
        from gpuq.storage import Remote
    except ImportError:
        sys.path.insert(0, os.environ.get("GPUQ_DIR", r"C:\VS\gpuq-personal")); from gpuq.storage import Remote
    return Remote.open(os.environ.get("GPUQ_REMOTE", "erclm:gpuq-test"), config=os.environ.get("RCLONE_CONFIG"))


def fetch_scores():
    remote = remote_open(); base = f"{RG.PREFIX}/scores"
    for n in sorted(x for x in remote.ls(f"{base}/_hosts") if x.endswith(".json")):
        h = n[:-5]; rec = remote.get_json(f"{base}/_hosts/{n}"); d = f"{ROOT}/scores/{h}"; os.makedirs(d, exist_ok=True)
        json.dump(rec, open(f"{d}/_host.json", "w"), indent=1)
        for c in rec["cells"]:
            remote.get(f"{base}/{h}/{c}.json", f"{d}/{c}.json")
        print(f"host {h}: set {rec['set']}, {len(rec['cells'])} cells, finished {rec['finished_utc']}")


def hosts():
    d = f"{ROOT}/scores"
    out = [json.load(open(f"{d}/{h}/_host.json")) for h in (os.listdir(d) if os.path.isdir(d) else []) if os.path.exists(f"{d}/{h}/_host.json")]
    return sorted(out, key=lambda r: r["finished_utc"])


def use_host(host=None, want_set=None):
    """Select the scoring host. Default: the latest host that scored want_set."""
    global HOST, SCORES, VALIDATION
    if host is None:
        cand = [r["host"] for r in hosts() if want_set is None or r["set"] == want_set]
        if not cand:
            raise SystemExit(f"no scoring host has scored set {want_set}; run --fetch-scores, or wait for the scoring job")
        host = cand[-1]
    HOST, SCORES = host, f"{ROOT}/scores/{host}"
    VALIDATION = f"configs/research/rebuttal_7536_scorer_validation__{host}.json"
    print("scoring host:", host)
    return host


def scored(cell):
    return os.path.exists(f"{SCORES}/{cell}.json")


def score_file(cell):
    return json.load(open(f"{SCORES}/{cell}.json"))


def vec(cell):
    """per-prompt cosines of a scored cell in prompt_index order (checked)."""
    r = score_file(cell)["results"][0]
    if r["prompt_index"] != [p["prompt_index"] for p in RG.prompts()] or r["n"] != N:
        raise SystemExit(f"{cell}: not a 192-prompt group in prompt_index order")
    return np.asarray(r["cosines"], float)


def sha_file(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()


def committed_inputs():
    return json.load(open(D192))["inputs"]


def frozen_ok(path):
    """A delivered Lightning scorer output is used only if its sha256 is the one committed in the record."""
    want = committed_inputs().get(path)
    return os.path.exists(path) and want is not None and sha_file(path) == want


def committed_means():
    """Group means committed in the record (192 AudioCaps prompts each). pruned2_B is derived exactly: mean(rec) - R_B."""
    x = json.load(open(XSEV)); m, b = x["PRIMARY_A"]["means"], x["SENSITIVITY_B"]
    dm = json.load(open(D192))["means"]
    return {("recovered2", "3.84"): m["rec_short"], ("recovered2", "10.24"): m["rec_native"],
            ("pruned2_A", "3.84"): m["pruned_short"], ("pruned2_A", "10.24"): m["pruned_native"],
            ("pruned2_B", "3.84"): m["rec_short"] - b["R_short"]["point"], ("pruned2_B", "10.24"): m["rec_native"] - b["R_native"]["point"],
            ("dense", "3.84"): dm["dense_short"], ("dense", "10.24"): dm["dense_native"]}


def frozen(system, ctx):
    """replicate 0 of an EMA system: the frozen Lightning per-prompt score if delivered intact, else the regenerated r0 cell."""
    if system != "dense" and frozen_ok(V.FROZEN_OUT):
        return np.asarray(V.frozen_pp(f"{system}__{ctx}"), float)
    if system == "dense" and frozen_ok(V.D192_OUT):
        return np.asarray(V.frozen_pp(f"dense__{ctx}"), float)
    return vec(RG.cell_name(system, ctx, 0))


def src(system):
    ok = frozen_ok(V.D192_OUT if system == "dense" else V.FROZEN_OUT)
    return "frozen Lightning scores (sha256 = committed)" if ok else "regenerated r0 (stage e0/e0d), scored on Kaggle CPU"


def validate_scorer():
    """Addition A. PASS iff route 1 or route 2 holds. FAIL iff a route is complete and fails and none passes. Else PENDING."""
    cm = committed_means(); r1, r2, extra = [], [], []
    delivered = frozen_ok(V.FROZEN_OUT)
    if delivered:
        for s in ("pruned2_A", "recovered2"):
            for c in CTX.values():
                cell = f"frozen__{s}__{c}__r0"
                if scored(cell):
                    d = np.abs(vec(cell) - np.asarray(V.frozen_pp(f"{s}__{c}"), float))
                    r1.append({"cell": cell, "n": int(d.size), "max_abs_diff": float(d.max()), "pass": bool(d.max() <= TOL_PER_PROMPT)})
    for s in ("pruned2_A", "recovered2"):
        for d, c in CTX.items():
            cell = RG.cell_name(s, c, 0)
            if scored(cell):
                m = float(vec(cell).mean()); ref = cm[(s, d)]
                r2.append({"cell": cell, "n": N, "mean": m, "committed_mean": ref, "abs_diff": abs(m - ref), "pass": abs(m - ref) <= TOL_GROUP_MEAN})
    for d, c in CTX.items():                                        # dense: reported, not part of the gate
        cell = RG.cell_name("dense", c, 0)
        if scored(cell):
            m = float(vec(cell).mean()); ref = cm[("dense", d)]
            extra.append({"cell": cell, "mean": m, "committed_mean": ref, "abs_diff": abs(m - ref)})
    def state(rows, complete):
        if rows and not all(x["pass"] for x in rows): return "FAIL"
        return "PASS" if complete and rows and all(x["pass"] for x in rows) else "INCOMPLETE"
    route1 = state(r1, {x["cell"].split("__")[2] for x in r1} == set(CTX.values()))
    route2 = state(r2, len(r2) == 4)
    status = "PASS" if "PASS" in (route1, route2) else ("FAIL" if "FAIL" in (route1, route2) else "PENDING")
    envs = {cell: score_file(cell).get("env") for cell in [x["cell"] for x in r1 + r2 + extra]}
    return {"status": status, "host": HOST, "rule": "route 1 (frozen clips, per prompt, max |diff| <= 1e-5, both durations) OR route 2 "
            "(regenerated r0 pruned2_A + recovered2, 4 group means, |diff| <= 1e-4 vs xsev_result.json)",
            "route1_frozen_clips": {"state": route1, "frozen_out_delivered_and_sha256_matches": delivered, "cells": r1},
            "route2_e0_group_means": {"state": route2, "cells": r2},
            "dense_secondary_not_gating": extra, "scorer_env_by_cell": envs}


def level(B, x):
    return B.ci(x) if x is not None else None


def pending(point, why="pending: paired per-prompt reference scores not yet available"):
    return {"point": float(point), "lo": None, "hi": None, "n": N, "ci95": why, "label": "pending"}


def interim_e1(P, Rr, validated):
    """Points from the committed means for every estimand whose reference has no per-prompt scores yet (intervals pending);
    full CIs for the estimands whose two sides are both new cells. Labels only after the scorer validation passed."""
    cm = committed_means(); B = V.Boot(NS + "|E1", N)
    Pm = {d: float(P[d].mean()) for d in CTX}
    out = {"R": {}, "J": {}, "offsets": {}, "vs_original": {}, "rho": {}, "levels": {}}
    R = {d: cm[("recovered2", d)] - Pm[d] for d in CTX}
    out["R"]["R_emaRec_vs_rawPruned"] = {d: pending(R[d]) for d in CTX}
    out["J"]["R_emaRec_vs_rawPruned"] = pending(R["10.24"] - R["3.84"])
    JA = (cm[("recovered2", "10.24")] - cm[("pruned2_A", "10.24")]) - (cm[("recovered2", "3.84")] - cm[("pruned2_A", "3.84")])
    out["J"]["R_emaRec_vs_prunedA(original)"] = {"point": JA, "committed_J_point": json.load(open(XSEV))["PRIMARY_A"]["J"]["point"], "n": N,
                                                 "note": "frozen; CI [0.131, 0.187] in xsev_result.json"}
    out["vs_original"]["J_rawPrunedBaseline_minus_J_original"] = pending((R["10.24"] - R["3.84"]) - JA)
    for s, name in (("pruned2_A", "rawPruned_minus_prunedA"), ("pruned2_B", "rawPruned_minus_prunedB")):
        o = {d: Pm[d] - cm[(s, d)] for d in CTX}
        out["offsets"][name] = {**{d: pending(o[d]) for d in CTX}, "delta_10.24_minus_3.84": pending(o["10.24"] - o["3.84"])}
    for d in CTX:
        out["rho"][d] = {"original_A": pending((cm[("recovered2", d)] - cm[("pruned2_A", d)]) / (cm[("dense", d)] - cm[("pruned2_A", d)])),
                         "rawPruned_emaRec": pending((cm[("recovered2", d)] - Pm[d]) / (cm[("dense", d)] - Pm[d]))}
        out["levels"][d] = {"pruned_raw": level(B, P[d]), "recovered_raw": level(B, Rr[d]) if Rr else "pending e1b",
                            **{f"{s}_committed_mean": cm[(s, d)] for s in ("recovered2", "pruned2_A", "pruned2_B", "dense")}}
    if Rr:
        out["R"]["R_rawRec_vs_rawPruned"] = {d: {**B.ci(Rr[d] - P[d]), "label": None} for d in CTX}
        out["J"]["R_rawRec_vs_rawPruned"] = {**B.ci((Rr["10.24"] - P["10.24"]) - (Rr["3.84"] - P["3.84"])), "label": None}
        o = {d: float(Rr[d].mean()) - cm[("recovered2", d)] for d in CTX}
        out["offsets"]["rawRec_minus_emaRec"] = {**{d: pending(o[d]) for d in CTX}, "delta_10.24_minus_3.84": pending(o["10.24"] - o["3.84"])}
        if validated:
            for x in list(out["R"]["R_rawRec_vs_rawPruned"].values()) + [out["J"]["R_rawRec_vs_rawPruned"]]:
                x["label"] = label(x)
    return out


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
    if not PB:
        cm = committed_means(); o = {d: float(np.mean(P[d])) - cm[("pruned2_B", d)] for d in CTX}
        why = "not available: pruned2_B per-prompt scores were not recovered and pruned2_B is not regenerated (point from committed means)"
        out["offsets"]["rawPruned_minus_prunedB"] = {**{d: pending(o[d], why) for d in CTX}, "delta_10.24_minus_3.84": pending(o["10.24"] - o["3.84"], why)}
    if D:
        out["rho"] = {d: {"original_A": ratio_ci(B, Re[d] - PA[d], D[d] - PA[d]) if PA else None,
                          "rawPruned_emaRec": ratio_ci(B, Re[d] - P[d], D[d] - P[d])} for d in CTX}
    else:
        # Amendment 1 (Gabriel 2026-12-03): until dense per-prompt scores exist (e0d scored last, or the frozen dense output),
        # the ratio uses the committed dense mean; numerators are the paired means; interval pending.
        cm = committed_means(); why = "pending: dense per-prompt scores not yet available (e0d runs last); denominator = committed dense mean"
        rho = lambda num, den: pending(float(np.mean(num)) / den, why)
        out["rho"] = {d: {"original_A": rho(Re[d] - PA[d], cm[("dense", d)] - float(np.mean(PA[d]))) if PA else None,
                          "rawPruned_emaRec": rho(Re[d] - P[d], cm[("dense", d)] - float(np.mean(P[d])))} for d in CTX}
    def mark(x):
        if isinstance(x, dict):
            if "lo" in x and "label" in x and x["lo"] is not None: x["label"] = label(x)
            for v in x.values(): mark(v)
    mark(out)
    return out


def verdict_e2(PA, Re):
    """PA, Re: {duration: [r0, r1(, r2)] per-prompt vectors (192,)}. Pure function, tested on synthetic data.
    Three replicates normally; two (r0, r1) is the pre-registered result if e2r2 did not finish (E2 protocol §4)."""
    n = len(PA["3.84"][0]); B = V.Boot(NS + "|E2", n); nrep = len(PA["3.84"])
    if nrep not in (2, 3):
        raise SystemExit(f"E2 needs 2 or 3 replicates, got {nrep}")
    d3, d10 = "3.84", "10.24"
    diff = {d: [np.asarray(Re[d][r]) - np.asarray(PA[d][r]) for r in range(nrep)] for d in CTX}          # (nrep, n)
    J = [diff[d10][r] - diff[d3][r] for r in range(nrep)]
    out = {"n_replicates": nrep, "per_seed": {f"r{r}": {"R_3.84": B.ci(diff[d3][r]), "R_10.24": B.ci(diff[d10][r]), "J": B.ci(J[r])} for r in range(nrep)}}
    if nrep == 2:
        out["partial_note"] = "two-replicate analysis (r0, r1): e2r2 did not finish (E2 protocol §4, pre-registered)"
    pooled = {d: np.mean(diff[d], 0) for d in CTX}
    out[f"pooled_{nrep}_replicates"] = {"R_3.84": B.ci(pooled[d3]), "R_10.24": B.ci(pooled[d10]), "J": B.ci(pooled[d10] - pooled[d3])}
    out["new_replicates_only"] = {"R_3.84": B.ci(np.mean(diff[d3][1:], 0)), "R_10.24": B.ci(np.mean(diff[d10][1:], 0)), "J": B.ci(np.mean(J[1:], 0))}
    out["J_new_minus_J_r0"] = B.ci(np.mean(J[1:], 0) - J[0])
    within = {}
    for name, X in (("pruned_A", PA), ("recovered", Re)):
        for d in CTX:
            M = np.stack(X[d], 1)                                      # (n, 3)
            vw = float(np.mean(np.var(M, axis=1, ddof=1)))             # seed variance inside a prompt, unbiased
            vt = float(np.var(np.mean(M, axis=1), ddof=1))             # variance of the 3-seed prompt means
            within[f"{name}__{d}"] = {"sd_within_prompt": vw ** 0.5, "sd_between_prompts_of_mean": vt ** 0.5,
                                      "sd_between_prompts_corrected": max(0.0, vt - vw / nrep) ** 0.5}
    out["variability"] = within
    JM = np.stack(J, 1)                                                # (n, 3) per-prompt J by seed
    out["variability"]["J_per_prompt_sd_within_seed_replicates"] = float(np.mean(np.std(JM, axis=1, ddof=1)))
    for k, v in (("J_r0", J[0]), ("R_3.84_r0", diff[d3][0]), ("R_10.24_r0", diff[d10][0])):
        out["r0_" + k] = B.ci(v)
    Js = [out["per_seed"][f"r{r}"]["J"] for r in range(nrep)]
    out["J_by_seed_signs"] = {"point": [j["point"] for j in Js], "all_lo95_gt_0": all(j["lo"] > 0 for j in Js),
                              "any_seed_contradicts_sign": any(j["point"] <= 0 for j in Js)}
    return out


def provenance(cells):
    """every score file used: same frozen scorer environment, recorded host and job."""
    rows = {}
    for c in cells:
        if scored(c) and score_file(c).get("host_tag") not in (None, HOST):
            raise SystemExit(f"{c}: scored on host {score_file(c).get('host_tag')}, not on {HOST} (rule 4)")
        if scored(c):
            f = score_file(c); rows[c] = {"env": f.get("env"), "host": (f.get("host") or {}).get("cpu_model"),
                                          "job": (f.get("host") or {}).get("GPUQ_JOB_ID"), "code": (f.get("host") or {}).get("GPUQ_CODE_SHA"),
                                          "wav_digest": f.get("wav_digest")}
    envs = {json.dumps({k: v for k, v in (r["env"] or {}).items() if k != "torch_threads"}, sort_keys=True) for r in rows.values()}
    if len(envs) > 1:
        raise SystemExit(f"score files come from different scorer environments: {envs}")
    return rows


def validated():
    if not os.path.exists(VALIDATION):
        return False
    v = json.load(open(VALIDATION))
    return v["status"] == "PASS" and v.get("host") == HOST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-scores", action="store_true"); ap.add_argument("--validate-scorer", action="store_true")
    ap.add_argument("--interim-e1a", action="store_true"); ap.add_argument("--verdict", choices=("E1", "E2"))
    ap.add_argument("--host")
    a = ap.parse_args()
    if a.fetch_scores:
        fetch_scores()
    if a.validate_scorer or a.interim_e1a or a.verdict:
        use_host(a.host, None if a.host else ("interim-e1a" if a.interim_e1a and not a.verdict else (a.verdict or "E1")))
    if a.validate_scorer:
        v = validate_scorer(); json.dump(v, open(VALIDATION, "w"), indent=1)
        print("SCORER VALIDATION", v["status"], "| route 1", v["route1_frozen_clips"]["state"], "| route 2", v["route2_e0_group_means"]["state"])
        for x in v["route1_frozen_clips"]["cells"] + v["route2_e0_group_means"]["cells"] + v["dense_secondary_not_gating"]:
            print("  ", {k: (round(val, 8) if isinstance(val, float) else val) for k, val in x.items()})
    meta = {"namespace": NS, "B": V.B, "unit": "prompt (192, AudioCaps)", "SESOI": SESOI,
            "class": "pre-specified rebuttal follow-up; cannot change any frozen verdict",
            "addendum": "docs/rebuttal_7536_analysis_addendum.md"}
    if a.interim_e1a:
        P = {d: vec(RG.cell_name("pruned2_raw", c, 0)) for d, c in CTX.items()}
        rr = all(scored(RG.cell_name("recovered2_raw", c, 0)) for c in CTX.values())
        Rr = {d: vec(RG.cell_name("recovered2_raw", c, 0)) for d, c in CTX.items()} if rr else None
        cells = [RG.cell_name(s, c, 0) for s in ("pruned2_raw", "recovered2_raw") for c in CTX.values()]
        out = {"artifact": "rebuttal_7536_e1_interim", **meta, "INTERIM": "points from committed means; 95% intervals pending "
               "until paired reference scores exist; no verdict", "scorer_validation_status": json.load(open(VALIDATION))["status"]
               if os.path.exists(VALIDATION) else "not run", "score_provenance": provenance(cells), **interim_e1(P, Rr, validated())}
        out["scoring_host"] = HOST
        path = "configs/research/rebuttal_7536_e1_interim.json"; json.dump(out, open(path, "w"), indent=1); print("wrote", path)
    if a.verdict:
        if not validated():
            raise SystemExit("NO VERDICT: the scorer validation (Addition A) is not PASS; run --validate-scorer and report")
        meta["frozen_r0_source"] = {s: src(s) for s in ("pruned2_A", "pruned2_B", "recovered2", "dense")}
        meta["scorer_validation"] = json.load(open(VALIDATION)); meta["scoring_host"] = HOST
        if a.verdict == "E1":
            P = {d: vec(RG.cell_name("pruned2_raw", c, 0)) for d, c in CTX.items()}
            Rr = ({d: vec(RG.cell_name("recovered2_raw", c, 0)) for d, c in CTX.items()}
                  if all(scored(RG.cell_name("recovered2_raw", c, 0)) for c in CTX.values()) else None)
            def safe(s):
                try:
                    return {d: frozen(s, c) for d, c in CTX.items()}
                except (SystemExit, FileNotFoundError, KeyError):
                    return None
            Re, PA = safe("recovered2"), safe("pruned2_A")
            if Re is None or PA is None:
                raise SystemExit("NO VERDICT: recovered2 / pruned2_A per-prompt scores of replicate 0 are not available")
            cells = [RG.cell_name(s, c, 0) for s in ("pruned2_raw", "recovered2_raw", "pruned2_A", "recovered2", "dense") for c in CTX.values()]
            out = {"artifact": "rebuttal_7536_e1", **meta, "protocol": "docs/rebuttal_7536_e1_raw_baseline.md",
                   "score_provenance": provenance(cells), **verdict_e1(P, Rr, Re, PA, safe("pruned2_B"), safe("dense"))}
        else:
            # r2 enters only if all four r2 cells are scored on this host; otherwise the pre-registered (r0, r1) analysis
            reps = (1, 2) if all(scored(RG.cell_name(s, c, 2)) for s in ("pruned2_A", "recovered2") for c in CTX.values()) else (1,)
            g = lambda s, c: [frozen(s, c)] + [vec(RG.cell_name(s, c, r)) for r in reps]
            cells = [RG.cell_name(s, c, r) for s in ("pruned2_A", "recovered2") for c in CTX.values() for r in (0,) + reps]
            out = {"artifact": "rebuttal_7536_e2", **meta, "protocol": "docs/rebuttal_7536_e2_seed_robustness.md",
                   "score_provenance": provenance(cells),
                   **verdict_e2({d: g("pruned2_A", c) for d, c in CTX.items()}, {d: g("recovered2", c) for d, c in CTX.items()})}
        path = f"configs/research/rebuttal_7536_{a.verdict.lower()}_result.json"; json.dump(out, open(path, "w"), indent=1); print("wrote", path)


if __name__ == "__main__":
    main()
