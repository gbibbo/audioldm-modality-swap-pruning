#!/usr/bin/env python3
"""REBUTTAL-7536 inputs: put the published checkpoints where the generator expects them, verified, cached on the GPUQ remote.

Sources are the original public records only: Zenodo 21977996 (pruned/recovered/dense, ranking) and 14342967 (checkpoints.tar
with CLAP, VAE and HiFi-GAN). The md5 is the one the record publishes. Files cached on the remote are checked against the
same md5 (Remote.get also verifies the transfer), so a cached copy can never stand in for a different file.

--audit    no GPU: raw/EMA semantics of the released files, B'(dense raw) == released raw pruned (688/688), sha256 of every input
--no-cache keep nothing on the remote
"""
import argparse, hashlib, json, os, sys, tarfile, time, urllib.request
from pathlib import Path

sys.path.insert(0, "scripts/research"); sys.path.insert(0, os.getcwd())
Z = "https://zenodo.org/records/21977996/files/"
Z14 = "https://zenodo.org/records/14342967/files/"
CK = "data/checkpoints/"
INPUTS = [  # dest, url, md5, in_tar
    ("artifacts/m0_baseline_reproduction/sorted_indexes_dict.pkl", Z + "sorted_indexes_dict.pkl?download=1", "a4cd11ff83438ee0f9aa5fe0917f39e3"),
    (CK + "audioldm-m-full.ckpt", Z + "audioldm-m-full.ckpt?download=1", "46bad9f176651404b3cf1484942749b9"),
    (CK + "l1_audioldm-m-full_p1_dp1.ckpt", Z + "l1_audioldm-m-full_p1_dp1.ckpt?download=1", "2427ffb5955d56980f81dadeae189bbc"),
    (CK + "l1_p1_dp1_finetuned_global_step_999999.ckpt", Z + "l1_p1_dp1_finetuned_global_step_999999.ckpt?download=1", "5d7da1504280913a6a91c76b13d0ff79"),
]
TAR = (CK + "checkpoints.tar", Z14 + "checkpoints.tar?download=1", "d9898f93372582119fa19c6464f59cdc")
FROM_TAR = ["clap_music_speech_audioset_epoch_15_esc_89.98.pt", "vae_mel_16k_64bins.ckpt", "hifigan_16k_64bins.ckpt", "hifigan_16k_64bins.json"]
PREFIX = "audioldm-7536/inputs"


def digest(p, algo="md5"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest, md5, tries=6):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-job", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b)
            got = digest(part)
            if got == md5:
                part.replace(dest); return
            print(f"md5 {got} != {md5} for {dest}", flush=True); part.unlink()
        except Exception as e:
            print(f"retry {k + 1} {dest.name}: {type(e).__name__} {e}", flush=True); time.sleep(10 * (k + 1))
    raise SystemExit(f"could not fetch {dest}")


def get(remote, dest, url, md5):
    if os.path.exists(dest) and digest(dest) == md5:
        print("local ok", dest, flush=True); return
    rel = f"{PREFIX}/{Path(dest).name}"
    if remote is not None and remote.exists(rel):
        remote.get(rel, dest)
        if digest(dest) == md5:
            print("cache ok", dest, flush=True); return
        os.unlink(dest); remote.delete(rel); print("cached copy had the wrong md5, dropped", rel, flush=True)
    download(url, dest, md5); print("fetched", dest, flush=True)
    if remote is not None:
        remote.put(dest, rel)


def get_tar_members(remote):
    os.makedirs(CK, exist_ok=True)
    man = remote.get_json(f"{PREFIX}/tar_members.json") if remote is not None else None
    if man and all(remote.exists(f"{PREFIX}/{n}") for n in FROM_TAR):
        for n in FROM_TAR:
            if not (os.path.exists(CK + n) and digest(CK + n) == man[n]["md5"]):
                remote.get(f"{PREFIX}/{n}", CK + n)
            if digest(CK + n) != man[n]["md5"]:
                raise SystemExit(f"cached {n} does not match the recorded md5")
        print("tar members ok (cache)", flush=True); return
    get(None, *TAR)                                              # 7.8 GB, checked against the published md5, then deleted
    with tarfile.open(TAR[0]) as t:
        for m in t:
            n = os.path.basename(m.name)
            if n in FROM_TAR:
                with t.extractfile(m) as src, open(CK + n, "wb") as dst:
                    while True:
                        b = src.read(1 << 22)
                        if not b: break
                        dst.write(b)
    os.unlink(TAR[0])
    miss = [n for n in FROM_TAR if not os.path.exists(CK + n)]
    if miss: raise SystemExit(f"checkpoints.tar lacks {miss}")
    man = {n: {"md5": digest(CK + n), "sha256": digest(CK + n, "sha256"), "size": os.path.getsize(CK + n), "from_tar_md5": TAR[2]} for n in FROM_TAR}
    if remote is not None:
        for n in FROM_TAR:
            remote.put(CK + n, f"{PREFIX}/{n}")
        remote.put_json(man, f"{PREFIX}/tar_members.json")
    print("tar members ok (fresh)", flush=True)


def audit():
    """CPU check of the E1 semantics, re-derived from the files themselves (nothing is taken from the docs)."""
    import torch, yaml
    import reversal_xsev_gen as XG
    from research_pruning.diagnostics import prune_operator as PO
    import research_pruning.diagnostics.random_masks as rm
    load = lambda p: (lambda o: o.get("state_dict", o))(torch.load(p, map_location="cpu"))
    U = "model.diffusion_model."
    raw = lambda sd: {k[len(U):]: v for k, v in sd.items() if k.startswith(U)}
    cfg = yaml.load(open(XG.CONFIG), Loader=yaml.FullLoader)
    import gc
    def ema_use(sd):
        r = raw(sd); use = 0
        for k, v in r.items():
            e = sd.get("model_ema." + ("diffusion_model." + k).replace(".", ""))
            use += int(e is not None and e.shape == v.shape)
        return use, len(r)
    # one checkpoint in memory at a time (peak ~ dense + two pruned U-Nets), so the audit fits a 12-GB Colab CPU machine
    target = rm.build_pruned_unet(cfg, [1, 2, 1, 1]).state_dict()
    rk = rm.load_l1_ranking("artifacts/m0_baseline_reproduction/sorted_indexes_dict.pkl")
    pr = load(CK + "l1_audioldm-m-full_p1_dp1.ckpt")
    rawp = raw(pr); extra = sorted(set(rawp) - set(target)); keys = sorted(set(rawp) & set(target)); pr_use = ema_use(pr)
    del pr; gc.collect()
    dense = load(CK + "audioldm-m-full.ckpt")
    bprime = PO.prune_general(raw(dense), target, rk, PO.LAYER_MAP_BPRIME)
    del dense; gc.collect()
    eq = sum(1 for k in keys if k in bprime and bprime[k].shape == rawp[k].shape and torch.equal(bprime[k].float(), rawp[k].float()))
    del bprime; gc.collect()
    rec = load(CK + "l1_p1_dp1_finetuned_global_step_999999.ckpt"); rec_use = ema_use(rec)
    out = {"released_pruned_raw_tensors": len(rawp), "released_pruned_extra_keys_not_in_(1,2,1,1)": extra,
           "bprime_of_dense_raw_equals_released_raw_pruned": f"{eq}/{len(keys)}",
           "released_pruned_ema_usable": "%d/%d" % pr_use, "recovered_ema_usable": "%d/%d" % rec_use,
           "recovered_raw_vs_ema_mean_rel_diff": None, "inputs": {}}
    r = raw(rec); rel = []
    for k, v in r.items():
        e = rec.get("model_ema." + ("diffusion_model." + k).replace(".", "")); m = v.float().abs().max().item() + 1e-12
        rel.append((v.float() - e.float()).abs().max().item() / m)
    out["recovered_raw_vs_ema_mean_rel_diff"] = sum(rel) / len(rel)
    for d, u, m in INPUTS:
        out["inputs"][d] = {"md5": m, "sha256": digest(d, "sha256"), "size": os.path.getsize(d)}
    for n in FROM_TAR:
        out["inputs"][CK + n] = {"sha256": digest(CK + n, "sha256"), "size": os.path.getsize(CK + n)}
    out["e1_semantics_pass"] = extra == sorted(XG.PRUNED_DP1_ORPHANS) and eq == len(keys) == len(target) and pr_use[0] < pr_use[1] and rec_use[0] == rec_use[1]
    print(json.dumps(out, indent=1), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--audit", action="store_true"); ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    remote = None
    if not a.no_cache and os.environ.get("GPUQ_REMOTE"):
        from gpuq.storage import Remote
        remote = Remote.from_env()
    for d, u, m in INPUTS:
        get(remote, d, u, m)
    get_tar_members(remote)
    if a.audit:
        res = audit()
        if remote is not None:
            remote.put_json(res, "audioldm-7536/audit/checkpoint_semantics.json")
        if not res["e1_semantics_pass"]:
            raise SystemExit("E1 checkpoint semantics audit FAILED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
