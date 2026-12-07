#!/usr/bin/env python3
"""REBUTTAL-7536: run one GPUQ-style job on Colab directly from this machine, without the gpuq dispatcher.

Why: the gpuq-personal dispatcher (Raspberry Pi) went offline on 2026-12-07 and cannot be restored remotely
(ledger REBUTTAL-7536-GPUQ-OFFLINE, REBUTTAL-7536-COLAB-DIRECT). This driver does what the dispatcher's Colab lane
does for one attempt, with the same worker code (gpuq `vm` / `vm_core` from the ops checkout given by --ops at
--ops-sha), the same Colab Pro account and machine shape (T4, high-RAM) and the same remote. Only the driver differs:
  * the gpuq package is uploaded to the VM as a tarball of the ops commit (the ops repo is private and no GitHub
    token goes to the VM); the job sees it on PYTHONPATH exactly as it sees the dispatcher's ops checkout;
  * the credentials bundle uploaded to the VM holds only the storage remote's rclone section (deleted by vm_core
    after reading, as with the dispatcher).

Run inside WSL (the Colab CLI needs POSIX), with the Colab CLI signed in (~/.config/colab-cli/token.json):
  PYTHONPATH=/mnt/c/VS/gpuq-personal python3 scripts/ops/rebuttal_colab_direct.py --session e2r1a \
      --job-id aldm7536-e2r1-direct-1 --ref 8ac8d67... --gpu T4 --high-mem --timeout-h 6 \
      --setup "bash scripts/research/rebuttal_setup_env.sh" --cmd "export REBUTTAL_BACKEND=... && ..."
Exit code 0 iff the job's outcome is `done`. The attempt log goes to artifacts/rebuttal_7536/direct/<job>/.
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from gpuq import dispatcher as D, vm, vm_core

ROOT = Path(__file__).resolve().parents[2]
COLAB = os.environ.get("COLAB_BIN", os.path.expanduser("~/colabcli/bin/colab"))
TIMING = {k: D.TIMING[k] for k in ("start_timeout_s", "exec_silence_s", "watch_s", "poll_timeout_s", "poll_failures",
                                  "beat_s")}  # the dispatcher's own values
OPS_DIR_VM = "/content/gpuq_ops"


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rclone_section(conf_path: str, name: str) -> str:
    cp = configparser.RawConfigParser()
    cp.optionxform = str
    with open(conf_path, encoding="utf-8") as fh:
        cp.read_file(fh)
    if name not in cp:
        raise SystemExit(f"remote {name} not in {conf_path}")
    return f"[{name}]\n" + "".join(f"{k} = {v}\n" for k, v in cp[name].items()) + "\n"


def colab(*args, timeout=600, log_path=None):
    return D.run([COLAB, *args], timeout, log_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--repo", default="gbibbo/audioldm-modality-swap-pruning")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--setup", default=None)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--gpu", default="T4", help="T4 or CPU")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--timeout-h", type=float, default=6.0)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--wait-gpu-min", type=float, default=0, help="keep asking for a machine this long (minutes)")
    ap.add_argument("--retry-s", type=int, default=300)
    ap.add_argument("--remote", default="erclm:gpuq-test")
    ap.add_argument("--rclone-conf", default=os.environ.get("RCLONE_CONF_PATH"), required=not os.environ.get("RCLONE_CONF_PATH"),
                    help="rclone.conf holding the storage remote (env RCLONE_CONF_PATH)")
    ap.add_argument("--ops", default="/mnt/c/VS/gpuq-personal")
    ap.add_argument("--ops-sha", default="d9eb474d400be07c4c416f4d5396242d8bbb8713")
    a = ap.parse_args()

    jdir = ROOT / "artifacts" / "rebuttal_7536" / "direct" / a.job_id
    jdir.mkdir(parents=True, exist_ok=True)
    log_path = jdir / f"attempt-{a.attempt:02d}.log"
    job = {"id": a.job_id, "repo": a.repo, "ref": a.ref, "setup": a.setup, "cmd": a.cmd, "gpu": a.gpu}
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"{stamp()} colab-direct attempt {a.attempt} session {a.session} of {json.dumps(job)} "
                 f"high_mem={a.high_mem} ops={a.ops_sha}\n")

    def done(outcome, tail, rc):
        colab("stop", "-s", a.session, timeout=180, log_path=log_path)
        rec = {"job": a.job_id, "attempt": a.attempt, "session": a.session, "outcome": outcome, "finished_utc": stamp(),
               "ref": a.ref, "ops_sha": a.ops_sha, "gpu": a.gpu, "high_mem": a.high_mem}
        (jdir / f"attempt-{a.attempt:02d}.result.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"[{stamp()}] {a.job_id}: {outcome}\n{tail[-3000:]}", flush=True)
        sys.exit(rc)

    gpu = [] if a.gpu.upper() == "CPU" else ["--gpu", a.gpu]
    if a.high_mem:
        gpu.append("--high-mem")
    waited_until = time.time() + a.wait_gpu_min * 60
    while True:  # like the dispatcher's no-GPU cooldown: ask again until a machine is assigned or the wait ends
        rc, out = colab("new", "-s", a.session, *gpu, timeout=900, log_path=log_path)
        if rc == 0:
            break
        why = "auth" if any(m in out.lower() for m in D.AUTH_MARKERS) else "no_gpu"
        colab("stop", "-s", a.session, timeout=180, log_path=log_path)
        if why == "auth" or time.time() + a.retry_s > waited_until:
            done(why, out, 2)
        with open(log_path, "a", encoding="utf-8") as fh:
            print(f"{stamp()} no machine assigned, asking again in {a.retry_s} s", file=fh)
        print(f"[{stamp()}] {a.job_id}: no machine assigned, asking again in {a.retry_s} s", flush=True)
        time.sleep(a.retry_s)

    p = vm.params(job, a.attempt, "colab", "", "", a.remote, vm.colab_paths())
    with tempfile.TemporaryDirectory() as td:
        ops_tar = os.path.join(td, "gpuq_ops.tar")
        subprocess.run(["git", "-C", a.ops, "archive", "--format=tar", "-o", ops_tar, a.ops_sha, "gpuq"], check=True)
        rc, out = colab("upload", "-s", a.session, ops_tar, "/content/gpuq_ops.tar", timeout=300, log_path=log_path)
        if rc != 0:
            done("interrupted", out, 3)
        creds = os.path.join(td, "creds.json")
        fd = os.open(creds, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"RCLONE_CONF": rclone_section(a.rclone_conf, a.remote.split(":")[0]),
                       "env": {"PYTHONPATH": OPS_DIR_VM}}, fh)
        rc, out = colab("upload", "-s", a.session, creds, p["creds_path"], timeout=300, log_path=log_path)
        os.remove(creds)
        if rc != 0:
            done("interrupted", out, 3)
        prep = os.path.join(td, "prep.py")
        Path(prep).write_text(
            "import os, tarfile\n"
            f"os.makedirs({OPS_DIR_VM!r}, exist_ok=True)\n"
            f"tarfile.open('/content/gpuq_ops.tar').extractall({OPS_DIR_VM!r})\n"
            f"print('ops ready', sorted(os.listdir({OPS_DIR_VM!r} + '/gpuq'))[:4])\n", encoding="utf-8")
        rc, out = colab("exec", "-s", a.session, "--timeout", "300", "-f", prep, timeout=600, log_path=log_path)
        if rc != 0 or "ops ready" not in out:
            done("interrupted", out, 3)
        start = jdir / "start.py"
        start.write_text(vm.start_script(p), encoding="utf-8")
        t = TIMING
        rc, out = D.run_watched([COLAB, "exec", "-s", a.session, "--timeout", str(t["start_timeout_s"]), "-f", str(start)],
                                t["start_timeout_s"] + 300, log_path, t["exec_silence_s"], t["watch_s"])
        if vm_core.MARK_STARTED not in out:
            done("setup_failed:" + str(D.jobs.classify(out)), out, 4)
        poll_file = jdir / "poll.py"
        poll_file.write_text(vm.poll_script(p["log"], p["rc"]), encoding="utf-8")

        def poll(offset):
            return D.run_capture([COLAB, "exec", "-s", a.session, "--timeout", "120", "--env", f"GPUQ_OFFSET={offset}",
                                  "-f", str(poll_file)], t["poll_timeout_s"])

        outcome, tail = D.follow(poll, log_path, poll_s=60, max_failures=t["poll_failures"],
                                 deadline_s=a.timeout_h * 3600, beat_s=t["beat_s"])
    done(outcome, tail, 0 if outcome == "done" else 5)


if __name__ == "__main__":
    main()
