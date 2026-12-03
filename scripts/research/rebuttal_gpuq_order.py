#!/usr/bin/env python3
"""REBUTTAL-7536: put this project's unfinished jobs ahead of other projects' pending jobs in Gabriel's personal GPUQ queue.

Gabriel 2026-12-03: "Do not cancel or modify jobs from other projects ... If the queue lets you move our jobs ahead without
cancelling anything, do it." GPUQ starts, per lane, the first runnable job in queue.json order (gpuq.jobs.pick), and
queue.json may be edited directly (gpuq docs/HOW_IT_WORKS.md). This script changes only the ORDER of entries, through gpuq's
own read-modify-write (gpuq.cli.edit_queue): no entry is cancelled, added, removed or edited, the running job is not touched,
and our jobs keep their relative order. They are placed just before the first other-project job that is still pending
(either lane). gpuq-personal only (Amendment 2, rule 3: no reordering on gpuq-eal).

  python scripts/research/rebuttal_gpuq_order.py [--dry-run]       (GPUQ_DIR defaults to C:/VS/gpuq-personal)
"""
import argparse, json, os, sys

OURS = "aldm7536-"
FINISHED = ("done", "failed", "cancelled", "blocked", "running")


def reorder(jobs, status):
    """Pure. jobs: queue.json entries in order; status: {job id: dispatcher status}. Returns the new list (same entries)."""
    def ours(j):
        return j.get("id", "").startswith(OURS) and not j.get("cancel") and status.get(j.get("id"), "pending") not in FINISHED

    def blocks(j):     # any pending job of another project, on either lane (this project now uses Kaggle and Colab)
        return not j.get("id", "").startswith(OURS) and not j.get("cancel") and status.get(j.get("id"), "pending") == "pending"

    mine = [j for j in jobs if ours(j)]
    rest = [j for j in jobs if not ours(j)]
    pos = next((i for i, j in enumerate(rest) if blocks(j)), None)
    if not mine or pos is None:
        return list(jobs)
    return rest[:pos] + mine + rest[pos:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    gdir = os.environ.get("GPUQ_DIR", "C:/VS/gpuq-personal")
    if "gpuq-personal" not in gdir.replace("\\", "/"):
        raise SystemExit("REFUSED: reordering is allowed on gpuq-personal only")
    sys.path.insert(0, gdir)
    from pathlib import Path
    from gpuq import cli, settings as S
    root = Path(gdir); s = S.load(root / S.FILE)
    raw = cli.branch(root, s, "runs").read("_gpuq/status.json")
    status = {k: v.get("status") for k, v in (json.loads(raw.decode("utf-8")).get("jobs", {}) if raw else {}).items()}
    before = [j["id"] for j in cli.read_queue(cli.branch(root, s, "jobs"))["jobs"]]

    def change(q):
        new = reorder(q["jobs"], status)
        if sorted(map(json.dumps, new)) != sorted(map(json.dumps, q["jobs"])):
            raise SystemExit("internal error: reorder changed an entry")
        q["jobs"] = new

    if a.dry_run:
        q = cli.read_queue(cli.branch(root, s, "jobs")); change(q); after = [j["id"] for j in q["jobs"]]
    else:
        after = [j["id"] for j in cli.edit_queue(cli.branch(root, s, "jobs"), change, "queue: aldm7536 jobs ahead of pending jobs (order only)")["jobs"]]
    pend = lambda ids: [i for i in ids if status.get(i, "pending") in ("pending",)]
    print("pending order before:", " ".join(pend(before)))
    print("pending order after: ", " ".join(pend(after)), "(dry run)" if a.dry_run else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
