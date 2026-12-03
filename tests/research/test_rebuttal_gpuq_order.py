#!/usr/bin/env python3
"""REBUTTAL-7536 queue-order helper (pure function): order only, other jobs untouched, running job untouched."""
import os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / "scripts/research"))
import rebuttal_gpuq_order as O
R = []
def check(n, ok): R.append(bool(ok)); print(("PASS " if ok else "FAIL ") + n)

def main():
    J = lambda i, p="kaggle", **k: {"id": i, "platform": p, **k}
    jobs = [J("old-1"), J("other-run"), J("traktor-6", "colab"), J("almvad-piloto"), J("almvad-ventanas"),
            J("aldm7536-prep-1"), J("aldm7536-smoke-1", cancel=True), J("aldm7536-smoke-2"), J("later-1")]
    st = {"old-1": "done", "other-run": "running", "aldm7536-prep-1": "pending"}
    new = O.reorder(jobs, st); ids = [j["id"] for j in new]
    check("ours move just before the first pending job of another project (either lane)",
          ids == ["old-1", "other-run", "aldm7536-prep-1", "aldm7536-smoke-2", "traktor-6", "almvad-piloto", "almvad-ventanas", "aldm7536-smoke-1", "later-1"])
    check("same entries, none edited", sorted(map(repr, new)) == sorted(map(repr, jobs)))
    check("relative order of the other projects' jobs unchanged",
          [i for i in ids if not i.startswith("aldm")] == [j["id"] for j in jobs if not j["id"].startswith("aldm")])
    check("idempotent", O.reorder(new, st) == new)
    check("nothing pending ahead -> unchanged", O.reorder([J("a", "colab"), J("aldm7536-x")], {"a": "done"}) == [J("a", "colab"), J("aldm7536-x")])
    print("RESULT:", "PASS" if all(R) else "FAIL", f"{sum(R)}/{len(R)}"); return 0 if all(R) else 1
if __name__ == "__main__": sys.exit(main())
