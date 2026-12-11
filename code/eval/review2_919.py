"""Data-volume control for the withheld-shape experiment (review 4.2).

The withheld-shape backbone is trained on the 919 scenes of the pool that
contain only circles and ellipses, and the paper reports a 10.5% handicap on the
395 test cases whose targets are neither. A reviewer can attribute part of that
handicap to the smaller training set rather than to the missing shapes.

This script compares two arms that both use 919 scenes:
  B  (existing) 919 scenes, circles and ellipses only  -> preBN_*
  A  (control)  919 scenes drawn from the pool, all five shapes -> C919_*

Both are evaluated on the same 395 unseen-shape test cases, and the text-minus-
constant gap is compared. If the gap of arm A is positive while arm B is
negative, the sign is attributable to shape coverage at equal data volume.

Usage: python code/eval/review2_919.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def per_scene(pred_path):
    d = np.load(pred_path)
    pr = d["pred"][:, 0] + 1j * d["pred"][:, 1]
    tr = d["true"][:, 0] + 1j * d["true"][:, 1]
    num = (np.abs(pr - tr) ** 2).reshape(len(pr), -1).sum(1)
    den = (np.abs(tr) ** 2).reshape(len(tr), -1).sum(1)
    return num / den


def main():
    meta = json.load(open(os.path.join(ROOT, "data/meta_test.json"), encoding="utf-8"))
    unseen = np.array([all(t["shape"] in ("quad", "rect", "triangle") for t in s["targets"])
                       for s in meta["samples"]])
    print(f"unseen-shape test cases: {unseen.sum()}")

    arms = {
        "B 919 circle/ellipse (existing)": "preBN_{c}_4500_{s}",
        "A 919 all shapes (control)": "C919_{c}_919_{s}",
    }
    out = {"n_unseen": int(unseen.sum()), "arms": {}}
    for name, pat in arms.items():
        const, text = [], []
        for s in (0, 1, 2):
            a = per_scene(os.path.join(ROOT, "results", pat.format(c="A", s=s) + "_pred.npz"))
            b = per_scene(os.path.join(ROOT, "results", pat.format(c="B", s=s) + "_pred.npz"))
            const.append(a[unseen].mean())
            text.append(b[unseen].mean())
        const, text = np.array(const), np.array(text)
        gap = (text / const - 1) * 100
        t, p = stats.ttest_rel(text, const)
        out["arms"][name] = dict(const=[float(x) for x in const],
                                 text=[float(x) for x in text],
                                 gap=[float(x) for x in gap],
                                 const_mean=float(const.mean()),
                                 text_mean=float(text.mean()),
                                 gap_mean=float(gap.mean()),
                                 gap_sd=float(gap.std(ddof=1)),
                                 p=float(p))
        print(f"{name}")
        print(f"  const {const.mean():.4f}  text {text.mean():.4f}  "
              f"gap {gap.mean():+.2f}% +- {gap.std(ddof=1):.2f}  p={p:.3g}")

    a, b = list(out["arms"].values())
    d = np.array(a["gap"]) - np.array(b["gap"])
    t, p = stats.ttest_rel(np.array(a["gap"]), np.array(b["gap"]))
    out["interaction"] = dict(diff=float(d.mean()), sd=float(d.std(ddof=1)), p=float(p))
    print(f"interaction (A minus B): {d.mean():+.2f} points, p={p:.3g}")

    json.dump(out, open(os.path.join(ROOT, "results", "REVIEW2_919.json"), "w",
                        encoding="utf-8"), indent=1)
    print("saved results/REVIEW2_919.json")


if __name__ == "__main__":
    main()
