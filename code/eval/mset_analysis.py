"""Summarise the Multiset control (review P0-3) from archived runs.

Compares four conditions on the same six pretraining seeds at 30 dB:
  Constant   R6_s{0..5}_A
  Text       R6_s{0..5}_clip
  Hand-coded R6_s{0..5}_struct   (shape slot = presence)
  Multiset   R6mset_B_4500_{0..5} (shape slot = caption-stated count)

The single-variable question: does converting the shape slot from presence to
count (the information the text branch carries and presence drops) recover the
text-condition gain?  Paired statistics over the six seeds are reported with
the same t=2.571 (df=5) convention as the rest of the paper.
"""

import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
RUNS = os.path.join(ROOT, "results", "robust_R6", "runs")


def nmse(path):
    with open(path, encoding="utf-8") as fh:
        return float(json.load(fh)["test30"]["nmse"])


def arm(pat):
    out = []
    for p in sorted(glob.glob(os.path.join(RUNS, pat))):
        if "config" in os.path.basename(p):
            continue
        out.append(nmse(p))
    return np.array(out)


def paired(a, b):
    """b - a over shared seeds; return mean diff, 95% CI (df=5), p, dz."""
    d = b - a
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    lo, hi = m - tcrit * se, m + tcrit * se
    t, p = stats.ttest_rel(b, a)
    dz = m / sd if sd > 0 else 0.0
    return m, lo, hi, float(p), float(dz), d


def main():
    cond = {
        "Constant": arm("R6_s*_A/test_results.json"),
        "Text": arm("R6_s*_clip/test_results.json"),
        "Hand-coded": arm("R6_s*_struct/test_results.json"),
        "Multiset": np.array([nmse(p) for p in sorted(
            glob.glob(os.path.join(ROOT, "results", "R6mset_B_4500_[0-5].json")))
            if "config" not in p]),
    }
    for k, v in cond.items():
        print(f"{k:12s} n={len(v)} mean={v.mean():.6f} sd={v.std(ddof=1):.6f}")
    if not (len(cond["Constant"]) == len(cond["Text"]) == len(cond["Hand-coded"])
            == len(cond["Multiset"]) == 6):
        print("MULTISET INCOMPLETE: need all six seeds")
        return

    m_const = cond["Constant"].mean()
    print("\nGain vs Constant (positive = lower error):")
    for k in ("Text", "Hand-coded", "Multiset"):
        m, lo, hi, p, dz, d = paired(cond["Constant"], cond[k])
        # gain fraction relative to constant, using per-seed relative diffs
        rel = (cond["Constant"] - cond[k]) / cond["Constant"] * 100
        print(f"  {k:12s} abs diff {m:+.6f} [{lo:+.6f},{hi:+.6f}] p={p:.4f} "
              f"rel gain {rel.mean():+.2f}%")

    print("\nKey single-variable contrasts (Multiset vs Hand-coded / Text):")
    for other in ("Hand-coded", "Text"):
        m, lo, hi, p, dz, d = paired(cond[other], cond["Multiset"])
        rel = (cond[other] - cond["Multiset"]) / cond[other] * 100
        print(f"  Multiset - {other:12s}: {m:+.6f} [{lo:+.6f},{hi:+.6f}] "
              f"p={p:.4f} dz={dz:+.2f} rel {rel.mean():+.2f}%")

    # Per-seed table
    print("\nPer-seed complex NMSE at 30 dB:")
    print(" seed  Constant   Text   Hand-coded  Multiset")
    for i in range(6):
        print(f"  {i}   {cond['Constant'][i]:.4f}  {cond['Text'][i]:.4f}  "
              f"{cond['Hand-coded'][i]:.4f}  {cond['Multiset'][i]:.4f}")

    out = {
        "means": {k: float(v.mean()) for k, v in cond.items()},
        "n": {k: int(len(v)) for k, v in cond.items()},
    }
    with open(os.path.join(ROOT, "results", "mset_analysis.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
