"""Baseline-matched comparison: a capacity-reduced four-stage decoder against
the jump-free decoder at a common constant-condition error.

The original pair differs in baseline by 24%: CU4 at 0.0774 and CU2 at 0.0959.
Halving the width of the four-stage decoder raises its baseline to about 0.088,
which is within 8% of the jump-free one, so the gain comparison is made at a
common level without touching the noise setting. The paired unit stays the
training seed, and every seed exists in both arms.
"""

import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def collect(tag):
    out = {}
    for p in glob.glob(os.path.join(ROOT, "results", tag, "*", "test_results.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        cond = "C" if d["cond"] == "A" else ("T" if d.get("emb_tag") == "clip32" else "H")
        out.setdefault(d["seed"], {})[cond] = d["test30"]["nmse"]
    return out


def summarise(name, tab, seeds=None):
    seeds = sorted(tab) if seeds is None else seeds
    cells = {c: np.array([tab[s][c] for s in seeds]) for c in ("C", "T", "H")}
    gain = {c: (cells["C"] - cells[c]) / cells["C"] * 100 for c in ("T", "H")}
    print(f"{name}  n={len(seeds)}  params "
          f"{max(int(json.load(open(p))['params']) for p in glob.glob(os.path.join(ROOT, 'results', name, '*', 'test_results.json')))}")
    for c in ("C", "T", "H"):
        print(f"  {c} {cells[c].mean():.4f} sd {cells[c].std(ddof=1):.4f}")
    for c in ("T", "H"):
        m = gain[c].mean()
        h = stats.t.ppf(0.975, len(seeds) - 1) * gain[c].std(ddof=1) / np.sqrt(len(seeds))
        print(f"  gain {c} {m:+.2f}% CI [{m-h:+.2f}, {m+h:+.2f}]")
    return cells, gain


def paired(a, b, label):
    common = sorted(set(a) & set(b))
    for c in ("T", "H"):
        x = np.array([a[s][c] for s in common])
        y = np.array([b[s][c] for s in common])
        t, p = stats.ttest_rel(x, y)
        d = (x - y)
        h = stats.t.ppf(0.975, len(common) - 1) * d.std(ddof=1) / np.sqrt(len(common))
        print(f"  {label} {c}: {d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}] "
              f"p={p:.4f} n={len(common)}")


def main():
    cu2 = collect("CU2")
    small = collect("CU4c16")
    big = collect("CU4")
    g2 = {s: {c: (v["C"] - v[c]) / v["C"] * 100 for c in ("T", "H")} for s, v in cu2.items()}
    gs = {s: {c: (v["C"] - v[c]) / v["C"] * 100 for c in ("T", "H")} for s, v in small.items()}
    gb = {s: {c: (v["C"] - v[c]) / v["C"] * 100 for c in ("T", "H")} for s, v in big.items()}

    print("== cells ==")
    summarise("CU4c16", small)
    summarise("CU2", cu2)
    print("\n== paired gain differences, same seed ==")
    paired(gs, g2, "CU4c16 - CU2")
    paired(gb, g2, "CU4(24) - CU2")
    print("\n== baseline gap ==")
    c2 = np.mean([cu2[s]["C"] for s in cu2])
    cs = np.mean([small[s]["C"] for s in small])
    cb = np.mean([big[s]["C"] for s in big])
    print(f"  CU2 {c2:.4f}  CU4c16 {cs:.4f} ({abs(cs/c2-1)*100:.1f}% apart)  "
          f"CU4(24) {cb:.4f} ({abs(cb/c2-1)*100:.1f}% apart)")


if __name__ == "__main__":
    main()
