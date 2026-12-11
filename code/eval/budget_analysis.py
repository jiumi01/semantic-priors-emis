"""Budget-convergence analysis for the pretraining comparison.

Question: the 24 published pretraining runs stopped at a 4000-step budget, and
in 10 of them the selected checkpoint is the last step, so the 6.4% text gain
could be a truncation artefact rather than a converged property. This script
recomputes the paired gain at 8000 and 16000 steps on the same three seeds and
the same generator, and compares it with the 4000-step value on the same seeds.

Run:  python code/eval/budget_analysis.py
Writes: results/budget_sweep_summary.json, results/budget_sweep_summary.md
"""

import glob
import json
import os

import numpy as np
from scipy import stats as sps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(tag, cond):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", f"{tag}_{cond}_4500_*.json"))):
        if "config" in os.path.basename(f):
            continue
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if "test30" in d:
            out[int(d["seed"])] = float(d["test30"]["nmse"])
    return out


def base_4000():
    a, b = {}, {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "robust_R6", "runs",
                                           "R6_s*", "test_results.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        kind = os.path.basename(os.path.dirname(f)).split("_", 2)[2]
        if kind == "A":
            a[int(d["seed"])] = float(d["test30"]["nmse"])
        elif kind == "clip":
            b[int(d["seed"])] = float(d["test30"]["nmse"])
    return a, b


def paired(const, text):
    seeds = sorted(set(const) & set(text))
    c = np.array([const[s] for s in seeds])
    t = np.array([text[s] for s in seeds])
    g = (c - t) / c * 100.0
    n = len(seeds)
    sd = g.std(ddof=1) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    tc = sps.t.ppf(0.975, n - 1) if n > 1 else float("nan")
    p = 2 * (1 - sps.t.cdf(abs(g.mean() / se), n - 1)) if n > 1 else float("nan")
    return dict(seeds=seeds, n=n, const_mean=float(c.mean()), text_mean=float(t.mean()),
                gain=float(g.mean()), sd_sample=float(sd),
                ci=[float(g.mean() - tc * se), float(g.mean() + tc * se)],
                dz=float(g.mean() / sd) if sd > 0 else float("nan"), p=float(p),
                per_run={int(s): float(x) for s, x in zip(seeds, g)})


def main():
    a4, b4 = base_4000()
    rows = {}
    rows["4000"] = paired(a4, b4)
    for steps in (8000, 16000):
        tag = f"BUD{steps}"
        a, b = load(tag, "A"), load(tag, "B")
        if not a or not b:
            print(f"{tag}: runs not found, skipped")
            continue
        rows[str(steps)] = paired(a, b)

    out = dict(rows=rows, seed_subset="seeds 0-2 are common to all budgets")
    with open(os.path.join(ROOT, "results", "budget_sweep_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    lines = ["| Steps | seeds | Constant | Text | Gain | 95% CI | $d_z$ | $p$ |",
             "|---|---|---|---|---|---|---|---|"]
    for k in ("4000", "8000", "16000"):
        if k not in rows:
            continue
        r = rows[k]
        lines.append(f"| {k} | {r['n']} | {r['const_mean']:.4f} | {r['text_mean']:.4f} "
                     f"| {r['gain']:.2f}% | [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] "
                     f"| {r['dz']:.2f} | {r['p']:.2e} |")
    # Same three seeds at 4000 steps, for an apples-to-apples comparison.
    sub = paired({s: a4[s] for s in a4 if s in (0, 1, 2)},
                 {s: b4[s] for s in b4 if s in (0, 1, 2)})
    lines.append(f"| 4000 (seeds 0-2 only) | {sub['n']} | {sub['const_mean']:.4f} "
                 f"| {sub['text_mean']:.4f} | {sub['gain']:.2f}% "
                 f"| [{sub['ci'][0]:.2f}, {sub['ci'][1]:.2f}] | {sub['dz']:.2f} "
                 f"| {sub['p']:.2e} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(ROOT, "results", "budget_sweep_summary.md"), "w",
              encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
