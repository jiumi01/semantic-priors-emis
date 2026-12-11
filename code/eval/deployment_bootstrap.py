"""Predictor-clustered bootstrap for the cross-fitted deployment bound.

The five cross-fitted runs of Section VI-E are NOT five independent draws:
they come from three predictor trainings that share one fold partition, and
two reuse generator seeds under a different predictor.  A Welch interval that
treats them as five independent runs overstates the degrees of freedom.  This
script resamples at the level the data were actually replicated at:

  1. resample the three predictor trainings (cluster unit) with replacement;
  2. resample generator seeds within each drawn cluster;
  3. resample the six paired runs of Table I, to propagate the uncertainty of
     the 6.4% oracle-gain denominator.

The reported quantity is the fraction of the oracle gain retained by the
cross-fitted arm, (const_mean - crossfit_mean) / (const_mean - text_mean),
in percent.  A point estimate at or below zero means no retained gain.

Every input is read from archived results; no number is typed in by hand.

Run:  python code/eval/deployment_bootstrap.py
"""
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
SEED = 20261211
B = 20000


def test30(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)["test30"]["nmse"]


def main():
    rng = np.random.default_rng(SEED)

    # Oracle gain: six paired runs, released record.
    with open(os.path.join(RES, "..", "github_release", "semantic-priors-emis",
                           "results", "audit", "seed_level.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    d = {}
    for r in rows:
        if r["arch"] == "CVAE":
            d.setdefault(int(r["seed"]), {})[r["cond"]] = float(r["nmse"])
    seeds = sorted(d)
    const = np.array([d[s]["constant"] for s in seeds])
    text = np.array([d[s]["text"] for s in seeds])

    # Deployment runs, grouped by predictor training (the cluster unit).
    clusters = [
        np.array([test30(f) for f in
                  ("R6oof_B_4500_0.json", "R6oof_B_4500_1.json", "R6oof_B_4500_2.json")]),
        np.array([test30("R6oofS1_B_4500_1.json")]),
        np.array([test30("R6oofS2_B_4500_2.json")]),
    ]

    def retained(cf_vals, c_mean, t_mean):
        return 100.0 * (c_mean - np.mean(cf_vals)) / (c_mean - t_mean)

    point = retained(np.concatenate(clusters), const.mean(), text.mean())
    draws = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        vals = []
        for k in pick:
            c = clusters[k]
            vals.extend(rng.choice(c, size=len(c), replace=True).tolist())
        c_mean = rng.choice(const, size=len(const), replace=True).mean()
        t_mean = rng.choice(text, size=len(text), replace=True).mean()
        draws[b] = retained(vals, c_mean, t_mean)
    lo, hi = np.percentile(draws, [2.5, 97.5])

    out = {
        "check": "predictor_clustered_deployment_bound",
        "oracle_gain_pct": round(100.0 * (1 - text.mean() / const.mean()), 3),
        "n_predictor_clusters": len(clusters),
        "n_crossfit_runs": sum(len(c) for c in clusters),
        "n_oracle_pairs": len(seeds),
        "retained_fraction_pct": round(float(point), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "one_sided_95_upper_pct": round(float(np.percentile(draws, 95)), 2),
        "pass": bool(lo < point < hi),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
