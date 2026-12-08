"""Cross-architecture statistics over seed-level test errors.

The unit of replication is the training seed. Conditions are paired within a
seed, architectures are compared on the gain relative to their own constant
baseline, because the two decoders reach different absolute levels.
"""

import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(dirname):
    out = {}
    sub = "runs" if dirname == "robust_R6" else ""
    pat = os.path.join(ROOT, "results", dirname, sub, "*", "test_results.json")
    for p in sorted(glob.glob(pat)):
        with open(p, encoding="utf-8") as f:
            j = json.load(f)
        tag = j.get("emb_tag") or "null"
        if tag == "null" and j["cond"] != "A":
            base = os.path.basename(os.path.dirname(p))
            tag = ("clip32" if base.endswith("_clip") else
                   "struct" if base.endswith("_struct") else
                   "rand" if base.endswith("_rand") else "null")
        key = "A" if j["cond"] == "A" else tag
        out.setdefault(key, {})[int(j["seed"])] = float(j["test30"]["nmse"])
    return out


def ci(vals):
    vals = np.asarray(vals, float)
    n = len(vals)
    m, sd = float(vals.mean()), float(vals.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return m, sd, h


def report(name, d):
    print(f"\n== {name} ==")
    res = {}
    for k in ("A", "clip32", "struct"):
        if k not in d:
            continue
        seeds = sorted(d[k])
        m, sd, h = ci([d[k][s] for s in seeds])
        res[k] = dict(mean=m, sd=sd, ci95=[m - h, m + h], n=len(seeds),
                      seeds=seeds)
        print(f"{k:8s} {m:.4f} sd {sd:.4f} CI [{m-h:.4f},{m+h:.4f}] n={len(seeds)}")
    for k in ("clip32", "struct"):
        if k not in d or "A" not in d:
            continue
        seeds = sorted(set(d[k]) & set(d["A"]))
        a = np.array([d["A"][s] for s in seeds])
        b = np.array([d[k][s] for s in seeds])
        t, p = stats.ttest_rel(a, b)
        g = (a - b) / a * 100.0
        gm, gsd, gh = ci(g)
        res[k]["gain"] = dict(mean=float(gm), sd=float(gsd),
                              ci95=[float(gm - gh), float(gm + gh)],
                              t=float(t), p=float(p), n=len(seeds))
        print(f"  gain {gm:+.2f}% sd {gsd:.2f} CI [{gm-gh:+.2f},{gm+gh:+.2f}] "
              f"t={t:.2f} p={p:.4f}")
    if "clip32" in d and "struct" in d:
        seeds = sorted(set(d["clip32"]) & set(d["struct"]))
        a = np.array([d["clip32"][s] for s in seeds])
        b = np.array([d["struct"][s] for s in seeds])
        t, p = stats.ttest_rel(a, b)
        print(f"  struct vs clip32: diff {(a-b).mean():+.4f} t={t:.2f} p={p:.3f}")
        res["struct_minus_clip"] = dict(diff=float((a - b).mean()),
                                        t=float(t), p=float(p), n=len(seeds))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="CU4,robust_R6")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "CU_summary.json"))
    a = ap.parse_args()
    res = {}
    for name in a.sets.split(","):
        res[name] = report(name, load(name))

    # interaction: gain difference between architectures on the common seeds
    if "CU4" in res and "robust_R6" in res:
        for k in ("clip32", "struct"):
            g1 = res["CU4"].get(k, {}).get("gain")
            g2 = res["robust_R6"].get(k, {}).get("gain")
            if g1 and g2:
                d = g1["mean"] - g2["mean"]
                print(f"\ndelta gain {k}: {d:+.2f} pp "
                      f"(CU4 {g1['mean']:+.2f} vs R6 {g2['mean']:+.2f})")
                res[f"delta_gain_{k}"] = d
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
