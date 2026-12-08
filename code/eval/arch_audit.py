"""Cross-architecture statistical audit.

Produces the seed-level table, the per-scene table, the Holm-corrected primary
tests, the gain difference between architectures with a permutation test, and
the relation between absolute error level and relative gain. Every reported
number in the manuscript is regenerated from these outputs.
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "audit")
ARCHS = {"CVAE": ("robust_R6", "runs"), "CU4": ("CU4", ""), "CU2": ("CU2", "")}


def run_dirs(arch):
    base, sub = ARCHS[arch]
    pat = os.path.join(ROOT, "results", base, sub, "*", "test_results.json")
    return sorted(glob.glob(pat))


def cond_of(j, path):
    if j["cond"] == "A":
        return "constant"
    tag = j.get("emb_tag") or ""
    if not tag:
        d = os.path.basename(os.path.dirname(path))
        tag = ("clip32" if d.endswith("_clip") else
               "struct" if d.endswith("_struct") else
               "rand" if d.endswith("_rand") else "")
    return "text" if tag == "clip32" else ("attr" if tag == "struct" else tag)


def index():
    rows = []
    for arch in ARCHS:
        for p in run_dirs(arch):
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            rows.append(dict(arch=arch, seed=int(j["seed"]), cond=cond_of(j, p),
                             nmse=float(j["test30"]["nmse"]),
                             nmse_med=float(j["test30"].get("nmse_med", np.nan)),
                             ssim=float(j["test30"].get("ssim", np.nan)),
                             params=int(j.get("params", 0)),
                             best_step=int(j.get("best_step", 0)),
                             seconds=float(j.get("seconds", 0)),
                             dir=os.path.dirname(p)))
    return rows


def per_scene(rows, path):
    out = []
    for r in rows:
        if r["cond"] == "rand":
            continue
        d = np.load(os.path.join(r["dir"], "pred.npz"), mmap_mode="r")
        true = d["true"] if "true" in d else d["chi"]
        pred = d["pred"]
        num = ((pred - true) ** 2).reshape(len(pred), -1).sum(1)
        den = (true ** 2).reshape(len(true), -1).sum(1)
        nm = np.real(num / den)
        for i, v in enumerate(nm):
            out.append((r["arch"], r["seed"], r["cond"], i, float(v)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arch", "seed", "condition", "scene", "nmse"])
        w.writerows(out)
    return len(out)


def ci95(v):
    v = np.asarray(v, float)
    n = len(v)
    m, sd = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return float(m), float(sd), float(m - h), float(m + h)


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        run = max(run, val)
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=20000)
    args = ap.parse_args()
    perms = args.perms
    os.makedirs(OUT, exist_ok=True)
    rows = index()

    with open(os.path.join(OUT, "seed_level.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arch", "seed", "cond", "nmse",
                                          "nmse_med", "ssim", "params",
                                          "best_step", "seconds"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    n = per_scene(rows, os.path.join(OUT, "per_scene.csv"))
    print(f"seed rows {len(rows)}, per-scene rows {n}")

    tab = {}
    for arch in ARCHS:
        seeds = sorted({r["seed"] for r in rows if r["arch"] == arch})
        cells = {c: {r["seed"]: r["nmse"] for r in rows
                     if r["arch"] == arch and r["cond"] == c}
                 for c in ("constant", "text", "attr")}
        tab[arch] = dict(seeds=seeds, cells=cells,
                         params=max(r["params"] for r in rows if r["arch"] == arch),
                         seconds=float(np.mean([r["seconds"] for r in rows
                                                if r["arch"] == arch])))
        for s in seeds:
            tab[arch].setdefault("gain", {})
            base = cells["constant"][s]
            for c in ("text", "attr"):
                tab[arch]["gain"].setdefault(c, {})[s] = (base - cells[c][s]) / base * 100

    stats_out = {"table": {}, "primary": [], "delta_gain": {}, "baseline_relation": {}}
    for arch in ARCHS:
        d = tab[arch]
        entry = {"n": len(d["seeds"]), "params": d["params"],
                 "seconds": d["seconds"], "cells": {}}
        for c in ("constant", "text", "attr"):
            v = [d["cells"][c][s] for s in d["seeds"]]
            m, sd, lo, hi = ci95(v)
            entry["cells"][c] = dict(mean=m, sd=sd, ci=[lo, hi])
        for c in ("text", "attr"):
            g = np.array([d["gain"][c][s] for s in d["seeds"]])
            base = np.array([d["cells"]["constant"][s] for s in d["seeds"]])
            cond = np.array([d["cells"][c][s] for s in d["seeds"]])
            t, p = stats.ttest_rel(base, cond)
            m, sd, lo, hi = ci95(g)
            entry[f"gain_{c}"] = dict(mean=m, sd=sd, ci=[lo, hi], t=float(t), p=float(p))
            stats_out["primary"].append(dict(arch=arch, cond=c, t=float(t), p=float(p)))
        if "text" in d["gain"] and "attr" in d["gain"]:
            common = sorted(set(d["gain"]["text"]) & set(d["gain"]["attr"]))
            a1 = np.array([d["cells"]["text"][s] for s in common])
            a2 = np.array([d["cells"]["attr"][s] for s in common])
            t, p = stats.ttest_rel(a1, a2)
            entry["attr_vs_text"] = dict(diff=float((a1 - a2).mean()), t=float(t), p=float(p))
        stats_out["table"][arch] = entry

    pv = [x["p"] for x in stats_out["primary"]]
    adj = holm(pv)
    for x, pa in zip(stats_out["primary"], adj):
        x["p_holm"] = float(pa)

    # gain difference between architectures, Welch plus permutation
    for other in ("CU4", "CU2"):
        for c in ("text", "attr"):
            a = np.array(list(tab[other]["gain"][c].values()))
            b = np.array(list(tab["CVAE"]["gain"][c].values()))
            t, p = stats.ttest_ind(a, b, equal_var=False)
            diff = a.mean() - b.mean()
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            df = (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 2 / (
                (a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) +
                (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
            h = stats.t.ppf(0.975, df) * se
            rng = np.random.default_rng(7)
            pooled = np.concatenate([a, b])
            null = []
            for _ in range(perms):
                rng.shuffle(pooled)
                null.append(pooled[:len(a)].mean() - pooled[len(a):].mean())
            null = np.array(null)
            pperm = float((np.abs(null) >= abs(diff)).mean())
            stats_out["delta_gain"][f"{other}_{c}"] = dict(
                diff=float(diff), ci=[float(diff - h), float(diff + h)],
                welch_t=float(t), welch_p=float(p), perm_p=pperm,
                n=[len(a), len(b)])

    # relation between absolute level and relative gain across all runs
    xs, ys = [], []
    for arch in ARCHS:
        for s in tab[arch]["seeds"]:
            for c in ("text", "attr"):
                xs.append(tab[arch]["cells"]["constant"][s])
                ys.append(tab[arch]["gain"][c][s])
    rho, prho = stats.spearmanr(xs, ys)
    slope, intercept, rr, pp, se = stats.linregress(xs, ys)
    stats_out["baseline_relation"] = dict(rho=float(rho), p=float(prho),
                                          slope=float(slope), r=float(rr),
                                          n=len(xs))

    with open(os.path.join(OUT, "audit_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=1)

    # console report
    for arch in ARCHS:
        e = stats_out["table"][arch]
        print(f"\n{arch}  n={e['n']}  params {e['params']}  {e['seconds']:.0f}s/run")
        for c in ("constant", "text", "attr"):
            q = e["cells"][c]
            print(f"  {c:8s} {q['mean']:.6f} sd {q['sd']:.6f} CI [{q['ci'][0]:.6f},{q['ci'][1]:.6f}]")
        for c in ("text", "attr"):
            g = e["gain_" + c]
            print(f"  gain {c:5s} {g['mean']:+.3f}% CI [{g['ci'][0]:+.3f},{g['ci'][1]:+.3f}] "
                  f"t={g['t']:.2f} p={g['p']:.5f}")
        if "attr_vs_text" in e:
            q = e["attr_vs_text"]
            print(f"  attr-text diff {q['diff']:+.6f} p={q['p']:.3f}")
    print("\nHolm over the four primary tests:")
    for x in stats_out["primary"]:
        print(f"  {x['arch']:5s} {x['cond']:5s} p={x['p']:.5f} -> {x['p_holm']:.5f}")
    print("\nDelta gain:")
    for k, v in stats_out["delta_gain"].items():
        print(f"  {k:10s} {v['diff']:+.3f} pp CI [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] "
              f"welch p={v['welch_p']:.3f} perm p={v['perm_p']:.3f}")
    b = stats_out["baseline_relation"]
    print(f"\nbaseline vs gain: rho {b['rho']:+.3f} p={b['p']:.4f} slope {b['slope']:+.2f} pp per NMSE")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
