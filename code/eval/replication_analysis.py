"""Consolidate the multi-seed replications that close the remaining single-run
gaps and audit the noise numbers quoted in Section VIII-A.

Three blocks:
  1. Noise. The six paired pretraining runs evaluated at 30, 20 and 10 dB on
     the same weights. Per-seed gains and the paired widening against 30 dB.
     This replaces the earlier numbers, which came from the frozen-conditioner
     adaptation runs and did not belong to the checkpoint the text describes.
  2. Slot ablation. The destroyed-caption runs now exist for three training
     seeds per slot; each is paired with the intact text run of the same seed.
  3. Sentence-level interventions. The shape-swap runs repeat over six text
     checkpoints and three deployment checkpoints; per-checkpoint recovery is
     read from the saved json files and summarised.
"""

import json
import os
import sys

import numpy as np
from scipy import stats as sps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def jload(*parts):
    p = os.path.join(ROOT, *parts)
    return json.load(open(p, encoding="utf-8"))


def run_json(name):
    p = os.path.join(ROOT, "results", name + ".json")
    if not os.path.exists(p):
        p = os.path.join(ROOT, "results", "robust_R6", "runs", name,
                         "test_results.json")
    return json.load(open(p, encoding="utf-8"))


def paired(x, y):
    x, y = np.asarray(x), np.asarray(y)
    d = x - y
    t, p = sps.ttest_rel(x, y)
    se = d.std(ddof=1) / np.sqrt(len(d))
    tc = sps.t.ppf(0.975, len(d) - 1)
    return dict(mean=float(d.mean()),
                ci=[float(d.mean() - tc * se), float(d.mean() + tc * se)],
                p=float(p), values=[float(v) for v in d])


def report():
    out = {}

    # ---- 1. noise, six paired runs on the same weights ----
    print("== 1. noise, six paired runs ==")
    noise = {}
    for lvl in ("test30", "test20", "test10"):
        a = [run_json(f"R6_s{s}_A")[lvl]["nmse"] for s in range(6)]
        b = [run_json(f"R6_s{s}_clip")[lvl]["nmse"] for s in range(6)]
        g = [(x - y) / x * 100 for x, y in zip(a, b)]
        noise[lvl] = dict(const_mean=float(np.mean(a)), const_sd=float(np.std(a, ddof=1)),
                          text_mean=float(np.mean(b)), text_sd=float(np.std(b, ddof=1)),
                          gain_mean=float(np.mean(g)), gain_sd=float(np.std(g, ddof=1)),
                          gain_values=g)
        print(f"{lvl}  const {np.mean(a):.4f}+-{np.std(a, ddof=1):.4f}  "
              f"text {np.mean(b):.4f}+-{np.std(b, ddof=1):.4f}  "
              f"gain {np.mean(g):.2f}% sd {np.std(g, ddof=1):.2f}")
    base = noise["test30"]["gain_values"]
    for lvl in ("test20", "test10"):
        r = paired(noise[lvl]["gain_values"], base)
        noise[lvl]["widening_vs_30dB"] = r
        print(f"{lvl} widening {r['mean']:+.2f} pts "
              f"[{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] p={r['p']:.4f}")
    out["noise"] = noise

    # ---- 2. slot ablation, three training seeds per slot ----
    print("\n== 2. slot ablation, three seeds ==")
    slots = {}
    intact = {}
    for s in range(3):
        d = run_json(f"R6_s{s}_clip")
        intact[s] = (d["test30"]["nmse"], d["val"]["nmse"])
    for k in ("count", "loc", "contrast", "shape"):
        t_d, v_d = [], []
        for s in range(3):
            d = run_json(f"R6slot_{k}_B_4500_{s}")
            t_d.append((d["test30"]["nmse"] / intact[s][0] - 1.0) * 100.0)
            v_d.append((d["val"]["nmse"] / intact[s][1] - 1.0) * 100.0)
        slots[k] = dict(test_delta=t_d, test_mean=float(np.mean(t_d)),
                        test_sd=float(np.std(t_d, ddof=1)),
                        val_delta=v_d, val_mean=float(np.mean(v_d)))
        print(f"{k:9s} test {np.mean(t_d):+.2f}% sd {np.std(t_d, ddof=1):.2f}  "
              f"vals {[round(x, 2) for x in t_d]}  val {np.mean(v_d):+.2f}%")
    # ordering: shape against each other slot, paired over seeds
    ordres = {}
    for k in ("count", "loc", "contrast"):
        r = paired(slots["shape"]["test_delta"], slots[k]["test_delta"])
        ordres[f"shape_vs_{k}"] = r
        print(f"shape - {k:9s} {r['mean']:+.2f} pts "
              f"[{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] p={r['p']:.4f}")
    out["slot_ablation"] = dict(slots=slots, ordering=ordres)

    # ---- 3. sentence-level interventions, per checkpoint ----
    print("\n== 3. shape-swap replications ==")
    swap = {"text": {}, "deploy": {}}
    for tag, path in [("text", "results/N8_shape_swap_text.json"),
                      ("deploy", "results/N8_shape_swap_deploy.json")]:
        d = jload(path)
        swap[tag]["s0"] = d
        print(f"{tag} s0  R {d['recovery_estfix']['point']:.3f} "
              f"[{d['recovery_estfix']['ci95'][0]:.3f},"
              f"{d['recovery_estfix']['ci95'][1]:.3f}]")
    for s in range(1, 6):
        p = f"results/N8_shape_swap_text_s{s}.json"
        if os.path.exists(os.path.join(ROOT, p)):
            d = jload(p)
            swap["text"][f"s{s}"] = d
            print(f"text s{s} R {d['recovery_estfix']['point']:.3f} "
                  f"[{d['recovery_estfix']['ci95'][0]:.3f},"
                  f"{d['recovery_estfix']['ci95'][1]:.3f}]")
    for s in (1, 2):
        p = f"results/N8_shape_swap_deploy_s{s}.json"
        if os.path.exists(os.path.join(ROOT, p)):
            d = jload(p)
            swap["deploy"][f"s{s}"] = d
            print(f"deploy s{s} R {d['recovery_estfix']['point']:.3f} "
                  f"[{d['recovery_estfix']['ci95'][0]:.3f},"
                  f"{d['recovery_estfix']['ci95'][1]:.3f}]")
    for tag in ("text", "deploy"):
        pts = [d["recovery_estfix"]["point"] for d in swap[tag].values()]
        diffs = [d["estfix - est"]["mean"] for d in swap[tag].values()]
        ps = [d["estfix - est"]["p"] for d in swap[tag].values()]
        swap[tag]["summary"] = dict(
            n_ckpts=len(pts), r_mean=float(np.mean(pts)),
            r_sd=float(np.std(pts, ddof=1)) if len(pts) > 1 else 0.0,
            r_values=[float(x) for x in pts],
            diff_values=[float(x) for x in diffs], p_values=[float(x) for x in ps])
        print(f"{tag}: R mean {np.mean(pts):.3f} "
              f"sd {np.std(pts, ddof=1) if len(pts) > 1 else 0:.3f} over {len(pts)} checkpoints")
    out["shape_swap"] = swap

    p = os.path.join(ROOT, "results", "replication_analysis.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nsaved {p}")


if __name__ == "__main__":
    report()
