# -*- coding: utf-8 -*-
"""Predictor-seed replication aggregation (round 5).

Aggregates caption accuracy across predictor seeds, deployment retention
across (predictor, deployment) seeds, end-to-end U-Net across training
seeds, and prints every number needed for Sec. VII / IX / SI edits.
Read-only; prints PASS-style notes when a file is missing.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def fmt(xs, nd=4):
    return f"{mean(xs):.{nd}f} +/- {sd(xs):.{nd}f}  (n={len(xs)}, raw " + \
           ", ".join(f"{x:.{nd}f}" for x in xs) + ")"


# ---- 1. caption accuracy over predictor seeds -------------------------
acc = {"count": [], "level": [], "shape": [], "cell": []}
for tag in ["caption_est.json", "caption_estS1.json", "caption_estS2.json"]:
    d = load(tag)
    if d is None:
        print(f"[missing] {tag}")
        continue
    a = d["acc"]
    for k in acc:
        acc[k].append(a[k])
    print(f"{tag}: " + " ".join(f"{k} {a[k]:.4f}" for k in ["count", "level", "shape", "cell"]))

print("\n== caption accuracy, predictor-seed mean ==")
for k in ["count", "level", "shape", "cell"]:
    print(f"{k:6s} {fmt(acc[k])}")

# ---- 2. deployment retention -----------------------------------------
CONST = 0.0675  # constant-embedding CVAE reference (six-run mean)
GT = 0.0625     # ground-truth caption path (six-run mean)
print(f"\n== deployment est arm, retention = ({CONST:.4f} - est) / {CONST:.4f} ==")
print(f"reference: const {CONST:.4f}  gt {GT:.4f}  -> gt retention {100*(CONST-GT)/CONST:.1f}%")

est_arms = []      # pooled over all deployment runs
per_pred = {}      # predictor seed -> list of est arms
for s in [0, 1, 2]:
    for ds in [0, 1, 2]:
        name = f"R6est_B_4500_{ds}.json" if s == 0 else f"R6estS{s}_B_4500_{ds}.json"
        d = load(name)
        if d is None:
            continue
        arm = d["test30"]["nmse"]
        est_arms.append(arm)
        per_pred.setdefault(s, []).append(arm)
        print(f"{name}: est {arm:.4f}  retention {100*(CONST-arm)/CONST:.1f}%")

print(f"\nest arm pooled   {fmt(est_arms)}")
print(f"pooled retention {100*(CONST-mean(est_arms))/CONST:.1f}%  (sd of retention {100*sd(est_arms)/CONST:.1f} pt)")
for s, xs in sorted(per_pred.items()):
    print(f"pred seed {s}: est {fmt(xs)}  retention {100*(CONST-mean(xs))/CONST:.1f}%")

# ---- 3. end-to-end U-Net over training seeds -------------------------
# published 0.4501 = e2e20k_0.json (steps=20000), NOT e2e_0.json (4000 steps)
print("\n== end-to-end U-Net (protocol: steps=20000) ==")
e2e = []
for s in [0, 1, 2]:
    d = load(f"e2e20k_{s}.json")
    if d is None:
        print(f"[missing] e2e20k_{s}.json")
        continue
    v = d["test30"]["nmse"]
    e2e.append(v)
    print(f"e2e20k_{s}.json: {v:.4f}")
if e2e:
    print(f"e2e mean         {fmt(e2e)}")

# ---- 4. N3 grouping replication (attr_groups_estS*) -------------------
print("\n== N3 grouping (attr_groups) ==")
for tag in ["N3_attr_groups.json", "attr_groups_estS1.json", "attr_groups_estS2.json"]:
    d = load(tag)
    if d is None:
        print(f"[missing] {tag}")
        continue
    print(f"{tag}: " + json.dumps(d, ensure_ascii=False)[:600])
