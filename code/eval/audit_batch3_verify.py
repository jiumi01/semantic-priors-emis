"""Independent re-audit of batch 3.

Three questions the first pass did not answer:

1. The scene strata are built from connected-component counts on the ground
   truth mask. A four-connected and an eight-connected labelling can disagree
   when targets touch. Do the strata, and therefore the stratified gains, move?
2. Do the overall proportions and quartiles reproduce from the per-sample table
   on a separate path?
3. Are the bootstrap intervals stable against the resampling seed and the
   number of replicates?
"""

import os

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AUD = os.path.join(ROOT, "Statistical_Audit")
TAB = os.path.join(AUD, "03_Statistical_Analysis")
DATA = os.path.join(ROOT, "data")

ps = pd.read_csv(os.path.join(AUD, "01_Raw_Data", "cross_architecture_audit_per_sample.csv"))
ps["scene_id"] = ps["scene_id"].str.extract(r"(\d+)").astype(int)
eff = pd.read_csv(os.path.join(TAB, "scene_level_effects.csv"))
boot = pd.read_csv(os.path.join(TAB, "scene_bootstrap.csv"))
z = np.load(os.path.join(DATA, "test.npz"))
mask = z["mask"]

n = mask.shape[0]
n4 = np.zeros(n, int)
n8 = np.zeros(n, int)
for i in range(n):
    n4[i] = ndimage.label(mask[i] > 0)[1]
    n8[i] = ndimage.label(mask[i] > 0, structure=np.ones((3, 3), bool))[1]

fails = []
print("4-connected counts:", pd.Series(n4).value_counts().sort_index().to_dict())
print("8-connected counts:", pd.Series(n8).value_counts().sort_index().to_dict())
disagree = int((n4 != n8).sum())
print("labelling disagreement on", disagree, "of", n, "scenes")

wide = ps.pivot_table(index=["architecture", "seed", "scene_id"],
                      columns="condition", values="nmse").reset_index()
wide["n4"] = wide.scene_id.map(dict(enumerate(n4)))
wide["n8"] = wide.scene_id.map(dict(enumerate(n8)))

# ------------------------------------------------- 1. overall proportions check
worst = 0.0
for _, r in eff[eff.scope == "all"].iterrows():
    d = wide[wide.architecture == r.architecture]
    rel = (d["Constant"] - d[r.condition]) / d["Constant"] * 100
    for key, val in [("improved_frac", (rel > 0).mean()),
                     ("median_rel_gain_pct", rel.median()),
                     ("mean_rel_gain_pct", rel.mean()),
                     ("q25_rel_gain_pct", rel.quantile(0.25)),
                     ("q75_rel_gain_pct", rel.quantile(0.75))]:
        d_ = abs(val - r[key])
        worst = max(worst, d_)
        if d_ > 2e-6:
            fails.append((f"{r.architecture}/{r.condition} {key}", val, r[key], d_))
print("overall recompute, worst |diff|", f"{worst:.2e}")

# --------------------------------------------- 2. strata robustness 4 vs 8 conn
rob = []
for a in ("CVAE", "CU4", "CU2"):
    for cond in ("Text", "Hand-coded"):
        d = wide[wide.architecture == a]
        row = dict(architecture=a, condition=cond)
        for tag, col in (("n4", "n4"), ("n8", "n8")):
            for k, name in ((1, "single"), (2, "two"), (3, "three+")):
                sub = d[d[col] == k] if k < 3 else d[d[col] >= 3]
                rel = (sub["Constant"] - sub[cond]) / sub["Constant"] * 100
                row[f"{tag}_{name}_n"] = len(sub)
                row[f"{tag}_{name}_gain"] = float(rel.mean())
        rob.append(row)
rb = pd.DataFrame(rob)
rb.to_csv(os.path.join(TAB, "scene_label_robustness.csv"), index=False,
          float_format="%.10g")

print("\n== strata under two labellings ==")
with pd.option_context("display.width", 200):
    print(rb[["architecture", "condition", "n4_single_n", "n8_single_n",
              "n4_single_gain", "n8_single_gain", "n4_three+_gain", "n8_three+_gain"]]
          .round(2).to_string(index=False))

# check that the qualitative ordering survives
for _, r in rb.iterrows():
    if not (r["n4_single_gain"] > r["n4_two_gain"] > r["n4_three+_gain"]):
        fails.append((f"monotone 4conn broken {r.architecture}/{r.condition}", 0, 0, 0))
    if not (r["n8_single_gain"] > r["n8_two_gain"] > r["n8_three+_gain"]):
        fails.append((f"monotone 8conn broken {r.architecture}/{r.condition}", 0, 0, 0))

# ------------------------------------------- 3. bootstrap stability, new seed
rng = np.random.default_rng(20261206)
B = 2000
rows = []
for a in ("CVAE", "CU4", "CU2"):
    d = wide[wide.architecture == a]
    seeds = sorted(d.seed.unique())
    for cond in ("Text", "Hand-coded"):
        per_seed = []
        for s in seeds:
            sub = d[d.seed == s]
            rel = ((sub["Constant"] - sub[cond]) / sub["Constant"] * 100).values
            idx = rng.integers(0, len(rel), size=(B, len(rel)))
            per_seed.append(rel[idx].mean(1))
        per_seed = np.vstack(per_seed)
        lo, hi = np.percentile(per_seed.mean(0), [2.5, 97.5])
        old = boot[(boot.architecture == a) & (boot.condition == cond)].iloc[0]
        rows.append(dict(architecture=a, condition=cond,
                         point_new=float(per_seed.mean()), point_old=float(old.point),
                         scene_lo_new=float(lo), scene_lo_old=float(old.scene_ci_low),
                         scene_hi_new=float(hi), scene_hi_old=float(old.scene_ci_high),
                         delta_lo=float(lo - old.scene_ci_low),
                         delta_hi=float(hi - old.scene_ci_high)))
bs = pd.DataFrame(rows)
bs.to_csv(os.path.join(TAB, "scene_bootstrap_stability.csv"), index=False,
          float_format="%.10g")
print("\n== bootstrap stability, new resampling seed ==")
print(bs[["architecture", "condition", "point_old", "point_new",
          "delta_lo", "delta_hi"]].round(4).to_string(index=False))
print("max interval endpoint shift:", f"{bs[['delta_lo','delta_hi']].abs().max().max():.3f}",
      "percentage points")

print("\nchecks failed:", len(fails))
for f in fails[:10]:
    print("  FAIL", f[0], f)
