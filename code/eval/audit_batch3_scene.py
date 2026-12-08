"""Batch 3, scene-level supplements.

Scene labels come from the ground-truth mask and the true contrast map, never
from the reconstruction quality, so the strata are fixed before the effects are
looked at. Two uncertainties are reported separately: the scene-sampling
interval conditional on the trained model, and a two-level interval that also
resamples the training seeds.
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
raw = pd.read_csv(os.path.join(AUD, "01_Raw_Data", "cross_architecture_audit_raw.csv"))
z = np.load(os.path.join(DATA, "test.npz"))
mask = z["mask"]
chi_re = z["chi_re"]

n_scene = mask.shape[0]
assert len(ps) % n_scene == 0, (len(ps), n_scene)

# --------------------------------------------------------------- scene labels
n_obj = np.zeros(n_scene, dtype=int)
area = np.zeros(n_scene)
compact = np.zeros(n_scene)
dmax = np.zeros(n_scene)
for i in range(n_scene):
    lab, k = ndimage.label(mask[i] > 0)
    n_obj[i] = k
    a = (mask[i] > 0).sum()
    area[i] = a
    if k:
        per = ndimage.sum(mask[i] > 0, lab, range(1, k + 1))
        dmax[i] = np.sqrt(per.max()) if per.size else 0.0
        # mean compactness of the largest blob
        big = np.argmax(per) + 1
        blob = lab == big
        perim = np.logical_xor(blob, ndimage.binary_erosion(blob)).sum()
        compact[i] = 4 * np.pi * blob.sum() / max(perim, 1) ** 2
    else:
        compact[i] = np.nan
contrast = np.array([chi_re[i][mask[i] > 0].mean() if (mask[i] > 0).any() else np.nan
                     for i in range(n_scene)])

labels = pd.DataFrame(dict(scene_id=np.arange(n_scene), n_obj=n_obj, area=area,
                           compact=compact, contrast=contrast))


def tercile(x, names):
    q = np.nanquantile(x, [1 / 3, 2 / 3])
    out = np.full(len(x), names[1], dtype=object)
    out[x <= q[0]] = names[0]
    out[x > q[1]] = names[2]
    return out


labels["obj_group"] = np.where(n_obj <= 1, "single", np.where(n_obj == 2, "two", "three+"))
labels["area_group"] = tercile(area, ["small", "medium", "large"])
labels["contrast_group"] = tercile(contrast, ["low", "mid", "high"])
labels["compact_group"] = tercile(compact, ["irregular", "middle", "compact"])

print("object count distribution:", pd.Series(n_obj).value_counts().sort_index().to_dict())
print("area quantiles:", np.round(np.quantile(area, [0, 1 / 3, 2 / 3, 1]), 1).tolist())
print("contrast quantiles:", np.round(np.nanquantile(contrast, [0, 1 / 3, 2 / 3, 1]), 3).tolist())
print("compact quantiles:", np.round(np.nanquantile(compact, [0, 1 / 3, 2 / 3, 1]), 3).tolist())

# ------------------------------------------------------------------ wide form
ps["scene_id"] = ps["scene_id"].str.extract(r"(\d+)").astype(int)
ps = ps.merge(labels, on="scene_id", how="left")
wide = ps.pivot_table(index=["architecture", "seed", "scene_id"],
                      columns="condition", values="nmse").reset_index()
wide = wide.merge(labels, on="scene_id", how="left")

rows = []
for a in ("CVAE", "CU4", "CU2"):
    d = wide[wide.architecture == a]
    for cond in ("Text", "Hand-coded"):
        gain_abs = d["Constant"] - d[cond]
        gain_rel = gain_abs / d["Constant"] * 100
        rows.append(dict(architecture=a, condition=cond, scope="all",
                         n_scene=len(d),
                         improved_frac=float((gain_abs > 0).mean()),
                         degraded_frac=float((gain_abs < 0).mean()),
                         median_rel_gain_pct=float(gain_rel.median()),
                         q25_rel_gain_pct=float(gain_rel.quantile(0.25)),
                         q75_rel_gain_pct=float(gain_rel.quantile(0.75)),
                         mean_rel_gain_pct=float(gain_rel.mean())))
        for key in ("obj_group", "area_group", "contrast_group", "compact_group"):
            for g in labels[key].dropna().unique():
                sub = d[d[key] == g]
                if not len(sub):
                    continue
                r = (sub["Constant"] - sub[cond]) / sub["Constant"] * 100
                rows.append(dict(architecture=a, condition=cond, scope=f"{key}={g}",
                                 n_scene=len(sub),
                                 improved_frac=float((r > 0).mean()),
                                 degraded_frac=float((r < 0).mean()),
                                 median_rel_gain_pct=float(r.median()),
                                 q25_rel_gain_pct=float(r.quantile(0.25)),
                                 q75_rel_gain_pct=float(r.quantile(0.75)),
                                 mean_rel_gain_pct=float(r.mean())))
# worst-decile scenes by constant NMSE
for a in ("CVAE", "CU4", "CU2"):
    d = wide[wide.architecture == a]
    thr = d.groupby("seed")["Constant"].transform(lambda s: s.quantile(0.9))
    hard = d[d["Constant"] >= thr]
    for cond in ("Text", "Hand-coded"):
        r = (hard["Constant"] - hard[cond]) / hard["Constant"] * 100
        rows.append(dict(architecture=a, condition=cond, scope="hardest_decile",
                         n_scene=len(hard),
                         improved_frac=float((r > 0).mean()),
                         degraded_frac=float((r < 0).mean()),
                         median_rel_gain_pct=float(r.median()),
                         q25_rel_gain_pct=float(r.quantile(0.25)),
                         q75_rel_gain_pct=float(r.quantile(0.75)),
                         mean_rel_gain_pct=float(r.mean())))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(TAB, "scene_level_effects.csv"), index=False,
           float_format="%.10g")

# ------------------------------------------------------------------- bootstrap
rng = np.random.default_rng(0)
B = 2000
boot = []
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
        per_seed = np.vstack(per_seed)          # seeds x B
        scene_ci = np.percentile(per_seed.mean(0), [2.5, 97.5])
        pick = rng.integers(0, len(seeds), size=(B, len(seeds)))
        two = per_seed[pick, np.arange(B)[:, None]].mean(1)
        two_ci = np.percentile(two, [2.5, 97.5])
        boot.append(dict(architecture=a, condition=cond,
                         point=float(per_seed.mean()),
                         scene_ci_low=float(scene_ci[0]), scene_ci_high=float(scene_ci[1]),
                         twolevel_ci_low=float(two_ci[0]), twolevel_ci_high=float(two_ci[1]),
                         n_seeds=len(seeds), n_scene=int(len(d) // len(seeds)),
                         bootstrap=B))
bt = pd.DataFrame(boot)
bt.to_csv(os.path.join(TAB, "scene_bootstrap.csv"), index=False, float_format="%.10g")

with pd.option_context("display.width", 220, "display.max_rows", 200):
    print("\n== overall ==")
    print(out[out.scope == "all"][["architecture", "condition", "improved_frac",
                                   "median_rel_gain_pct", "q25_rel_gain_pct",
                                   "q75_rel_gain_pct", "mean_rel_gain_pct"]].to_string(index=False))
    print("\n== hardest decile ==")
    print(out[out.scope == "hardest_decile"][["architecture", "condition", "improved_frac",
                                              "median_rel_gain_pct", "mean_rel_gain_pct"]].to_string(index=False))
    print("\n== bootstrap ==")
    print(bt.to_string(index=False))

print("\n== by object count (mean rel gain) ==")
sub = out[out.scope.str.startswith("obj_group")]
print(sub.pivot_table(index=["architecture", "scope"], columns="condition",
                      values="mean_rel_gain_pct").round(2).to_string())
print("\n== by contrast tercile (mean rel gain) ==")
sub = out[out.scope.str.startswith("contrast_group")]
print(sub.pivot_table(index=["architecture", "scope"], columns="condition",
                      values="mean_rel_gain_pct").round(2).to_string())
print("\n== by compactness (mean rel gain) ==")
sub = out[out.scope.str.startswith("compact_group")]
print(sub.pivot_table(index=["architecture", "scope"], columns="condition",
                      values="mean_rel_gain_pct").round(2).to_string())
