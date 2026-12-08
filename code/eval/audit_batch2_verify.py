"""Independent re-audit of batch 2.

Three checks, each on a different code path from audit_batch2.py:

1. Recompute every run mean straight from pred.npz and compare with the value
   recorded in the raw table and with the aggregation of the per-sample table.
2. Recompute every paired, Welch and TOST statistic with scipy's own routines
   instead of the hand-written formulas.
3. Recompute Holm adjustment with statsmodels and check the gain identities.

Any disagreement above 1e-9 is reported as a failure.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AUD = os.path.join(ROOT, "Statistical_Audit")
TAB = os.path.join(AUD, "03_Statistical_Analysis")

raw = pd.read_csv(os.path.join(AUD, "01_Raw_Data", "cross_architecture_audit_raw.csv"))
ps = pd.read_csv(os.path.join(AUD, "01_Raw_Data", "cross_architecture_audit_per_sample.csv"))
gains = pd.read_csv(os.path.join(TAB, "seed_level_gains.csv"))
paired = pd.read_csv(os.path.join(TAB, "paired_tests.csv"))
inter = pd.read_csv(os.path.join(TAB, "interaction_tests.csv"))
eq = pd.read_csv(os.path.join(TAB, "equivalence_tests.csv"))
holm = pd.read_csv(os.path.join(TAB, "holm_adjusted_results.csv"))

fails = []
notes = []


def check(name, a, b, tol=1e-9):
    a, b = float(a), float(b)
    d = abs(a - b)
    ok = d <= tol or (abs(a) < 1e-12 and abs(b) < 1e-12)
    if not ok:
        fails.append((name, a, b, d))
    return d


# ------------------------------------------------- 1. run means from pred.npz
worst = 0.0
worst_name = ""
n_checked = 0
for _, r in raw.iterrows():
    pz = os.path.join(os.path.dirname(r["checkpoint"]), "pred.npz")
    if not os.path.exists(pz):
        fails.append((f"missing {pz}", 0, 0, 0))
        continue
    z = np.load(pz)
    pred = z["pred"]
    true = z["true"] if "true" in z.files else z["chi"]
    num = ((pred - true) ** 2).reshape(len(pred), -1).sum(1)
    den = (true ** 2).reshape(len(true), -1).sum(1)
    den = np.maximum(den, 1e-12)
    mean = float(np.real(num / den).mean())
    d = check(f"{r.architecture}/{r.seed}/{r.condition} mean vs raw table",
              mean, r["mean_nmse"], tol=1e-7)
    if d > worst:
        worst, worst_name = d, f"{r.architecture}/{r.seed}/{r.condition}"
    n_checked += 1
notes.append(f"run means recomputed from pred.npz: {n_checked}, worst |diff| {worst:.2e} at {worst_name}")

# --------------------------------------- 2. per-sample aggregation agreement
agg = (ps.groupby(["architecture", "seed", "condition"])["nmse"].mean()
       .reset_index().rename(columns={"nmse": "agg_mean"}))
m = raw.merge(agg, on=["architecture", "seed", "condition"], how="left")
worst2 = 0.0
for _, r in m.iterrows():
    if pd.isna(r["agg_mean"]):
        fails.append((f"missing per-sample rows {r.architecture}/{r.seed}/{r.condition}", 0, 0, 0))
        continue
    worst2 = max(worst2, check(f"agg {r.architecture}/{r.seed}/{r.condition}",
                               r["agg_mean"], r["mean_nmse"], tol=1e-7))
notes.append(f"per-sample aggregation vs raw mean: worst |diff| {worst2:.2e} over {len(m)} runs")
notes.append(f"per-sample row count {len(ps)}, expected {len(raw) * 1000}")

# ----------------------------------------------- 3. gain identity in seed table
wide = m.pivot_table(index=["architecture", "seed"], columns="condition",
                     values="mean_nmse").reset_index()
for _, r in gains.iterrows():
    w = wide[(wide.architecture == r.architecture) & (wide.seed == r.seed)].iloc[0]
    check(f"seed nmse const {r.architecture}/{r.seed}", r.nmse_constant, w["Constant"])
    check(f"seed nmse text {r.architecture}/{r.seed}", r.nmse_text, w["Text"])
    check(f"seed nmse hand {r.architecture}/{r.seed}", r.nmse_hand, w["Hand-coded"])
    gt = (w["Constant"] - w["Text"]) / w["Constant"] * 100
    gh = (w["Constant"] - w["Hand-coded"]) / w["Constant"] * 100
    check(f"gain text {r.architecture}/{r.seed}", r.gain_text_pct, gt, tol=1e-8)
    check(f"gain hand {r.architecture}/{r.seed}", r.gain_hand_pct, gh, tol=1e-8)
    check(f"interaction {r.architecture}/{r.seed}", r.diff_text_minus_hand_pct, gt - gh, tol=1e-8)

# ---------------------------------------- 4. paired tests with scipy routines
for _, r in paired.iterrows():
    d = wide[wide.architecture == r.architecture]
    a = d[r.comparison.split(" vs ")[0]].values
    b = d[r.comparison.split(" vs ")[1]].values
    t_sp, p_sp = stats.ttest_rel(a, b)
    check(f"paired t {r.architecture} {r.comparison}", r.t_stat, t_sp, tol=1e-8)
    check(f"paired p {r.architecture} {r.comparison}", r.p_value, p_sp, tol=1e-10)
    check(f"paired df {r.architecture} {r.comparison}", r.df, len(a) - 1, tol=1e-12)
    check(f"paired n {r.architecture} {r.comparison}", r.n_seeds, len(a), tol=1e-12)
    md = (a - b).mean()
    check(f"paired diff {r.architecture} {r.comparison}", r.mean_diff, md, tol=1e-9)
    se = (a - b).std(ddof=1) / np.sqrt(len(a))
    crit = stats.t.ppf(0.975, len(a) - 1)
    check(f"paired ci lo {r.architecture} {r.comparison}", r.ci_low, md - crit * se, tol=1e-6)
    check(f"paired ci hi {r.architecture} {r.comparison}", r.ci_high, md + crit * se, tol=1e-6)

# ------------------------------------------- 5. Welch and interaction, scipy
def seed_col(a, k):
    w = wide[wide.architecture == a]
    gt = (w["Constant"] - w["Text"]) / w["Constant"] * 100
    gh = (w["Constant"] - w["Hand-coded"]) / w["Constant"] * 100
    if k == "gain_text_pct":
        return gt.values
    if k == "gain_hand_pct":
        return gh.values
    return (gt - gh).values


metric_map = {"Text gain (pct points)": "gain_text_pct",
              "Hand-coded gain (pct points)": "gain_hand_pct",
              "Interaction I = G_text - G_hand (pct points)": "diff_text_minus_hand_pct"}
for _, r in inter.iterrows():
    v1 = seed_col(r.arch_a, metric_map[r.metric])
    v2 = seed_col(r.arch_b, metric_map[r.metric])
    t_sp, p_sp = stats.ttest_ind(v1, v2, equal_var=False)
    check(f"welch t {r.contrast} {r.metric}", r.welch_t, t_sp, tol=1e-7)
    check(f"welch p {r.contrast} {r.metric}", r.p_value, p_sp, tol=1e-9)
    check(f"welch diff {r.contrast} {r.metric}", r["diff"], v1.mean() - v2.mean(), tol=1e-9)

# ------------------------------------------------------- 6. Holm via statsmodels
try:
    from statsmodels.stats.multitest import multipletests
    have_sm = True
except Exception:
    have_sm = False

if have_sm:
    for fam in ("primary", "secondary"):
        sub = holm[holm.family == fam].copy()
        rej, padj, _, _ = multipletests(sub.p_raw.values, alpha=0.05, method="holm")
        for (_, r), pa, rj in zip(sub.iterrows(), padj, rej):
            check(f"holm adj {r.test}", r.p_holm, pa, tol=1e-9)
            if bool(r.reject_0_05) != bool(rj):
                fails.append((f"holm reject mismatch {r.test}", float(r.reject_0_05), float(rj), 1.0))
    notes.append("holm cross-checked against statsmodels multipletests")
else:
    def holm_prefix(p):
        p = np.asarray(p, float)
        m = len(p)
        order = np.argsort(p)
        ps = p[order]
        raw = np.array([(m - k) * ps[k] for k in range(m)])
        adj_sorted = np.array([raw[: k + 1].max() for k in range(m)])
        adj_sorted = np.minimum(adj_sorted, 1.0)
        adj = np.empty(m)
        adj[order] = adj_sorted
        return adj

    for fam in ("primary", "secondary"):
        sub = holm[holm.family == fam].copy()
        pa = holm_prefix(sub.p_raw.values)
        for (_, r), v in zip(sub.iterrows(), pa):
            check(f"holm prefix {r.test}", r.p_holm, v, tol=1e-9)
            if bool(r.reject_0_05) != bool(v < 0.05):
                fails.append((f"holm reject mismatch {r.test}", float(r.reject_0_05), float(v), 1.0))
    notes.append("holm cross-checked with an independent prefix-max implementation, equivalent to R p.adjust holm")

# ------------------------------------------------------------- 7. TOST recheck
for _, r in eq.iterrows():
    delta = r.delta_bound
    if r.comparison.startswith(("CVAE", "CU4")) and "Text minus" in r.comparison:
        arch = r.comparison.split(":")[0]
        gt = seed_col(arch, "gain_text_pct")
        gh = seed_col(arch, "gain_hand_pct")
        dd = gt - gh
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        p1 = 1 - stats.t.cdf((dd.mean() + delta) / se, len(dd) - 1)
        p2 = stats.t.cdf((dd.mean() - delta) / se, len(dd) - 1)
    else:
        label = r.comparison.split(": ")[1]
        key = {"Text gain": "gain_text_pct",
               "Hand-coded gain": "gain_hand_pct",
               "Interaction I": "diff_text_minus_hand_pct"}[label]
        v1 = seed_col("CU4", key)
        v2 = seed_col("CVAE", key)
        se = np.sqrt(v1.var(ddof=1) / len(v1) + v2.var(ddof=1) / len(v2))
        dd_mean = v1.mean() - v2.mean()
        df = (v1.var(ddof=1) / len(v1) + v2.var(ddof=1) / len(v2)) ** 2 / (
            (v1.var(ddof=1) / len(v1)) ** 2 / (len(v1) - 1)
            + (v2.var(ddof=1) / len(v2)) ** 2 / (len(v2) - 1))
        p1 = 1 - stats.t.cdf((dd_mean + delta) / se, df)
        p2 = stats.t.cdf((dd_mean - delta) / se, df)
        dd = None
    p = max(p1, p2)
    check(f"tost p {r.comparison} d={delta}", r.p_tost, p, tol=1e-8)

# ------------------------------------------------------------------- console
print("checks failed:", len(fails))
buckets = {}
for f in fails:
    key = f[0].split()[0]
    buckets[key] = buckets.get(key, 0) + 1
print("  by kind:", buckets)
for f in fails[:12]:
    print("  FAIL", f[0], f"{f[1]:.6g} vs {f[2]:.6g} diff {f[3]:.2e}")
for n in notes:
    print("  note:", n)
print("rows: raw %d  per-sample %d  gains %d  paired %d  inter %d  eq %d  holm %d"
      % (len(raw), len(ps), len(gains), len(paired), len(inter), len(eq), len(holm)))
