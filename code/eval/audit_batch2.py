"""Batch 2 of the statistical audit: within-architecture gains, paired tests,
cross-architecture Welch contrasts, the difference-in-differences interaction,
TOST equivalence over a grid of candidate bounds, and Holm adjustment.

Every quantity is derived from the seed-level means in
01_Raw_Data/cross_architecture_audit_raw.csv, so the tables and the figures
cannot drift apart. The seed is the unit of replication throughout.
"""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AUD = os.path.join(ROOT, "Statistical_Audit")
RAW = os.path.join(AUD, "01_Raw_Data", "cross_architecture_audit_raw.csv")
OUT = os.path.join(AUD, "03_Statistical_Analysis")
os.makedirs(OUT, exist_ok=True)

C, T, H = "Constant", "Text", "Hand-coded"
ARCHS = ["CVAE", "CU4", "CU2"]

raw = pd.read_csv(RAW)
wide = raw.pivot_table(index=["architecture", "seed"], columns="condition",
                       values="mean_nmse").reset_index()


# ---------------------------------------------------------------- seed gains
def gains(df):
    g = df.copy()
    g["gain_text_pct"] = (g[C] - g[T]) / g[C] * 100.0
    g["gain_hand_pct"] = (g[C] - g[H]) / g[C] * 100.0
    g["diff_text_minus_hand_pct"] = g["gain_text_pct"] - g["gain_hand_pct"]
    return g


seed_tbl = pd.concat([gains(wide[wide.architecture == a]) for a in ARCHS],
                     ignore_index=True)
seed_tbl = seed_tbl[["architecture", "seed", C, T, H, "gain_text_pct",
                     "gain_hand_pct", "diff_text_minus_hand_pct"]]
seed_tbl.columns = ["architecture", "seed", "nmse_constant", "nmse_text",
                    "nmse_hand", "gain_text_pct", "gain_hand_pct",
                    "diff_text_minus_hand_pct"]
seed_tbl.to_csv(os.path.join(OUT, "seed_level_gains.csv"), index=False,
                float_format="%.9f")


# ------------------------------------------------------------- paired tests
def paired(a, b):
    """a and b are paired NMSE arrays; diff = a - b, positive means a worse."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    md, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    t = md / se
    p = 2 * stats.t.sf(abs(t), n - 1)
    crit = stats.t.ppf(0.975, n - 1)
    return dict(n=n, mean_a=a.mean(), mean_b=b.mean(), mean_diff=md,
                ci_low=md - crit * se, ci_high=md + crit * se, t_stat=t,
                df=n - 1, p_value=p, dz=md / sd, se=se)


rows = []
for a in ARCHS:
    d = wide[wide.architecture == a]
    for name, x, y in [("Text vs Constant", T, C),
                       ("Hand-coded vs Constant", H, C),
                       ("Text vs Hand-coded", T, H)]:
        r = paired(d[x], d[y])
        rows.append(dict(architecture=a, comparison=name, n_seeds=r["n"],
                         mean_a=r["mean_a"], mean_b=r["mean_b"],
                         mean_diff=r["mean_diff"], ci_low=r["ci_low"],
                         ci_high=r["ci_high"], t_stat=r["t_stat"], df=r["df"],
                         p_value=r["p_value"], effect_size_dz=r["dz"],
                         note="paired t, two-sided; diff = a - b in NMSE"))
pt = pd.DataFrame(rows)
pt.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False,
          float_format="%.10g")


# --------------------------------------------------- cross-architecture test
def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1)
                                     + (v2 / n2) ** 2 / (n2 - 1))
    t = (m1 - m2) / se
    p = 2 * stats.t.sf(abs(t), df)
    crit = stats.t.ppf(0.975, df)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    g = (m1 - m2) / sp
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return dict(mean_a=m1, mean_b=m2, diff=m1 - m2, se=se, ci_low=(m1 - m2) - crit * se,
                ci_high=(m1 - m2) + crit * se, t=t, df=df, p=p, g=g * j)


def col(a, k):
    return seed_tbl[seed_tbl.architecture == a][k].values


inter = []
pairs = [("CU4", "CVAE"), ("CU2", "CVAE"), ("CU2", "CU4")]
metrics = [("Text gain (pct points)", "gain_text_pct"),
           ("Hand-coded gain (pct points)", "gain_hand_pct"),
           ("Interaction I = G_text - G_hand (pct points)",
            "diff_text_minus_hand_pct")]
for a1, a2 in pairs:
    for label, key in metrics:
        r = welch(col(a1, key), col(a2, key))
        inter.append(dict(contrast=f"{a1} minus {a2}", metric=label,
                          arch_a=a1, arch_b=a2, mean_a=r["mean_a"],
                          mean_b=r["mean_b"], diff=r["diff"],
                          ci_low=r["ci_low"], ci_high=r["ci_high"],
                          welch_t=r["t"], df=r["df"], p_value=r["p"],
                          hedges_g=r["g"],
                          note="independent seeds, Welch; positive favours arch_a"))
it = pd.DataFrame(inter)
it.to_csv(os.path.join(OUT, "interaction_tests.csv"), index=False,
          float_format="%.10g")


# ------------------------------------------------------------ TOST equivalence
def tost_paired(a, b, delta):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    if se == 0:
        return 0.0, 0.0, 0.0
    p_lo = 1 - stats.t.cdf((d.mean() + delta) / se, df)
    p_hi = stats.t.cdf((d.mean() - delta) / se, df)
    crit = stats.t.ppf(0.95, df)
    return max(p_lo, p_hi), d.mean() - crit * se, d.mean() + crit * se


def tost_welch(a, b, delta):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1)
                                     + (v2 / n2) ** 2 / (n2 - 1))
    m = a.mean() - b.mean()
    p_lo = 1 - stats.t.cdf((m + delta) / se, df)
    p_hi = stats.t.cdf((m - delta) / se, df)
    return max(p_lo, p_hi), m - stats.t.ppf(0.95, df) * se, m + stats.t.ppf(0.95, df) * se


eq_rows = []
for delta in (0.5, 1.0, 2.0):
    for a in ("CVAE", "CU4"):
        d = wide[wide.architecture == a]
        gt = col(a, "gain_text_pct")
        gh = col(a, "gain_hand_pct")
        p, lo, hi = tost_paired(gt, gh, delta)
        eq_rows.append(dict(comparison=f"{a}: Text minus Hand-coded gain",
                            contrast_type="paired within architecture",
                            delta_bound=delta,
                            mean_diff=gt.mean() - gh.mean(),
                            ci90_low=lo, ci90_high=hi,
                            p_tost=p, equivalent=bool(p < 0.05),
                            note="paired TOST, seed level"))
    for label, key in [("Text gain", "gain_text_pct"),
                       ("Hand-coded gain", "gain_hand_pct"),
                       ("Interaction I", "diff_text_minus_hand_pct")]:
        p, lo, hi = tost_welch(col("CU4", key), col("CVAE", key), delta)
        eq_rows.append(dict(comparison=f"CU4 minus CVAE: {label}",
                            contrast_type="independent Welch",
                            delta_bound=delta,
                            mean_diff=col("CU4", key).mean() - col("CVAE", key).mean(),
                            ci90_low=lo, ci90_high=hi, p_tost=p,
                            equivalent=bool(p < 0.05),
                            note="Welch TOST, seed level"))
eq = pd.DataFrame(eq_rows)
eq.to_csv(os.path.join(OUT, "equivalence_tests.csv"), index=False,
          float_format="%.10g")


# --------------------------------------------------------------- Holm within
def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


fam_primary = [("CVAE: Text vs Constant", "CVAE", "Text vs Constant"),
               ("CVAE: Hand-coded vs Constant", "CVAE", "Hand-coded vs Constant"),
               ("CU4: Text vs Constant", "CU4", "Text vs Constant"),
               ("CU4: Hand-coded vs Constant", "CU4", "Hand-coded vs Constant")]
fam_secondary = [("CVAE: Text vs Hand-coded", "CVAE", "Text vs Hand-coded"),
                 ("CU4: Text vs Hand-coded", "CU4", "Text vs Hand-coded")]
hrows = []

praw_p = [float(pt[(pt.architecture == a) & (pt.comparison == comp)].p_value.iloc[0])
          for _, a, comp in fam_primary]
adj_p = holm(praw_p)
for (name, a, comp), p0, pa in zip(fam_primary, praw_p, adj_p):
    hrows.append(dict(family="primary",
                      test=name, p_raw=p0, p_holm=pa, reject_0_05=bool(pa < 0.05),
                      effect_size_dz=float(pt[(pt.architecture == a) & (pt.comparison == comp)].effect_size_dz.iloc[0])))

sec_keys = [("CU4 minus CVAE: Text gain", "Text gain (pct points)"),
            ("CU4 minus CVAE: Hand-coded gain", "Hand-coded gain (pct points)"),
            ("CU4 minus CVAE: Interaction", "Interaction I = G_text - G_hand (pct points)")]
sec_items = []
for name, a, comp in fam_secondary:
    sec_items.append((name, float(pt[(pt.architecture == a) & (pt.comparison == comp)].p_value.iloc[0]),
                      float(pt[(pt.architecture == a) & (pt.comparison == comp)].effect_size_dz.iloc[0])))
for nm, k in sec_keys:
    r = it[(it.contrast == "CU4 minus CVAE") & (it.metric == k)].iloc[0]
    sec_items.append((nm, float(r.p_value), float(r.hedges_g)))
adj_s = holm([p for _, p, _ in sec_items])
for (nm, p0, es), pa in zip(sec_items, adj_s):
    hrows.append(dict(family="secondary", test=nm, p_raw=p0, p_holm=pa,
                      reject_0_05=bool(pa < 0.05), effect_size_dz=es))

for a, comp in [("CU2", "Text vs Constant"), ("CU2", "Hand-coded vs Constant"), ("CU2", "Text vs Hand-coded")]:
    r = pt[(pt.architecture == a) & (pt.comparison == comp)].iloc[0]
    hrows.append(dict(family="exploratory", test=f"CU2: {comp}", p_raw=r.p_value,
                      p_holm=np.nan, reject_0_05=False, effect_size_dz=r.effect_size_dz))
for nm, k in [("CU2 minus CVAE: Text gain", "Text gain (pct points)"),
              ("CU2 minus CVAE: Interaction", "Interaction I = G_text - G_hand (pct points)")]:
    r = it[(it.contrast == "CU2 minus CVAE") & (it.metric == k)].iloc[0]
    hrows.append(dict(family="exploratory", test=nm, p_raw=r.p_value, p_holm=np.nan,
                      reject_0_05=False, effect_size_dz=r.hedges_g))

pd.DataFrame(hrows).to_csv(os.path.join(OUT, "holm_adjusted_results.csv"),
                           index=False, float_format="%.10g")


# ------------------------------------------------------------------- console
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print("== paired ==")
    print(pt[["architecture", "comparison", "n_seeds", "mean_diff", "ci_low",
              "ci_high", "t_stat", "df", "p_value", "effect_size_dz"]]
          .to_string(index=False))
    print("\n== interactions ==")
    print(it[["contrast", "metric", "diff", "ci_low", "ci_high", "welch_t",
              "df", "p_value", "hedges_g"]].to_string(index=False))
    print("\n== TOST ==")
    print(eq[["comparison", "delta_bound", "mean_diff", "ci90_low", "ci90_high",
              "p_tost", "equivalent"]].to_string(index=False))
    print("\n== Holm ==")
    print(pd.DataFrame(hrows)[["family", "test", "p_raw", "p_holm", "reject_0_05"]]
          .to_string(index=False))

print("\n== gain summaries ==")
for a in ARCHS:
    s = seed_tbl[seed_tbl.architecture == a]
    print(f"{a}: G_text {s.gain_text_pct.mean():.3f} +/- {s.gain_text_pct.sem():.3f}  "
          f"G_hand {s.gain_hand_pct.mean():.3f} +/- {s.gain_hand_pct.sem():.3f}  "
          f"I {s.diff_text_minus_hand_pct.mean():.3f}")
