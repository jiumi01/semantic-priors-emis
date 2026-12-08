"""Figures for the statistical audit. Four panels, all from the batch-2 tables."""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

SKILL = r"<SKILL>"
sys.path.insert(0, SKILL)
from ieee_style import apply_ieee_style, fig_ax, save_fig, panel_label, OKABE_ITO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AUD = os.path.join(ROOT, "Statistical_Audit")
OUT = os.path.join(AUD, "04_Figures")
os.makedirs(OUT, exist_ok=True)

seed = pd.read_csv(os.path.join(AUD, "03_Statistical_Analysis", "seed_level_gains.csv"))
inter = pd.read_csv(os.path.join(AUD, "03_Statistical_Analysis", "interaction_tests.csv"))

CONDS = ["nmse_constant", "nmse_text", "nmse_hand"]
XL = ["Constant", "Text", "Hand-coded"]
ARCHS = ["CVAE", "CU4", "CU2"]
COL = {"CVAE": OKABE_ITO[0], "CU4": OKABE_ITO[1], "CU2": OKABE_ITO[2]}

apply_ieee_style(lang="en")

# ---------------------------------------------------------------- Fig A
fig, axes = fig_ax("double", height=2.55, nrows=1, ncols=3, sharey=True)
for ax, a in zip(axes, ARCHS):
    s = seed[seed.architecture == a]
    xs = np.arange(3)
    shades = plt.get_cmap("cividis")(np.linspace(0.15, 0.85, len(s)))
    for (_, r), c in zip(s.iterrows(), shades):
        ax.plot(xs, r[CONDS].values, "-o", color=c, lw=0.7, ms=2.6, alpha=0.85)
    m = s[CONDS].mean().values
    se = s[CONDS].sem().values
    crit = stats.t.ppf(0.975, len(s) - 1)
    ax.errorbar(xs, m, yerr=crit * se, fmt="-s", color="k", lw=1.4, ms=4.2,
                capsize=2.4, elinewidth=0.9, zorder=5, label="mean")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Const.", "Text", "HC"])
    ax.set_title(f"{a} (n={len(s)})", pad=3)
    ax.set_xlim(-0.35, 2.35)
    panel_label(ax, f"({chr(97 + ARCHS.index(a))})")
axes[0].set_ylabel("Complex NMSE")
axes[0].set_ylim(0.055, 0.105)
axes[0].legend(loc="upper left", bbox_to_anchor=(0.02, 0.90))
save_fig(fig, os.path.join(OUT, "Fig_A_seed_level_gains"))

# ---------------------------------------------------------------- Fig B
fig, ax = fig_ax("single", height=2.5)
labels = ["Text", "Hand-coded"]
xpos = np.arange(2)
w = 0.24
for i, a in enumerate(ARCHS):
    s = seed[seed.architecture == a]
    vals, errs = [], []
    for k in ("gain_text_pct", "gain_hand_pct"):
        v = s[k].values
        vals.append(v.mean())
        errs.append(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    ax.bar(xpos + (i - 1) * w, vals, w, yerr=errs, capsize=2.2, color=COL[a],
           edgecolor="k", linewidth=0.4, error_kw=dict(lw=0.8), label=a)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("Gain over constant (%)")
ax.set_ylim(0, 22)
ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.2)
panel_label(ax, "")
save_fig(fig, os.path.join(OUT, "Fig_B_cross_architecture"))

# ---------------------------------------------------------------- Fig C
rows = []
for label, metric in [("CU4-CVAE: Text gain", "Text gain (pct points)"),
                      ("CU4-CVAE: HC gain", "Hand-coded gain (pct points)"),
                      ("CU4-CVAE: interaction", "Interaction I = G_text - G_hand (pct points)"),
                      ("CU2-CVAE: Text gain", "Text gain (pct points)"),
                      ("CU2-CVAE: HC gain", "Hand-coded gain (pct points)"),
                      ("CU2-CVAE: interaction", "Interaction I = G_text - G_hand (pct points)")]:
    arch = label.split("-")[0]
    r = inter[(inter.contrast == f"{arch} minus CVAE") & (inter.metric == metric)].iloc[0]
    rows.append((label, r["diff"], r["ci_low"], r["ci_high"], arch))

fig, ax = fig_ax("1.5", height=2.6)
ax.axvspan(-1.0, 1.0, color="0.85", zorder=0)
ax.axvline(0, color="k", lw=0.7)
for i, (lab, d, lo, hi, arch) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([lo, hi], [y, y], color=COL[arch], lw=1.2)
    ax.plot(d, y, "o", color=COL[arch], ms=4.5)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
ax.set_xlabel("Difference in gain (percentage points)")
ax.set_xlim(-12, 12)
ax.set_ylim(-0.6, len(rows) - 0.2)
ax.text(0, 1.015, r"equivalence band, $\Delta=1$", transform=ax.get_xaxis_transform(),
        ha="center", va="bottom", fontsize=6.5, color="0.3")
panel_label(ax, "")
save_fig(fig, os.path.join(OUT, "Fig_C_equivalence_CI"))

# ---------------------------------------------------------------- Fig D
fig, ax = fig_ax("single", height=2.4)
s = seed[seed.architecture == "CU2"]
xs = np.arange(3)
for (_, r), c in zip(s.iterrows(), plt.get_cmap("cividis")(np.linspace(0.2, 0.8, len(s)))):
    ax.plot(xs, r[CONDS].values, "-o", color=c, lw=0.8, ms=3.2, alpha=0.9)
m = s[CONDS].mean().values
se = s[CONDS].sem().values
crit = stats.t.ppf(0.975, len(s) - 1)
ax.errorbar(xs, m, yerr=crit * se, fmt="-s", color="k", lw=1.5, ms=4.4,
            capsize=2.6, elinewidth=0.9, zorder=5)
ax.set_xticks(xs)
ax.set_xticklabels(["Const.", "Text", "Hand-coded"])
ax.set_ylabel("Complex NMSE")
ax.set_xlim(-0.3, 2.3)
save_fig(fig, os.path.join(OUT, "Fig_D_CU2_exploratory"))

print("figures written to", OUT)
