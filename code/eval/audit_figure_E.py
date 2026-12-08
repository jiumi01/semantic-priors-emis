"""Figure E: where the gain lands, and which uncertainty dominates."""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SKILL = r"<SKILL>"
sys.path.insert(0, SKILL)
from ieee_style import apply_ieee_style, fig_ax, save_fig, panel_label, OKABE_ITO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AUD = os.path.join(ROOT, "Statistical_Audit")
OUT = os.path.join(AUD, "04_Figures")

eff = pd.read_csv(os.path.join(AUD, "03_Statistical_Analysis", "scene_level_effects.csv"))
boot = pd.read_csv(os.path.join(AUD, "03_Statistical_Analysis", "scene_bootstrap.csv"))

COL = {"CVAE": OKABE_ITO[0], "CU4": OKABE_ITO[1], "CU2": OKABE_ITO[2]}
MARK = {"Text": "o", "Hand-coded": "s"}
LS = {"Text": "-", "Hand-coded": "--"}

apply_ieee_style(lang="en")
fig, axes = fig_ax("double", height=2.5, nrows=1, ncols=2)

# ------------------------------------------------------------------ (a) strata
ax = axes[0]
order = ["obj_group=single", "obj_group=two", "obj_group=three+"]
xlab = ["1", "2", "3"]
for a in ("CVAE", "CU4", "CU2"):
    for cond in ("Text", "Hand-coded"):
        sub = eff[(eff.architecture == a) & (eff.condition == cond)
                  & (eff.scope.isin(order))].set_index("scope").loc[order]
        ax.plot([0, 1, 2], sub["mean_rel_gain_pct"].values, LS[cond] + MARK[cond],
                color=COL[a], ms=3.6, lw=1.0, label=a if cond == "Text" else None)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(xlab)
ax.set_xlabel("Number of targets in the scene")
ax.set_ylabel("Mean NMSE reduction (%)")
ax.set_ylim(0, 26)
ax.legend(fontsize=6.2, ncol=1, loc="upper right", handlelength=1.8,
          handletextpad=0.4, borderpad=0.2, title="solid: Text\ndashed: HC",
          title_fontsize=5.6)
panel_label(ax, "(a)")

# -------------------------------------------------------------- (b) uncertainty
ax = axes[1]
y = 0
ticks, tlabels = [], []
for a in ("CVAE", "CU4", "CU2"):
    for cond in ("Hand-coded", "Text"):
        r = boot[(boot.architecture == a) & (boot.condition == cond)].iloc[0]
        ax.plot([r.scene_ci_low, r.scene_ci_high], [y, y], color=COL[a], lw=2.6,
                solid_capstyle="butt", alpha=0.55)
        ax.plot([r.twolevel_ci_low, r.twolevel_ci_high], [y, y], color=COL[a], lw=0.9)
        ax.plot(r.point, y, "o", color=COL[a], ms=3.4, zorder=4)
        for v in (r.scene_ci_low, r.scene_ci_high, r.twolevel_ci_low, r.twolevel_ci_high):
            ax.plot([v, v], [y - 0.16, y + 0.16], color=COL[a], lw=0.7)
        ticks.append(y)
        tlabels.append(f"{a} {cond.split('-')[0]}")
        y += 1
ax.set_yticks(ticks)
ax.set_yticklabels(tlabels, fontsize=6.4)
ax.set_xlabel("NMSE reduction (%)")
ax.set_xlim(0, 18)
ax.set_ylim(-0.6, y - 0.4)
ax.invert_yaxis()
ax.plot([], [], color="0.5", lw=2.6, alpha=0.55, label="scene bootstrap")
ax.plot([], [], color="0.5", lw=0.9, label="scene + seed")
ax.legend(fontsize=6, loc="lower right", handlelength=1.8)
panel_label(ax, "(b)")

save_fig(fig, os.path.join(OUT, "Fig_E_scene_level"))
print("wrote Fig_E")
