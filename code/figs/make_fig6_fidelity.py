"""Fig. 5: shape fidelity controls the caption penalty.

Test NMSE as the mispredicted shape slots of the captions are repaired, one
curve per pretraining seed.  The dotted horizontal line of each colour is that
seed's constant condition.  Reads ``results/caption_fidelity_curve.csv`` and
``results/robust_R6/runs/R6_s{0,1,2}_A/test_results.json``.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ieee_style import apply_ieee_style, save_fig  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figs", "fig6_fidelity")

apply_ieee_style(lang="en", columns=1)
fig, ax = plt.subplots(figsize=(3.5, 2.35), layout="constrained")

COL = ["#0072B2", "#D55E00", "#009E73"]
MK = ["o", "s", "^"]
rows = []
with open(os.path.join(RES, "caption_fidelity_curve.csv")) as f:
    next(f)
    for line in f:
        s, q, m = line.strip().split(",")[:3]
        rows.append((int(s), float(q), float(m)))

for s in (0, 1, 2):
    d = sorted((q, m) for (ss, q, m) in rows if ss == s and q >= 0)
    ax.plot([x[0] for x in d], [x[1] for x in d], marker=MK[s], ms=3.0,
            lw=1.0, color=COL[s])
    con = json.load(open(os.path.join(
        RES, "robust_R6", "runs", f"R6_s{s}_A", "test_results.json")))["test30"]["nmse"]
    ax.axhline(con, color=COL[s], ls=(0, (1, 1.5)), lw=0.7)

ax.set_xlabel("Fraction of mispredicted shape slots repaired")
ax.set_ylabel("Test complex NMSE")
ax.set_xlim(-0.03, 1.03)
ax.grid(axis="y", lw=0.3, alpha=0.4)
ax.set_axisbelow(True)

handles = [Line2D([], [], color=COL[s], marker=MK[s], ms=3.0, lw=1.0,
                  label=f"seed {s}") for s in (0, 1, 2)]
handles.append(Line2D([], [], color="0.35", ls=(0, (1, 1.5)), lw=0.7,
                      label="constant"))
ax.legend(handles=handles, loc="upper right", ncol=2, fontsize=6.2,
          handlelength=1.4, columnspacing=0.8, handletextpad=0.3,
          borderaxespad=0.2)

save_fig(fig, OUT)
print("wrote", OUT)
