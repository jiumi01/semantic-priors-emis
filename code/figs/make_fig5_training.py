"""Training curves: pretraining descends, full-model adaptation diverges.

Panel (a) shows a pretraining run, where the training loss and the validation
error fall together. Panel (b) shows a full-model adaptation run on fifty labels,
where the training loss keeps falling while the validation error climbs. The
contrast between the two panels is the evidence that the adaptation damage is a
displaced solution rather than an unfinished optimization.
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "figs")

PRE = os.path.join(ROOT, "results", "robust_R6", "runs", "R6_s0_A", "metrics.csv")
ADA = os.path.join(ROOT, "results", "HP_A_lr1e-5_s2000_A_50_0_train_log.csv")

C_LOSS = "#4C72B0"
C_VAL = "#D55E00"


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    s = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    val = [float(r["val_nmse"]) for r in rows]
    return s, loss, val


plt.rcParams.update({
    "font.size": 6.5,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75))

for ax, path, title in (
        (axes[0], PRE, "(a) pretraining"),
        (axes[1], ADA, "(b) full-model adaptation")):
    s, loss, val = read(path)
    ax.plot(s, loss, color=C_LOSS, marker="o", ms=2.0, lw=1.0)
    ax.set_xlabel("step")
    ax.set_ylabel("training loss", color=C_LOSS, fontsize=6.5)
    ax.tick_params(axis="y", colors=C_LOSS)
    ax.set_title(title, fontsize=6.5, pad=3)
    ax.set_xticks([2000, 4000] if s[-1] > 2000 else [1000, 2000])
    ax.set_xticklabels([f"{t // 1000}k" for t in
                        ([2000, 4000] if s[-1] > 2000 else [1000, 2000])])

    ax2 = ax.twinx()
    ax2.plot(s, val, color=C_VAL, ls="--", marker="s", ms=2.0, lw=1.0)
    ax2.set_ylabel("validation NMSE", color=C_VAL, fontsize=6.5)
    ax2.tick_params(axis="y", colors=C_VAL)
    if title.startswith("(b)"):
        # the adapted run starts at 0.0688 and its first evaluation is 0.0779;
        # both have to sit inside the axis if the caption quotes them
        ax2.set_ylim(bottom=0.065, top=max(val) * 1.02)

    for a in (ax, ax2):
        a.spines["top"].set_visible(False)

fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig5_training.{ext}"), dpi=400,
                bbox_inches="tight")
print("wrote fig5_training.pdf/.png")
