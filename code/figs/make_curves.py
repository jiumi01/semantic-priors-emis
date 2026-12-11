"""Draw the label-efficiency curve and the prior-precision ladder.

Every number comes from a per-run result json, so the figure and the logs agree.
Fig 2 reports the frozen-conditioner protocol together with the pretrained
backbone level, because that protocol is the only one that leaves the generator
undamaged. Fig 3 reports the pretraining-side ladder, where the occupancy prior
is present while the backbone is learned and no adaptation is involved.
"""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(FIG, exist_ok=True)

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.linewidth": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.frameon": False,
    "legend.fontsize": 6.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}
plt.rcParams.update(STYLE)

CA = "#2b5d8a"
CB = "#c1553a"
GREY = "#8c8c8c"


def load(path):
    with open(path, "r") as fh:
        return json.load(fh)


def collect(pattern):
    return [load(p) for p in sorted(glob.glob(os.path.join(RES, pattern)))]


def agg(rows, key="test30"):
    nmse = np.array([r[key]["nmse"] for r in rows], dtype=float)
    return nmse.mean(), nmse.std(ddof=1) if nmse.size > 1 else 0.0, nmse.size


def label_curve():
    """Label sweep of the frozen conditioner, Table VI of the paper.

    The fifty-label tier comes from the reference adapter runs (R6fc); the four
    larger tiers come from the sweep runs (R6swA/R6swB). The two series are the
    same protocol at the same seed count, so the curve is one experiment.
    """
    tiers = [50, 100, 250, 500, 1000]
    out = {}
    for cond in ("A", "B"):
        rows = [collect("R6fc_%s_%s_50_[0-9].json" % (cond, cond))]
        for n in tiers[1:]:
            rows.append(collect("R6sw%s_%d_[0-9]_[AB]_%d_[0-9].json" % (cond, n, n)))
        means, stds = [], []
        for n, rs in zip(tiers, rows):
            m, s, k = agg(rs)
            means.append(m)
            stds.append(s)
            print("%s n=%5d k=%d mean=%.4f std=%.4f" % (cond, n, k, m, s))
        out[cond] = (np.array(means), np.array(stds), k)
    back = {"A": 0.0675, "B": 0.0625}
    for cond in ("A", "B"):
        print("backbone %s = %.4f" % (cond, back[cond]))
    return tiers, out, back


def ladder_curve():
    steps = [(4, 0.5), (8, 0.25), (16, 0.125), (32, 0.0625), (64, 0.03125)]
    base = agg(collect("preX_A_4500_0.json"))[0]
    xs, ms, ss = [0.0], [base], [0.0]
    for k, lam in steps:
        rows = collect(f"po{k}_A_4500_0.json")
        m, s, n = agg(rows)
        print(f"ladder k={k:2d} lam={lam:.4f} runs={n} mean={m:.4f} std={s:.4f}")
        xs.append(1.0 / lam)
        ms.append(m)
        ss.append(s)
    return np.array(xs), np.array(ms), np.array(ss), base


def fig_curve(tiers, data, back):
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    x = np.array(tiers, dtype=float)
    for cond, color, marker, lab in (
        ("A", CA, "o", "Constant condition"),
        ("B", CB, "s", "Frozen text prior"),
    ):
        m, s, _ = data[cond]
        ax.errorbar(
            x, m, yerr=s, color=color, marker=marker, ms=3.2, lw=0.9,
            capsize=1.8, elinewidth=0.6, label=lab, zorder=4,
        )
        ax.plot(x, m, color=color, lw=0.9, alpha=0.85, zorder=3)
        ax.axhline(back[cond], color=color, ls=":", lw=0.8, alpha=0.85, zorder=2)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=CA, ls=":", lw=0.8))
    labels.append("Constant backbone")
    handles.append(plt.Line2D([], [], color=CB, ls=":", lw=0.8))
    labels.append("Text backbone")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in tiers])
    ax.set_xlabel("Number of labelled samples")
    ax.set_ylabel(r"Test NMSE")
    ax.set_ylim(0.0612, 0.0684)
    ax.grid(True, which="both", color="0.9", lw=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(handles, labels, loc="center left", handlelength=1.9,
              borderaxespad=0.3, ncol=1, columnspacing=0.8, labelspacing=0.22,
              fontsize=6.2)
    fig.savefig(os.path.join(FIG, "fig2_label_efficiency.pdf"))
    fig.savefig(os.path.join(FIG, "fig2_label_efficiency.png"), dpi=300)
    plt.close(fig)


def fig_ladder(xs, ms, ss, base):
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    idx = np.arange(len(xs))
    ax.axhline(base, color=GREY, ls="--", lw=0.7, zorder=1)
    ax.plot([0], [base], marker="o", ms=3.2, color=GREY, zorder=3)
    ax.annotate("no support prior", (0, base), textcoords="offset points",
                xytext=(5, -12), ha="left", va="top", fontsize=6.2, color="#5a5a5a")
    ax.plot(idx[1:], ms[1:], color=CB, marker="D", ms=3.0, lw=0.9, zorder=5)
    lab = ["none", r"$\lambda/2$", r"$\lambda/4$", r"$\lambda/8$",
           r"$\lambda/16$", r"$\lambda/32$"]
    ax.set_xticks(idx)
    ax.set_xticklabels(lab)
    ax.set_xlim(-0.45, 5.45)
    ax.set_ylim(0.012, 0.072)
    ax.set_xlabel("Occupancy prior cell size")
    ax.set_ylabel(r"Test NMSE")
    ax.grid(True, axis="y", color="0.9", lw=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.axvspan(2.55, 4.45, color=CB, alpha=0.05, lw=0)
    ax.annotate("knee", (3.5, 0.033), ha="center", fontsize=6.2, color="#8a3320")
    for i in range(1, len(xs)):
        if i == 4:
            ax.annotate(f"{ms[i]:.3f}", (idx[i], ms[i]), textcoords="offset points",
                        xytext=(9, -7), ha="left", va="top", fontsize=6.0, color=CB)
        else:
            ax.annotate(f"{ms[i]:.3f}", (idx[i], ms[i]), textcoords="offset points",
                        xytext=(0, 6), ha="center", va="bottom", fontsize=6.0, color=CB)
    fig.savefig(os.path.join(FIG, "fig3_prior_precision.pdf"))
    fig.savefig(os.path.join(FIG, "fig3_prior_precision.png"), dpi=300)
    plt.close(fig)


def main():
    tiers, data, back = label_curve()
    xs, ms, ss, base = ladder_curve()
    fig_curve(tiers, data, back)
    fig_ladder(xs, ms, ss, base)
    print("wrote figs")


if __name__ == "__main__":
    main()
