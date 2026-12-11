"""Fig. 3: what each semantic slot contributes.

One slot is destroyed at a time in the caption, the caption is re-encoded by the
same frozen CLIP, re-projected by the same PCA, and the backbone is retrained on
the same 4450 samples for the same 4000 steps. The bar is the mean test-set NMSE
change relative to the intact caption of the same training seed, over three
seeds, with one standard deviation as a whisker, so a positive bar means the
slot carries information the reconstruction uses. The seed-0 validation split is
drawn as an open marker on the same axis as an independent check.
"""

import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, r"C:\Users\up\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\matplotlib\scripts")

from ieee_style import apply_ieee_style, save_fig

RES = os.path.join(ROOT, "results")


def load(tag):
    p = os.path.join(RES, tag + ".json")
    if not os.path.exists(p):
        p = os.path.join(RES, "robust_R6", "runs", tag, "test_results.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    apply_ieee_style(lang="en", columns=1)
    slots = ["count", "loc", "contrast", "shape"]
    labels = ["count", "location", "contrast", "shape"]
    bases = [load(f"R6_s{s}_clip") for s in range(3)]
    b_test = [b["test30"]["nmse"] for b in bases]
    b_val = [b["val"]["nmse"] for b in bases]

    test_m, test_s, val_m = [], [], []
    for s in slots:
        td, vd = [], []
        for k in range(3):
            d = load(f"R6slot_{s}_B_4500_{k}")
            td.append((d["test30"]["nmse"] / b_test[k] - 1.0) * 100.0)
            vd.append((d["val"]["nmse"] / b_val[k] - 1.0) * 100.0)
        test_m.append(float(np.mean(td)))
        test_s.append(float(np.std(td, ddof=1)))
        val_m.append(float(np.mean(vd)))
        print(f"{s:9s} test {np.mean(td):+.2f}% sd {np.std(td, ddof=1):.2f} "
              f"seeds {[round(x, 2) for x in td]}  val {np.mean(vd):+.1f}%")
    test_m, test_s, val_d = np.array(test_m), np.array(test_s), np.array(val_m)

    fig, ax = plt.subplots(figsize=(3.5, 1.95), layout="constrained")
    y = np.arange(len(slots))
    for yi, t, sd in zip(y, test_m, test_s):
        ax.barh(yi, t, height=0.32, color="#0072B2",
                edgecolor="0.25", lw=0.5, zorder=3)
        ax.errorbar(t, yi, xerr=sd, fmt="none", ecolor="0.25", elinewidth=0.8,
                    capsize=2.0, capthick=0.8, zorder=4)
    ax.plot(val_d, y, ls="none", marker="D", ms=3.8, mfc="white", mec="#D55E00",
            mew=0.8, zorder=5)
    # The value sits above the free end of its own bar, clear of the whisker.
    for yi, t in zip(y, test_m):
        ax.annotate(f"{t:+.1f}", xy=(t, yi), xytext=(0, 4.8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.6, color="0.15", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.02", fc="white", ec="none", alpha=0.95))
    for yi, v in zip(y, val_d):
        ax.annotate(f"{v:+.1f}", xy=(v, yi), xytext=(3.0, -2.6), textcoords="offset points",
                    ha="left", va="top", fontsize=6.8, color="#8a3b00", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.9))
    ax.axvline(0, color="0.30", lw=1.0, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_ylim(-0.66, len(slots) - 0.30)
    # Range follows the whiskers, so no error bar is cut by the frame.
    lo = min(t - sd for t, sd in zip(test_m, test_s))
    hi = max(t + sd for t, sd in zip(test_m, test_s))
    ax.set_xlim(lo - 0.30, hi + 0.30)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xlabel("NMSE change when the slot is removed (%)", fontsize=9.0)
    ax.grid(True, axis="x", color="0.93", lw=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(top=False, right=False, which="both")
    ax.plot([], [], marker="s", ms=4.5, mfc="#0072B2", mec="0.25", ls="none",
            label="test, three seeds")
    ax.plot([], [], marker="D", ms=3.8, mfc="white", mec="#D55E00", mew=0.8, ls="none",
            label="validation, three seeds")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, frameon=False,
              handletextpad=0.25, columnspacing=1.2, fontsize=8.2, borderaxespad=0.0)
    save_fig(fig, os.path.join(ROOT, "figs", "fig3_slot_ablation"))
    if os.environ.get("DUMP_GEOM"):
        from dump_geom import dump
        dump(fig, ax, os.path.join(ROOT, "figs", "_geom_fig3.json"))


if __name__ == "__main__":
    main()






