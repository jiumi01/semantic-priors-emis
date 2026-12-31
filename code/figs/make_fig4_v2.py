"""Fig. 4, revision: the support ladder plus masks and reconstructions.

Panel (a) repeats the ladder of make_fig4_resolution.py. Panels (b) and (c)
put the pooled support and the corresponding reconstruction side by side on
one scene, so the reader can see what a cell of lambda/16 is and what the
network does with it. The masks come from the ground truth, so the block
prices the prior a text branch would have to supply.

Scene 978 is used because its per-scene reduction from lambda/8 to lambda/16
(71%) is the median of the test set (70.9%), not because it is favourable.
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patheffects as pe

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, r"C:\Users\up\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\matplotlib\scripts")

from ieee_style import apply_ieee_style, save_fig

RES = os.path.join(ROOT, "results")
SAMPLE = int(os.environ.get("SAMPLE", 978))
K = [8, 16, 32, 64]
LAB = [r"$\lambda/4$", r"$\lambda/8$", r"$\lambda/16$", r"$\lambda/32$"]
K6 = [2, 4, 8, 16, 32, 64]


def nmse(tag):
    p = os.path.join(RES, "robust_R6", "runs", tag, "test_results.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)["test30"]["nmse"]


def seed_stats(k):
    vals = []
    for s in (0, 1, 2):
        p = os.path.join(RES, "R6po%d_A_4500_%d.json" % (k, s))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                vals.append(json.load(f)["test30"]["nmse"])
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def load_mask(idx):
    d = np.load(os.path.join(ROOT, "data", "test.npz"))
    return d["mask"][idx].astype(np.float32)


def pooled(mask, k):
    m = torch.from_numpy(mask.reshape(1, 1, 64, 64))
    return F.avg_pool2d(m, 64 // k).squeeze().numpy()


def load_recon(k, idx):
    d = np.load(os.path.join(RES, "R6po%d_A_4500_0_pred.npz" % k))
    p = d["pred"][idx, 0] + 1j * d["pred"][idx, 1]
    t = d["true"][idx, 0] + 1j * d["true"][idx, 1]
    e = (np.abs(p - t) ** 2).sum() / (np.abs(t) ** 2).sum()
    return np.abs(p), np.abs(t), float(e)


def main():
    apply_ieee_style(lang="en", columns=1)
    base = nmse("R6_s0_A")
    stats = [seed_stats(k) for k in K6]
    vals = [m for m, s, n in stats]
    errs = [0.0] + [s for m, s, n in stats]
    vv = [base] + vals
    xx = np.arange(len(vv))

    H = 2.43
    fig = plt.figure(figsize=(3.5, H))

    ax = fig.add_axes([0.148, 1.67 / H, 0.827, 0.70 / H])
    ax.errorbar(xx, vv, yerr=errs, fmt="-o", color="#0072B2", ms=4.4, lw=1.3,
                mfc="white", mew=1.0, capsize=1.9, elinewidth=0.7, zorder=4)
    ax.axhline(base, color="0.55", ls=(0, (5, 2)), lw=0.8, zorder=2)
    ax.set_ylim(0.0, 0.092)
    ax.set_yticks([0.0, 0.02, 0.04, 0.06, 0.08])
    ax.set_yticklabels(["0", "0.02", "0.04", "0.06", "0.08"], fontsize=8.0)
    ax.set_xticks(xx)
    ax.set_xticklabels(["none", r"$\lambda$", r"$\lambda/2$", r"$\lambda/4$",
                        r"$\lambda/8$", r"$\lambda/16$", r"$\lambda/32$"],
                       fontsize=7.0)
    ax.set_xlim(-0.62, 6.62)
    ax.set_ylabel("Test complex\nNMSE", fontsize=7.8, labelpad=1.2, linespacing=1.05)
    ax.minorticks_off()
    ax.grid(True, axis="y", color="0.93", lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(top=False, right=False, length=2.0, width=0.6, pad=1.5)
    ax.axvspan(4.05, 4.95, color="#D55E00", alpha=0.10, lw=0)
    # labelled by an arrow into open space, so no text sits on the curve
    ax.annotate("3.4-fold drop\nat $\\lambda/16$", xy=(5.0, 0.0205),
                xytext=(5.22, 0.0410), fontsize=6.6, color="#8a3b00",
                ha="left", va="bottom", linespacing=1.02,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#8a3b00",
                                shrinkA=1, shrinkB=3,
                                connectionstyle="arc3,rad=-0.3"))
    for i, v in enumerate(vv):
        ax.annotate("%.4f" % v, xy=(xx[i], v), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.0, color="0.15",
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=6)
    ax.text(0.02, 0.06, "(a)", transform=ax.transAxes, fontsize=9.0, ha="left", va="bottom")

    # (b) and (c): one scene, ground truth and four cell sizes
    mask = load_mask(SAMPLE)
    recon = {k: load_recon(k, SAMPLE) for k in K}
    gt = recon[K[0]][1]
    vmax = max(gt.max(), max(recon[k][0].max() for k in K)) * 1.02
    vmax = float(np.ceil(vmax * 10) / 10)

    x0, pw, gap = 0.068, 0.150, 0.011
    ph = pw * 3.5 / H
    y1 = (1.45 - ph * H) / H
    y2 = y1 - ph - 0.10 / H
    cmap = ListedColormap(["#f4f4f4", "#1f3b57"])

    cols = [None] + K
    for i, k in enumerate(cols):
        x = x0 + i * (pw + gap)
        a = fig.add_axes([x, y1, pw, ph])
        a.imshow(mask if k is None else pooled(mask, k), cmap=cmap, vmin=0, vmax=1,
                 interpolation="nearest", extent=(-1, 1, -1, 1))
        if k is not None:
            step = 2.0 / k * max(1, k // 16)
            for t in np.arange(-1, 1.0001, step):
                a.axvline(t, color="0.78", lw=0.28)
                a.axhline(t, color="0.78", lw=0.28)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.55)
        if k is None:
            a.text(0.05, 0.95, "(b)", transform=a.transAxes, fontsize=8.6,
                   ha="left", va="top", color="0.12",
                   path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    for i, k in enumerate(cols):
        x = x0 + i * (pw + gap)
        a = fig.add_axes([x, y2, pw, ph])
        img = gt if k is None else recon[k][0]
        im = a.imshow(img, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest",
                      extent=(-1, 1, -1, 1))
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.55)
        if k is None:
            a.text(0.05, 0.95, "(c)", transform=a.transAxes, fontsize=8.6,
                   ha="left", va="top", color="white",
                   path_effects=[pe.withStroke(linewidth=2.0, foreground="0.1")])
        else:
            a.text(0.95, 0.05, "%.4f" % recon[k][2], transform=a.transAxes,
                   fontsize=7.2, ha="right", va="bottom", color="white",
                   path_effects=[pe.withStroke(linewidth=2.0, foreground="0.1")])

    for i, k in enumerate(cols):
        x = x0 + i * (pw + gap)
        fig.text(x + pw / 2, y2 - 0.010, "truth" if k is None else LAB[K.index(k)],
                 fontsize=7.6, ha="center", va="top", color="0.12")

    fig.text(0.028, y1 + ph / 2, "support", rotation=90, fontsize=7.0,
             ha="center", va="center", color="0.15")
    fig.text(0.028, y2 + ph / 2, "recon.", rotation=90, fontsize=7.0,
             ha="center", va="center", color="0.15")
    cb = fig.add_axes([x0 + 5 * (pw + gap) + 0.006, y2, 0.012, ph])
    fig.colorbar(im, cax=cb, ticks=[0, vmax / 2, vmax])
    cb.set_yticklabels(["0", "%.1f" % (vmax / 2), "%.1f" % vmax], fontsize=6.4)
    cb.tick_params(length=1.4, width=0.5, pad=1.2)
    cb.set_ylabel(r"$|\chi|$", fontsize=6.8, labelpad=1.4)

    save_fig(fig, os.path.join(ROOT, "figs", os.environ.get("OUT", "fig4_resolution")))

    print("base %.4f" % base)
    for k, (v, s, n) in zip(K6, stats):
        print("k=%2d %.4f +-%.4f n=%d drop %+.1f%%" % (k, v, s, n, 100 * (1 - v / base)))
    print("sample %d  target max %.2f  vmax %.2f" % (SAMPLE, gt.max(), vmax))
    for k in K:
        print("  scene NMSE k=%2d  %.4f" % (k, recon[k][2]))


if __name__ == "__main__":
    main()
