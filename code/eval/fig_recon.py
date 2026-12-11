"""Figure: reconstruction of three test scenes under four conditions.

Column choice is principled rather than hand-picked: within each target-count
group (1, 2, 3) the scene nearest the median relative change between the
constant and the text condition is drawn. Panels show the real part of the
contrast on a common colour scale per column, annotated with the per-scene
complex NMSE.
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scipy import ndimage  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS = os.path.join(ROOT, "results", "robust_R6", "runs")
OUT = os.path.join(ROOT, "paper", "LongPaper", "figs", "fig6_recon.pdf")


def load(run):
    d = np.load(os.path.join(RUNS, run, "pred.npz"))
    return d["pred"], d["true"]


def per_scene_nmse(pred, true):
    p = pred[:, 0] + 1j * pred[:, 1]
    t = true[:, 0] + 1j * true[:, 1]
    return np.sum(np.abs(p - t) ** 2, axis=(1, 2)) / np.maximum(
        np.sum(np.abs(t) ** 2, axis=(1, 2)), 1e-12)


def main():
    c_pred, true = load("R6_s0_A")
    t_pred, _ = load("R6_s0_clip")
    h_pred, _ = load("R6_s0_struct")

    n_c = per_scene_nmse(c_pred, true)
    n_t = per_scene_nmse(t_pred, true)
    n_h = per_scene_nmse(h_pred, true)
    rel = (n_c - n_t) / np.maximum(n_c, 1e-12)
    counts = np.array([ndimage.label(true[i, 0] > 0.05)[1] for i in range(len(true))])

    picks = []
    for k in (1, 2, 3):
        idx = np.where(counts == k)[0]
        if len(idx) == 0:
            continue
        med = np.median(rel[idx])
        picks.append(int(idx[np.argmin(np.abs(rel[idx] - med))]))

    rows = [("truth", true, None), ("constant", c_pred, n_c),
            ("text condition", t_pred, n_t), ("hand-coded", h_pred, n_h)]

    fig = plt.figure(figsize=(3.5, 4.05))
    gs = fig.add_gridspec(len(rows) + 1, len(picks),
                          height_ratios=[1, 1, 1, 1, 0.09],
                          hspace=0.10, wspace=0.07,
                          left=0.105, right=0.985, top=0.93, bottom=0.065)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(len(picks))]
                     for r in range(len(rows))])

    for c, i in enumerate(picks):
        vmax = float(true[i, 0].max())
        for r, (label, data, nm) in enumerate(rows):
            ax = axes[r, c]
            im = ax.imshow(data[i, 0], cmap="viridis", vmin=0.0, vmax=vmax,
                           interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5)
                s.set_color("0.4")
            if nm is not None:
                ax.text(0.04, 0.06, f"{nm[i]:.3f}", transform=ax.transAxes,
                        fontsize=7.5, color="white", ha="left", va="bottom")
            if c == 0:
                ax.set_ylabel(label, fontsize=7.5, labelpad=2)
            if r == 0:
                ax.set_title(f"{counts[i]} target" + ("s" if counts[i] > 1 else ""),
                             fontsize=8.0, pad=3)
            if r == len(rows) - 1:
                cax = fig.add_subplot(gs[len(rows), c])
                cb = fig.colorbar(im, cax=cax, orientation="horizontal")
                cb.ax.tick_params(labelsize=7.0, length=2, pad=1)
                cb.set_ticks([0.0, round(vmax, 1)])
                cb.ax.set_xticklabels([f"{0.0:.1f}", f"{vmax:.1f}"])
                for tick, ha in zip(cb.ax.get_xticklabels(), ["left", "right"]):
                    tick.set_ha(ha)

    fig.savefig(OUT, dpi=400)
    print("wrote", OUT, "scenes", picks)
    for i in picks:
        print(i, "const", round(n_c[i], 4), "text", round(n_t[i], 4),
              "hand", round(n_h[i], 4), "rel", round(rel[i] * 100, 1))


if __name__ == "__main__":
    main()
