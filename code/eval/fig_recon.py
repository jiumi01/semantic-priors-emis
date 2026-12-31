"""Figure: reconstruction of three test scenes under four conditions.

Column choice is principled rather than hand-picked: within each target-count
group (1, 2, 3) the scene nearest the median relative change between the
constant and the text condition is drawn.  Both parts of the complex contrast
are shown.  The top four rows are the real part and the bottom four rows are
the imaginary part.  Each part uses one colour scale that is fixed across all
four conditions and all three scenes; the real part is non-negative and the
imaginary part non-positive under the released (absorptive) sign, so the two
scales have different limits and are labelled separately.

The number in each real-part panel is the per-scene real-part NMSE of Eq. (9),
which is the metric a real-part panel can be read against; the complex NMSE of
Eq. (8) is the metric of every table and of the selection rule below.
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
OUT = os.path.join(ROOT, "figs", "fig6_recon.pdf")


def load(run):
    d = np.load(os.path.join(RUNS, run, "pred.npz"))
    return d["pred"], d["true"]


def per_scene_nmse(pred, true):
    p = pred[:, 0] + 1j * pred[:, 1]
    t = true[:, 0] + 1j * true[:, 1]
    return np.sum(np.abs(p - t) ** 2, axis=(1, 2)) / np.maximum(
        np.sum(np.abs(t) ** 2, axis=(1, 2)), 1e-12)


def per_scene_nmse_re(pred, true):
    """Real-part NMSE, Eq. (9) of the manuscript."""
    num = np.sum((pred[:, 0] - true[:, 0]) ** 2, axis=(1, 2))
    den = np.sum(true[:, 0] ** 2, axis=(1, 2))
    return num / np.maximum(den, 1e-12)


def main():
    c_pred, true = load("R6_s0_A")
    t_pred, _ = load("R6_s0_clip")
    h_pred, _ = load("R6_s0_struct")

    n_c = per_scene_nmse(c_pred, true)
    n_t = per_scene_nmse(t_pred, true)
    n_h = per_scene_nmse(h_pred, true)
    r_c = per_scene_nmse_re(c_pred, true)
    r_t = per_scene_nmse_re(t_pred, true)
    r_h = per_scene_nmse_re(h_pred, true)
    rel = (n_c - n_t) / np.maximum(n_c, 1e-12)
    counts = np.array([ndimage.label(true[i, 0] > 0.05)[1] for i in range(len(true))])

    picks = []
    for k in (1, 2, 3):
        idx = np.where(counts == k)[0]
        if len(idx) == 0:
            continue
        med = np.median(rel[idx])
        picks.append(int(idx[np.argmin(np.abs(rel[idx] - med))]))

    rows = [("const", c_pred, r_c), ("text", t_pred, r_t),
            ("hand", h_pred, r_h)]
    labels = [("truth", true, None)] + rows
    ncond = len(labels)
    nrow = 2 * ncond  # real+imag per condition

    # One fixed colour scale per part, shared by all conditions and scenes.
    vmax_re = float(true[:, 0].max())
    vmin_im = float(true[:, 1].min())

    fig = plt.figure(figsize=(3.6, 6.4))
    gs = fig.add_gridspec(nrow + 1, len(picks),
                          height_ratios=[1] * nrow + [0.05],
                          hspace=0.09, wspace=0.07,
                          left=0.105, right=0.985, top=0.965, bottom=0.045)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(len(picks))]
                     for r in range(nrow)])

    for c, i in enumerate(picks):
        for r, (label, data, nm) in enumerate(labels):
            for part in (0, 1):
                rr = 2 * r + part
                ax = axes[rr, c]
                img = data[i, part]
                if part == 0:
                    im = ax.imshow(img, cmap="viridis", vmin=0.0, vmax=vmax_re,
                                   interpolation="nearest")
                else:
                    im = ax.imshow(img, cmap="viridis", vmin=vmin_im, vmax=0.0,
                                   interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4)
                    s.set_color("0.45")
                show_nm = nm[i] if nm is not None else None
                if show_nm is not None and part == 0:
                    ax.text(0.05, 0.09, f"{show_nm:.3f}", transform=ax.transAxes,
                            fontsize=7.2, color="white", ha="left", va="bottom")
                if c == 0:
                    tag = label + (" Re" if part == 0 else " Im")
                    ax.set_ylabel(tag, fontsize=7.0, labelpad=1.0)
                if r == 0 and part == 0:
                    ax.set_title(f"{counts[i]} target" + ("s" if counts[i] > 1 else ""),
                                 fontsize=7.2, pad=2)

        # Two compact colourbars under the columns: real (left col) and imag (right col).
        cax_r = fig.add_subplot(gs[nrow, 0])
        cb_r = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, vmax_re)),
                            cax=cax_r, orientation="horizontal")
        cb_r.ax.tick_params(labelsize=5.6, length=2, pad=1)
        cb_r.set_ticks([0.0, vmax_re]); cb_r.ax.set_xticklabels([f"0", f"{vmax_re:.1f}"])
        cax_i = fig.add_subplot(gs[nrow, -1])
        cb_i = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin_im, 0)),
                            cax=cax_i, orientation="horizontal")
        cb_i.ax.tick_params(labelsize=5.6, length=2, pad=1)
        cb_i.set_ticks([vmin_im, 0.0]); cb_i.ax.set_xticklabels([f"{vmin_im:.2f}", "0"])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=400)
    print("wrote", OUT, "scenes", picks)
    for i in picks:
        print(i, "complex const/text/hand", round(n_c[i], 4), round(n_t[i], 4),
              round(n_h[i], 4), "| real-part", round(r_c[i], 4),
              round(r_t[i], 4), round(r_h[i], 4), "| rel", round(rel[i] * 100, 1))


if __name__ == "__main__":
    main()
