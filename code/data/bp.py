"""Linear back-propagation images as the network's spatial starting point.

Pooling a 16x32 complex measurement into a 128-d vector throws away the
geometry that the target position is encoded in. Back-projection is the
standard cure: one adjoint application of the measurement operator gives a
blurred but correctly located contrast map at the 64x64 grid, and a U-Net only
has to sharpen it. Back-projection is a fixed linear transform of the measured
field, so the method still takes the measurement as its only input.
"""

import argparse
import os
import sys

import numpy as np
from scipy.special import hankel1

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import load_split, incident_amplitude


def operators(meta):
    n = meta["grid"]
    L = meta["L"]
    k0 = meta["k0"]
    h = L / n
    x = (np.arange(n) - (n - 1) / 2.0) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    n_tx, n_rx = meta["n_tx"], meta["n_rx"]
    at = 2 * np.pi * np.arange(n_tx) / n_tx
    ar = meta.get("rx_phase", 0.0) + 2 * np.pi * np.arange(n_rx) / n_rx
    tx = np.stack([meta["r_tx"] * np.cos(at), meta["r_tx"] * np.sin(at)])
    rx = np.stack([meta["r_rx"] * np.cos(ar), meta["r_rx"] * np.sin(ar)])

    Gr = -0.25j * hankel1(0, k0 * np.hypot(rx[0][:, None] - X[None, :],
                                           rx[1][:, None] - Y[None, :])) * k0 ** 2 * h ** 2
    Einc = np.stack([-0.25j * hankel1(0, k0 * np.hypot(X - tx[0, j], Y - tx[1, j]))
                     for j in range(n_tx)], axis=1)
    den = (np.abs(Gr) ** 2).sum(0) * (np.abs(Einc) ** 2).sum(1)
    return Gr.astype(np.complex64), Einc.astype(np.complex64), den.astype(np.float32)


def bp_batch(es, Gr, Einc, den, bs=256):
    """es (B, n_tx, n_rx) complex -> (B, n, n) complex back-projection.

    The adjoint of the receiver operator is its conjugate transpose, so the
    projection uses conj(Gr), not Gr. Getting this wrong leaves only the
    ring-like sidelobes and destroys the location information.
    """
    B, n_tx, n_rx = es.shape
    Np = Gr.shape[1]
    GrH = np.conj(Gr)
    out = np.empty((B, Np), dtype=np.complex64)
    for i in range(0, B, bs):
        chunk = es[i:i + bs]
        num = np.zeros((len(chunk), Np), dtype=np.complex64)
        for j in range(n_tx):
            num += np.conj(Einc[:, j])[None, :] * (chunk[:, j] @ GrH)
        out[i:i + bs] = num / den[None, :]
    n = int(round(np.sqrt(Np)))
    return out.reshape(B, n, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train_pool,val,test")
    a = ap.parse_args()
    out_dir = os.environ.get("SEM_DATA_DIR") or os.path.join(ROOT, "data")
    ref = None
    for split in a.splits.split(","):
        d, meta = load_split(split)
        es = (d["es_re"] + 1j * d["es_im"]).astype(np.complex64)
        Gr, Einc, den = operators(meta)
        bp = bp_batch(es, Gr, Einc, den)
        if ref is None:
            ref = float(np.percentile(np.abs(bp), 99))
        bp = bp / ref
        np.savez(os.path.join(out_dir, f"bp_{split}.npz"),
                 bp_re=bp.real.astype(np.float32),
                 bp_im=bp.imag.astype(np.float32),
                 ref=np.float32(ref))
        print(f"{split}: bp {bp.shape} |bp| p99 {np.percentile(np.abs(bp),99):.3f} "
              f"max {np.abs(bp).max():.3f} saved (ref {ref:.4f})")

    # visual check: back-projection next to truth
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, _ = load_split("test")
    bp = np.load(os.path.join(out_dir, "bp_test.npz"))
    chi = d["chi_re"] + 1j * d["chi_im"]
    rows, cols = 3, 4
    fig, axes = plt.subplots(rows, cols * 2, figsize=(15, 8.4))
    for k in range(rows * cols):
        ax1 = axes[k // cols, (k % cols) * 2]
        ax2 = axes[k // cols, (k % cols) * 2 + 1]
        b = bp["bp_re"][k] + 1j * bp["bp_im"][k]
        ax1.imshow(np.abs(b), cmap="inferno", vmin=0, vmax=max(1e-3, np.abs(b).max()))
        ax1.set_title(f"#{k} BP |max|={np.abs(b).max():.2f}", fontsize=8)
        ax2.imshow(chi[k].real, cmap="inferno", vmin=0, vmax=0.9)
        ax2.set_title(f"truth |chi|max={np.abs(chi[k]).max():.2f}", fontsize=8)
        for ax in (ax1, ax2):
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("back-projection |chi| vs truth Re(chi)", fontsize=11)
    fig.savefig(os.path.join(ROOT, "figs", "_check_bp.png"), dpi=130, bbox_inches="tight")
    print("wrote figs/_check_bp.png")


if __name__ == "__main__":
    main()
