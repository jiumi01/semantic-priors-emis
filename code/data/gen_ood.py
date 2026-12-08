"""Out-of-distribution contrast band: scenes above the training permittivity.

The training distribution stops at eps_r = 1.80. This script builds scenes with
the same geometry, size and loss-tangent distribution but a permittivity between
1.80 and 2.10, so the contrast family lies outside everything the backbone saw.
Captions keep the high-contrast wording the training distribution uses, which is
the strongest statement an operator could make for these targets.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from mom.mom2d import MoM2D
from mom.mom_torch import MoM2DTorch
from data.targets import build_scene
from data.semantics import make_caption

N_GRID, N_TX, N_RX = 64, 16, 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--lo", type=float, default=1.80)
    ap.add_argument("--hi", type=float, default=2.10)
    ap.add_argument("--split", default="ood_test")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    mom = MoM2D(n=N_GRID, n_tx=N_TX, n_rx=N_RX, rx_phase=np.pi / N_RX)
    fwd = MoM2DTorch(mom, dtype=torch.complex64)

    chis, masks, ess, texts, metas = [], [], [], [], []
    for i in range(a.n):
        sc = build_scene(rng, mom.X, mom.Y, mom.h, mom.L,
                         eps_range=(a.lo, a.hi))
        if sc is None:
            continue
        chi, mask, cov, meta = sc
        es = fwd.scattered_field(chi)
        chis.append(chi.reshape(N_GRID, N_GRID))
        masks.append(mask.reshape(N_GRID, N_GRID))
        ess.append(es)
        texts.append(make_caption(meta, mom.L))
        metas.append(meta)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{a.n}", flush=True)

    chi = np.stack(chis)
    es = np.stack(ess)
    out = os.path.join(ROOT, "data")
    np.savez(os.path.join(out, f"{a.split}.npz"),
             chi_re=chi.real.astype(np.float32),
             chi_im=chi.imag.astype(np.float32),
             mask=np.stack(masks),
             es_re=es.real.astype(np.float32),
             es_im=es.imag.astype(np.float32),
             texts=np.array(texts, dtype="<U160"))
    with open(os.path.join(out, f"meta_{a.split}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(n=len(chis), seed=a.seed, grid=N_GRID, n_tx=N_TX, n_rx=N_RX,
                       L=mom.L, k0=mom.k0, r_tx=mom.r_tx, r_rx=mom.r_rx,
                       rx_phase=float(np.pi / N_RX),
                       eps_range=[a.lo, a.hi],
                       samples=[dict(caption=texts[i], **metas[i])
                                for i in range(len(chis))]), f,
                  ensure_ascii=False, indent=0)
    print(f"kept {len(chis)} scenes, eps_r [{a.lo},{a.hi}]")
    print(f"|chi| mean {np.abs(chi).mean():.4f}  max {np.abs(chi).max():.4f}")
    print(f"sample caption: {texts[0]}")


if __name__ == "__main__":
    main()
