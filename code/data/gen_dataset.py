"""Dataset generation for the frozen-semantic-prior letter.

6000 scenes total: 1000 fixed test, 500 validation, 4500 training pool.
Scattered fields are stored clean at float32; noise is applied online so
that the 30 dB training and 20 dB test conditions can be realised from
one copy without duplicating data.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from mom.mom2d import MoM2D
from mom.mom_torch import MoM2DTorch
from data.targets import build_scene
from data.semantics import make_caption

N_GRID = 64
N_TX, N_RX = 16, 32


def build(split, n, seed, out_dir, chi_sign=-1):
    rng = np.random.default_rng(seed)
    mom = MoM2D(n=N_GRID, n_tx=N_TX, n_rx=N_RX, rx_phase=np.pi / N_RX)
    fwd = MoM2DTorch(mom, dtype=torch.complex64)

    chis, masks, covs, ess, texts, metas = [], [], [], [], [], []
    t0 = time.time()
    for i in range(n):
        sc = build_scene(rng, mom.X, mom.Y, mom.h, mom.L, chi_sign=chi_sign)
        if sc is None:
            continue
        chi, mask, cov, meta = sc
        es = fwd.scattered_field(chi)
        chis.append(chi.reshape(N_GRID, N_GRID))
        masks.append(mask.reshape(N_GRID, N_GRID))
        covs.append(cov.reshape(N_GRID, N_GRID))
        ess.append(es)
        texts.append(make_caption(meta, mom.L))
        metas.append(meta)
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{n}  {el:.0f}s  {el/(i+1)*1000:.0f} ms/sample", flush=True)

    chi = np.stack(chis)
    es = np.stack(ess)
    print(f"[{split}] kept {len(chis)}/{n}")

    np.savez(
        os.path.join(out_dir, f"{split}.npz"),
        chi_re=chi.real.astype(np.float32),
        chi_im=chi.imag.astype(np.float32),
        mask=np.stack(masks),
        cov=np.stack(covs),
        es_re=es.real.astype(np.float32),
        es_im=es.imag.astype(np.float32),
        texts=np.array(texts, dtype="<U160"),
    )
    with open(os.path.join(out_dir, f"meta_{split}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(
            n=len(chis), seed=seed, grid=N_GRID, n_tx=N_TX, n_rx=N_RX,
            L=mom.L, k0=mom.k0, r_tx=mom.r_tx, r_rx=mom.r_rx,
            rx_phase=float(np.pi / N_RX),
            samples=[dict(caption=texts[i], **metas[i]) for i in range(len(chis))],
        ), f, ensure_ascii=False, indent=0)

    # audit
    chi_mag = np.abs(chi)
    print(f"[{split}] |chi| max {chi_mag.max():.3f}  mean {chi_mag.mean():.4f}")
    print(f"[{split}] Re(chi) [{chi.real.min():.3f}, {chi.real.max():.3f}]  "
          f"Im(chi) [{chi.imag.min():.3f}, {chi.imag.max():.3f}]")
    eamp = np.abs(es)
    print(f"[{split}] |Es| median {np.median(eamp):.3e}  p99 {np.percentile(eamp, 99):.3e}  "
          f"max {eamp.max():.3e}")
    ntar = np.array([m["n"] for m in metas])
    print(f"[{split}] targets per image: " + "  ".join(
        f"{k}:{(ntar==k).sum()}" for k in (1, 2, 3)))
    print(f"[{split}] elapsed {time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["train_pool", "val", "test", "all"])
    ap.add_argument("--n", type=int, default=0, help="override sample count, for smoke tests")
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    ap.add_argument("--chi_sign", type=int, default=-1, choices=[1, -1],
                    help="-1 = released record (absorptive/passive under -j/4 H0^(1)); +1 = active (emitting) counterpart")
    a = ap.parse_args()
    plan = {"train_pool": (4500, 1001), "val": (500, 1002), "test": (1000, 1003)}
    if a.split != "all":
        plan = {a.split: plan[a.split]}
    for split, (n, seed) in plan.items():
        build(split, a.n or n, seed, a.out, a.chi_sign)


if __name__ == "__main__":
    main()
