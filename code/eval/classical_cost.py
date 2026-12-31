"""Wall-clock cost of the regularised Born reference, per test scene.

The paper compares the learned solvers with the regularised Born inversion of
Section IV-B, which is solved by 40 conjugate-gradient steps on the normal
equations.  This script measures the cost of that same reference (same data,
same noise draw, same lam, same operator scaling) so the comparison is not
only in NMSE.  It runs the reference once on the full test split, synchronises
the device, and reports the mean wall clock per scene.

Nothing here is typed in by hand: lam and the scene count are read from the
archived reference record `results/classical_test30.json`.

Run:  python code/eval/classical_cost.py
"""

import json
import os
import sys
import time

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from data.bp import operators
from eval.classical import add_noise, born

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    with open(os.path.join(ROOT, "results", "classical_test30.json"),
              encoding="utf-8") as fh:
        ref = json.load(fh)
    snr = float(ref["snr"])
    lam = float(ref["lam"])
    n_take = int(ref["born_n"])

    scale, _ = compute_scale("train_pool")
    test_ds = ScatteringSet("test", es_scale=scale)
    ref_field = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    Gr, Einc, _ = operators(test_ds.meta)
    Gr = torch.from_numpy(Gr).to(DEV)
    Einc = torch.from_numpy(Einc).to(DEV)

    gen = torch.Generator(device=DEV).manual_seed(0 + 31)
    es_all, chi_all = [], []
    for i in range(0, len(test_ds), 64):
        if sum(len(x) for x in es_all) >= n_take:
            break
        idx = range(i, min(i + 64, len(test_ds)))
        es = torch.stack([test_ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([test_ds[j]["chi"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        take = min(len(idx), n_take - sum(len(x) for x in es_all))
        es_all.append((torch.complex(es[:, 0], es[:, 1]) * scale)[:take])
        chi_all.append(torch.complex(chi[:, 0], chi[:, 1])[:take])
    es_m = torch.cat(es_all)[:n_take]
    c_t = torch.cat(chi_all)[:n_take]

    # same operator scale as the archived run: least squares between the
    # linearised prediction and the measured field on these scenes
    n_tx = Einc.shape[1]

    def fwd_batch(v):
        v = v.reshape(-1)
        return torch.cat([(Gr @ (v * Einc[:, j])).reshape(-1) for j in range(n_tx)])

    cc = c_t.reshape(c_t.shape[0], -1)
    ee = es_m.reshape(es_m.shape[0], -1)
    Ae = torch.stack([fwd_batch(cc[k]) for k in range(cc.shape[0])])
    cscale = float((Ae.conj() * ee).real.sum() / Ae.abs().pow(2).sum())

    # warm up the code path on five scenes, not timed
    born(es_m[:5], c_t[:5], Gr, Einc, lam, cscale=cscale)
    if DEV == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    born(es_m, c_t, Gr, Einc, lam, cscale=cscale)
    if DEV == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    out = {
        "device": DEV,
        "snr": snr,
        "lam": lam,
        "cg_steps": 40,
        "n_scenes": n_take,
        "cscale": cscale,
        "total_s": dt,
        "ms_per_scene": dt / n_take * 1e3,
        "preconditioned": False,
        "multigrid": False,
        "note": ("single-sample CG loop as implemented in eval/classical.py; "
                 "wall clock includes the host copies of the per-scene solution"),
    }
    with open(os.path.join(ROOT, "results", "classical_cost.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
