"""Classical baselines: optimally scaled back-propagation and regularised Born.

Both are computed from the same noisy field the network sees, on the same test
split, with the same complex NMSE. Back-propagation is given a per-sample
complex scale fitted in closed form, so it is the best a linear back-projection
can do rather than a mis-scaled image. Born solves the linearised scattering
equation with conjugate gradients on the normal equations.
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

from data.dataset import ScatteringSet, compute_scale
from data.bp import operators
from eval.metrics import nmse

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def add_noise(es, snr_db, gen):
    p = es.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    sigma = (p / (10.0 ** (snr_db / 10.0))).sqrt() / np.sqrt(2.0)
    return es + sigma * torch.randn(es.shape, generator=gen, device=es.device, dtype=es.dtype)


def bp_complex(es, meta, ref, scale, n_tx=16):
    Gr, Einc, den = operators(meta)
    GRH = torch.from_numpy(np.conj(Gr)).to(DEV)
    EINC = torch.from_numpy(np.conj(Einc)).to(DEV)
    DEN = torch.from_numpy(den).to(DEV)
    if es.shape[1] == 2:
        es = torch.complex(es[:, 0], es[:, 1]) * scale
    num = torch.zeros(es.shape[0], DEN.numel(), dtype=torch.complex64, device=es.device)
    for j in range(n_tx):
        num += EINC[None, :, j] * (es[:, j] @ GRH)
    return (num / DEN[None]) / ref


def scaled_bp(bp, chi):
    """Per-sample complex scale that minimises ||a*bp - chi||."""
    chi = chi.reshape(chi.shape[0], -1)
    num = (torch.conj(bp) * chi).sum(dim=1)
    den = (torch.conj(bp) * bp).sum(dim=1).real.clamp_min(1e-12)
    return num / den


def born(es_mat, chi, Gr, Einc, lam, steps=40, cscale=1.0):
    """Solve (A^H A + lam I) chi = A^H b by CG, one sample at a time."""
    n_rx, Np = Gr.shape
    n_tx = Einc.shape[1]
    diag = (Gr.abs().pow(2).sum(dim=0)) * (Einc.abs().pow(2).sum(dim=1))
    lam_abs = lam * diag.max()
    b = es_mat.reshape(es_mat.shape[0], -1) / cscale
    out = []
    for i in range(es_mat.shape[0]):
        b_i = b[i]
        xs = []

        def A(x):
            x = x.reshape(Np)
            cols = [(Gr @ (x * Einc[:, j])).reshape(-1) for j in range(n_tx)]
            return torch.cat(cols)

        def AH(y):
            y = y.reshape(n_tx, n_rx)
            acc = torch.zeros(Np, dtype=torch.complex64, device=DEV)
            Gh = Gr.conj().T
            for j in range(n_tx):
                acc = acc + (Gh @ y[j]) * torch.conj(Einc[:, j])
            return acc

        x = torch.zeros(Np, dtype=torch.complex64, device=DEV)
        r = AH(b_i)
        p = r.clone()
        rs = (torch.conj(r) * r).real.sum()
        for _ in range(steps):
            Ap = AH(A(p)) + lam_abs * p
            alpha = rs / (torch.conj(p) * Ap).real.sum().clamp_min(1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = (torch.conj(r) * r).real.sum()
            p = r + (rs_new / rs.clamp_min(1e-12)) * p
            rs = rs_new
        out.append(x.cpu())
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--born_n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    scale, _ = compute_scale("train_pool")
    test_ds = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    Gr, Einc, _ = operators(test_ds.meta)
    Gr = torch.from_numpy(Gr).to(DEV)
    Einc = torch.from_numpy(Einc).to(DEV)

    gen = torch.Generator(device=DEV).manual_seed(a.seed + 31)
    bp_p, bp_t = [], []
    chi_all = []
    es_all = []
    n_acc = 0
    for i in range(0, len(test_ds), 64):
        idx = range(i, min(i + 64, len(test_ds)))
        es = torch.stack([test_ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([test_ds[j]["chi"] for j in idx]).to(DEV)
        es = add_noise(es, a.snr, gen)
        bpc = bp_complex(es, test_ds.meta, ref, scale)
        c = torch.complex(chi[:, 0], chi[:, 1])
        s = scaled_bp(bpc, c)
        bp_p.append((s[:, None] * bpc).reshape(-1, 64, 64).cpu())
        bp_t.append(c.cpu())
        if n_acc < a.born_n:
            take = min(len(c), a.born_n - n_acc)
            es_all.append((torch.complex(es[:, 0], es[:, 1]) * scale)[:take])
            chi_all.append(c[:take])
            n_acc += take
    bp_pred = torch.cat(bp_p).numpy()
    bp_true = torch.cat(bp_t).numpy()
    bp_nm = float(nmse(np.stack([bp_pred.real, bp_pred.imag], 1), np.stack([bp_true.real, bp_true.imag], 1)).mean())
    print(f"scaled BP  test{a.snr:.0f} NMSE {bp_nm:.4f}", flush=True)

    res = dict(snr=a.snr, bp=bp_nm, lam=a.lam, born_n=a.born_n)
    if len(es_all):
        es_m = torch.cat(es_all)[:a.born_n]
        c_t = torch.cat(chi_all)[:a.born_n]
        n_tx = Einc.shape[1]

        def fwd_batch(v):
            v = v.reshape(-1)
            return torch.cat([(Gr @ (v * Einc[:, j])).reshape(-1) for j in range(n_tx)])

        cc = c_t.reshape(c_t.shape[0], -1)
        ee = es_m.reshape(es_m.shape[0], -1)
        Ae = torch.stack([fwd_batch(cc[k]) for k in range(cc.shape[0])])
        cscale = float((Ae.conj() * ee).real.sum() / Ae.abs().pow(2).sum())
        print(f"operator scale c {cscale:.4e}", flush=True)
        res["cscale"] = cscale
        x = born(es_m, c_t, Gr, Einc, a.lam, cscale=cscale)
        xr = x.numpy()
        pred = np.stack([xr.real.reshape(c_t.shape), xr.imag.reshape(c_t.shape)], 1)
        true = np.stack([c_t.cpu().numpy().real, c_t.cpu().numpy().imag], 1)
        born_nm = float(nmse(pred, true).mean())
        res["born"] = born_nm
        print(f"Born lam {a.lam} n {a.born_n}: NMSE {born_nm:.4f}", flush=True)

    with open(os.path.join(ROOT, "results", f"classical_test{int(a.snr)}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
