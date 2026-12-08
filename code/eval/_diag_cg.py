"""Trace CG residuals for the regularised Born solve on one sample."""

import os
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from data.bp import operators

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

scale, _ = compute_scale("train_pool")
ds = ScatteringSet("test", es_scale=scale)
Gr, Einc, den = operators(ds.meta)
Gr = torch.from_numpy(Gr).to(DEV)
Einc = torch.from_numpy(Einc).to(DEV)

es = torch.from_numpy(ds.x[:1]).to(DEV)
es = torch.complex(es[:, 0], es[:, 1]) * scale
chi = torch.from_numpy(ds.chi[:1, 0] + 1j * ds.chi[:1, 1]).to(DEV).reshape(1, -1)
n_tx, n_rx, Np = Einc.shape[1], Gr.shape[0], Gr.shape[1]
b = es.reshape(1, -1)[0]
b = b / b.abs().pow(2).sum().sqrt()  # unit-norm rhs, solution scales linearly


def A(x):
    return torch.cat([(Gr @ (x * Einc[:, j])).reshape(-1) for j in range(n_tx)])


Gh = Gr.conj().T


def AH(y):
    y = y.reshape(n_tx, n_rx)
    acc = torch.zeros(Np, dtype=torch.complex64, device=DEV)
    for j in range(n_tx):
        acc = acc + (Gh @ y[j]) * torch.conj(Einc[:, j])
    return acc


diag = (Gr.abs().pow(2).sum(dim=0)) * (Einc.abs().pow(2).sum(dim=1))
print("diag min/med/max", diag.min().item(), diag.median().item(), diag.max().item())

for rel in [0.0, 1e-4, 1e-2, 1e-1]:
    lam = rel * diag.max()
    x = torch.zeros(Np, dtype=torch.complex64, device=DEV)
    r = AH(b)
    p = r.clone()
    rs = (torch.conj(r) * r).real.sum()
    trace = []
    for k in range(60):
        Ap = AH(A(p)) + lam * p
        denom = (torch.conj(p) * Ap).real.sum()
        alpha = rs / denom.clamp_min(1e-30) if denom > 0 else torch.tensor(0.0)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = (torch.conj(r) * r).real.sum()
        p = r + (rs_new / rs.clamp_min(1e-30)) * p
        rs = rs_new
        if k in (0, 4, 9, 19, 39, 59):
            trace.append((k + 1, float(rs_new.sqrt()), float(x.abs().max())))
    print("rel", rel, "lam", float(lam), "traj", trace)
