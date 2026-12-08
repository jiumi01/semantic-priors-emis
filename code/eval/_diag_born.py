"""Diagnose the Born operator: is A(chi_true) ~ Es?"""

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
print("Gr", Gr.shape, Gr.dtype, "Einc", Einc.shape, "den", np.shape(den))
print("|Gr| max/med", Gr.abs().max().item(), Gr.abs().median().item())
print("|Einc| max/med", Einc.abs().max().item(), Einc.abs().median().item())

es = torch.from_numpy(ds.x[:5]).to(DEV)
if es.shape[1] == 2:
    es = torch.complex(es[:, 0], es[:, 1]) * scale
chi = torch.from_numpy(ds.chi[:5, 0] + 1j * ds.chi[:5, 1]).to(DEV).reshape(5, -1)
n_tx = Einc.shape[1]


def A(x):
    return torch.cat([(Gr @ (x * Einc[:, j])).reshape(-1) for j in range(n_tx)])


pred = A(chi[0])
obs = es[0][:, :n_tx * ds.meta["n_rx"]] if es.dim() == 3 else es[0]
print("pred", pred.shape, "obs", obs.reshape(-1).shape)
r = (pred - obs.reshape(-1)).abs().pow(2).sum().sqrt() / obs.abs().pow(2).sum().sqrt()
print("relative residual ||A chi - Es|| / ||Es|| =", float(r))
print("||A chi|| / ||Es|| =", float(pred.abs().pow(2).sum().sqrt() / obs.abs().pow(2).sum().sqrt()))
