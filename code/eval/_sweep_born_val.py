"""Choose the Born regularisation on the validation split, not on the test split.

The letter quotes a Born NMSE on the test set. If the Tikhonov weight was
tuned by looking at test data, that number is optimistic. This script sweeps
the weight on the validation split and prints the ordering, so the value used
in the letter can be justified as a validation choice.
"""
import json
import os
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale  # noqa: E402
from data.bp import operators  # noqa: E402
from eval.classical import add_noise, born  # noqa: E402
from eval.metrics import nmse  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_VAL = 120
LAMS = [2.5, 4.0, 8.0, 16.0]

scale, _ = compute_scale("train_pool")
ds = ScatteringSet("val", es_scale=scale)
Gr, Einc, _ = operators(ds.meta)
Gr = torch.from_numpy(Gr).to(DEV)
Einc = torch.from_numpy(Einc).to(DEV)

gen = torch.Generator(device=DEV).manual_seed(77)
es = torch.stack([ds[j]["es"] for j in range(N_VAL)]).to(DEV)
chi = torch.stack([ds[j]["chi"] for j in range(N_VAL)]).to(DEV)
es = add_noise(es, 30.0, gen)
es_m = (torch.complex(es[:, 0], es[:, 1]) * scale)
c_t = torch.complex(chi[:, 0], chi[:, 1])


def fwd_batch(v):
    v = v.reshape(-1)
    return torch.cat([(Gr @ (v * Einc[:, j])).reshape(-1) for j in range(Einc.shape[1])])


cc = c_t.reshape(c_t.shape[0], -1)
ee = es_m.reshape(es_m.shape[0], -1)
Ae = torch.stack([fwd_batch(cc[k]) for k in range(cc.shape[0])])
cscale = float((Ae.conj() * ee).real.sum() / Ae.abs().pow(2).sum())

out = {}
true = np.stack([c_t.cpu().numpy().real, c_t.cpu().numpy().imag], 1)
for lam in LAMS:
    x = born(es_m, c_t, Gr, Einc, lam, cscale=cscale).numpy()
    pred = np.stack([x.real.reshape(c_t.shape), x.imag.reshape(c_t.shape)], 1)
    v = float(nmse(pred, true).mean())
    out[lam] = v
    print(f"val lam {lam}: NMSE {v:.4f}", flush=True)

best = min(out, key=out.get)
print(f"best lam on validation: {best} at {out[best]:.4f}", flush=True)
json.dump({"n_val": N_VAL, "cscale": cscale, "sweep": out, "best": best},
          open(os.path.join(ROOT, "results", "born_lam_sweep_val_vhi.json"), "w"), indent=1)


