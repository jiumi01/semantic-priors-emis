"""Complex NMSE for the three targets in Fig. 2, with |.|^2 rather than z^2.

The first version of fig2_complex_nmse.py squared the complex difference, which
cancels rather than measures. This recomputes it properly, checks the three
samples against the Fig. 2 real-part labels, and reports the full-test means of
the three runs so the columns can be tied back to Table I.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
PICKS = [553, 253, 822]
RUNS = {"constant": "nsc_A_50_0_pred.npz",
        "frozen_text": "nsc_B_50_0_pred.npz",
        "support_lam16": "po32_A_4500_0_pred.npz"}

true = np.load(os.path.join(RES, RUNS["constant"]))["true"]
rows, full = [], {}
for key, fn in RUNS.items():
    pred = np.load(os.path.join(RES, fn))["pred"]
    pt = pred.astype(np.complex64)
    tt = true.astype(np.complex64)
    pt = pt[:, 0] + 1j * pt[:, 1]
    tt = tt[:, 0] + 1j * tt[:, 1]
    cplx = (np.abs(pt - tt) ** 2).sum(axis=(1, 2)) / (np.abs(tt) ** 2).sum(axis=(1, 2))
    real = ((pred[:, 0] - true[:, 0]) ** 2).sum(axis=(1, 2)) / (true[:, 0] ** 2).sum(axis=(1, 2))
    full[key] = float(cplx.mean())
    for s, c_val, r_val in zip(PICKS, cplx[PICKS], real[PICKS]):
        rows.append({"sample": s, "condition": key,
                     "complex_nmse": float(c_val), "real_part_nmse": float(r_val)})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "fig2_complex_nmse.csv"), index=False)
print(df.pivot(index="sample", columns="condition",
               values=["complex_nmse", "real_part_nmse"]).round(3).to_string())
print("\nfull-test mean complex NMSE:")
for k, v in full.items():
    print(f"  {k}: {v:.4f}")
