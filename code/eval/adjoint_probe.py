"""Adjoint-consistency probe for the receiver operator used in back-projection.

Checks <Gr x, y> = <x, Gr^H y> in the complex inner product, which is the
identity actually required by the back-projection of Sec. II-D.  Reciprocity
(Gr = Gr^T) alone does not establish this identity.

Run: conda run -n wirenet python code/eval/adjoint_probe.py
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from mom.mom2d import MoM2D  # noqa: E402

rng = np.random.default_rng(20261208)
m = MoM2D(n=32, L=2.0, k0=2*np.pi, n_tx=8, n_rx=16, r_tx=2.0, r_rx=2.0)
Gr = m.Gr.astype(np.complex128)                 # (n_rx, Np)

rows = []
for trial in range(5):
    x = rng.standard_normal(Gr.shape[1]) + 1j*rng.standard_normal(Gr.shape[1])
    y = rng.standard_normal(Gr.shape[0]) + 1j*rng.standard_normal(Gr.shape[0])
    lhs = np.vdot(Gr @ x, y)                     # <Gr x, y> = sum(conj(Gr x) y)
    rhs = np.vdot(x, Gr.conj().T @ y)            # <x, Gr^H y> = sum(conj(x) Gr^H y)
    rel = abs(lhs - rhs) / max(abs(lhs), 1e-300)
    rows.append(dict(trial=trial, rel_error=float(rel)))

max_rel = max(r["rel_error"] for r in rows)
out = dict(check="adjoint_identity", operator="Gr", dtype="complex128",
           definition="<Gr x, y> = <x, Gr^H y>", trials=rows,
           max_relative_error=max_rel, passed=max_rel < 1e-10)
print(json.dumps(out, indent=2))
