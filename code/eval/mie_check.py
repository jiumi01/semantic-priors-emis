"""Closed-form benchmark for the implemented 2D TM forward solver.

What this probe decides
-----------------------
The moment solver assembles G = -j/4 H0^(1)(k0 r) and solves
    (I - k0^2 h^2 G diag(chi)) E = E_inc,     i.e.  E = E_inc + k0^2 int G chi E.
Since (lap + k0^2) [-j/4 H0^(1)] = +delta, that integral equation is equivalent
to
    (lap + k0^2) E = k0^2 chi E      =>      (lap + k0^2 (1 - chi)) E = 0,
so the medium it describes has relative permittivity eps = 1 - chi, not 1 + chi.
This probe tests that statement against an exact solution instead of asserting it.

The exact solution is the eigenfunction (Mie) series for a homogeneous circular
cylinder, evaluated for a trial wavenumber k1 = k0 sqrt(1 + s chi), s = +/-1.
Only one branch can match the solver; the other branch is the falsification
probe.  If both matched, or neither did, the test would carry no information.

Two incident fields are used because the code uses both:
  plane wave   E_inc = exp(+j k0 x)                     (illumination of Sec. II-C)
  line source  E_inc = -j/4 H0^(1)(k0 |rho - rho_s|)    (all generated scenes)

Run:  python code/eval/mie_check.py
"""

import json
import pathlib
import sys

import numpy as np
from scipy.special import jv, jvp, hankel1, h1vp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from mom.mom2d import MoM2D  # noqa: E402

K0 = 2.0 * np.pi
NMAX = 80


# --------------------------------------------------------------------------
# exact solution
# --------------------------------------------------------------------------
def disc(m, radius, chi_value):
    mask = np.hypot(m.X, m.Y) <= radius
    chi = np.zeros(m.Np, dtype=complex)
    chi[mask] = chi_value
    return chi, mask


def mie_series(a, chi_value, b_n, rho, phi, branch):
    """Exact scattered field for k1 = k0 sqrt(1 + branch*chi).

    Solves the two continuity conditions (E and dE/dr) mode by mode.  The
    coefficients are checked independently against the PEC limit
    A_n -> -j^n J_n(k0 a)/H_n(k0 a) as |chi| -> infinity.
    """
    ns = np.arange(-NMAX, NMAX + 1)
    k1 = K0 * np.sqrt(1.0 + branch * chi_value)
    j0, j0p = jv(ns, K0 * a), jvp(ns, K0 * a)
    h0, h0p = hankel1(ns, K0 * a), h1vp(ns, K0 * a)
    j1, j1p = jv(ns, k1 * a), jvp(ns, k1 * a)
    det = (-K0) * h0p * j1 + k1 * j1p * h0
    a_n = (b_n * K0 * j0p * j1 - b_n * k1 * j1p * j0) / det
    return np.sum(a_n * hankel1(ns, K0 * rho[:, None]) * np.exp(1j * ns * phi[:, None]),
                  axis=1)


def b_plane_wave():
    return 1j ** np.arange(-NMAX, NMAX + 1)


def b_line_source(rho_s, theta_s):
    ns = np.arange(-NMAX, NMAX + 1)
    return -0.25j * hankel1(ns, K0 * rho_s) * np.exp(-1j * ns * theta_s)


# --------------------------------------------------------------------------
# flux, same estimator and normalisation as code/eval/sign_probe.py
# --------------------------------------------------------------------------
def mean_flux(field, R, delta=1.0e-3, nphi=512):
    """< Im[E* dE/dr] > * R.  Calibrated: positive for a purely outgoing wave."""
    phi = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    E1 = field(R, phi)
    dE = (field(R + delta, phi) - E1) / delta
    return float(np.mean(np.imag(np.conj(E1) * dE) * R))


def flux_rows(n=64, a=0.25, re=0.5):
    """Analytic and solver flux for both signs, plus the lossless floor."""
    m = MoM2D(n=n, L=2.0, k0=K0, n_tx=1, n_rx=1, r_tx=1.0, r_rx=1.0)
    m.Einc = np.exp(1j * K0 * m.X)[:, None]
    chi_c, mask = disc(m, a, 0.0)
    a_eff = m.h * np.sqrt(mask.sum() / np.pi)
    out = {}
    for im in (0.0, 0.2, -0.2):
        chi_v = re + 1j * im
        chi, _ = disc(m, a, chi_v)
        Et = m.total_field(chi)[:, 0]

        def numeric(R, phi, Et=Et, chi=chi):
            G = (-0.25j * hankel1(0, K0 * np.hypot(R * np.cos(phi)[:, None] - m.X[None, :],
                                                   R * np.sin(phi)[:, None] - m.Y[None, :]))
                 * K0 ** 2 * m.h ** 2)
            return np.exp(1j * K0 * R * np.cos(phi)) + G @ (chi * Et)

        b_n = b_plane_wave()

        def analytic(R, phi, chi_v=chi_v, b_n=b_n):
            return np.exp(1j * K0 * R * np.cos(phi)) + mie_series(
                a_eff, chi_v, b_n, np.full(phi.size, R), phi, -1)

        out[f"{im:+.1f}"] = dict(numeric=mean_flux(numeric, 0.8),
                                 analytic=mean_flux(analytic, 0.8))
    return out


def compare(n, L, a_geo, chi_value, mode="wave", n_rx=64, r_rx=1.5, r_tx=1.0):
    m = MoM2D(n=n, L=L, k0=K0, n_tx=1, n_rx=n_rx, r_tx=r_tx, r_rx=r_rx)
    chi, mask = disc(m, a_geo, chi_value)
    a_eff = m.h * np.sqrt(mask.sum() / np.pi)
    rho = np.hypot(m.rx[0], m.rx[1])
    phi = np.arctan2(m.rx[1], m.rx[0])
    if mode == "wave":
        m.Einc = np.exp(1j * K0 * m.X)[:, None]
        b_n = b_plane_wave()
    else:
        b_n = b_line_source(r_tx, 0.0)
    num = m.scattered_field(chi).ravel()
    row = dict(n=n, mode=mode, chi=[float(np.real(chi_value)), float(np.imag(chi_value))],
               h=m.h, a_geo=a_geo, a_eff=a_eff, cells=int(mask.sum()))
    for branch, tag in ((-1, "minus"), (+1, "plus")):
        ex = mie_series(a_eff, chi_value, b_n, rho, phi, branch)
        row[tag] = float(np.linalg.norm(num - ex) / np.linalg.norm(ex))
    return row


def main():
    rows = []
    for n in (48, 64, 80, 96, 128):
        rows.append(compare(n, 2.0, 0.25, 0.5 + 0.2j, mode="wave"))
    for im in (+0.2, -0.2):
        rows.append(compare(64, 2.0, 0.25, 0.5 + im * 1j, mode="line"))
    for cr in (0.2, 0.8):
        rows.append(compare(64, 2.0, 0.25, cr + 0.1j, mode="line"))
    flux = flux_rows()

    out = dict(rows=rows, flux=flux, k1="k1 = k0 sqrt(1 - chi)")
    (ROOT / "results" / "mie_check.json").write_text(json.dumps(out, indent=1))

    print(f"{'n':>4} {'mode':<5} {'Re':>5} {'Im':>5} {'cells':>5} "
          f"{'err(1-chi)':>11} {'err(1+chi)':>11}")
    for r in rows:
        print(f"{r['n']:>4} {r['mode']:<5} {r['chi'][0]:>5.2f} {r['chi'][1]:>+5.2f} "
              f"{r['cells']:>5} {r['minus']:>11.4f} {r['plus']:>11.4f}")
    print()
    for k, v in flux.items():
        print(f"Im chi = {k}:  flux numeric {v['numeric']:+.4f}   analytic {v['analytic']:+.4f}")
    print("written results/mie_check.json")


if __name__ == "__main__":
    main()
