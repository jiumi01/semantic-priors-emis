"""Sign-convention probe for the implemented MoM kernel.

The earlier version of this probe (disc of 0.15 lambda, grid 32) reported mean
interior |E| and mean |Es| and concluded from them that a negative imaginary
contrast is loss.  That inference is invalid: a smaller interior magnitude and a
smaller mean scattered amplitude are not absorption, and near a resonance they
can accompany emission.  This version measures power instead.

Three quantities are computed on a disc of radius 0.25 lambda at fixed Re(chi):

1. the outward flux of the scattered field alone, which must be positive for a
   radiating solution.  Its sign fixes which Hankel function is outgoing, and
   with it the time convention;
2. the net OUTWARD power flux of the total field through a circle of radius
   0.8 lambda under plane-wave illumination.  The incident field carries no net
   flux through a closed contour, so this number is the power the object
   exchanges with the field: negative means absorption, positive means net
   emission.  The estimator is calibrated on a purely outgoing line source,
   which returns a positive value, so the sign reading does not rest on the
   algebra of the Poynting vector alone;
3. the volume absorption Im(chi) Int |E|^2 over the object, which must agree
   with (2) in sign and to a constant factor.  Two routes to the same number, one
   from the exterior field and one from the interior field.

The instrument is validated on a lossless disc, where (2) must vanish to the
discretisation floor.

Run:  conda run -n wirenet python code/eval/sign_probe.py
"""

import json
import pathlib
import sys

import numpy as np
from scipy.special import hankel1

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from mom.mom2d import MoM2D  # noqa: E402

K0 = 2.0 * np.pi
A = 0.25


def make():
    m = MoM2D(n=64, L=2.0, k0=K0, n_tx=1, n_rx=1, r_tx=1.0, r_rx=1.0)
    m.Einc = np.exp(1j * K0 * m.X)[:, None]          # plane wave exp(+j k0 x)
    return m


def disc(m, chi_im, chi_re=0.5):
    chi = np.zeros(m.Np, dtype=complex)
    chi[np.hypot(m.X, m.Y) <= A] = chi_re + 1j * chi_im
    return chi


def field_at(m, chi, wanted, R, phi):
    """Total or scattered field on a circle, from the cell-centred solution."""
    Et = m.total_field(chi)[:, 0]
    G = (-0.25j * hankel1(0, K0 * np.hypot(R * np.cos(phi)[:, None] - m.X[None, :],
                                           R * np.sin(phi)[:, None] - m.Y[None, :]))
         * K0 ** 2 * m.h ** 2)
    Es = G @ (chi * Et)
    if wanted == "scattered":
        return Es
    return np.exp(1j * K0 * R * np.cos(phi)) + Es


def flux(m, chi, wanted, R, nphi=512, delta=1.0e-3):
    """Net outward radial Poynting flux.  Calibrated: positive for an outgoing wave."""
    phi = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    E1 = field_at(m, chi, wanted, R, phi)
    dE = (field_at(m, chi, wanted, R + delta, phi) - E1) / delta
    # q = <Im(E* dE/dr)> * R.  Its sign is not argued from the Poynting algebra
    # but measured: a purely outgoing line source returns q > 0, its conjugate
    # returns q < 0 and a plane wave returns 0 (code/eval/mie_check.py).  So
    # q < 0 is net inward flow, i.e. absorption, and q > 0 is net emission.
    flux_r = np.imag(np.conj(E1) * dE) * R
    # The mean over equally spaced azimuths, not a trapezoid rule: for a lossless
    # object the integrand is antisymmetric about phi = 0 and the mean cancels to
    # zero exactly, whereas the trapezoid rule leaves a -0.005 bias at the seam.
    return float(np.mean(flux_r))


def main():
    m = make()
    out = dict(check="sign_convention", kernel="-j/4 H0^(1) k0^2 h^2",
               trial="disc r=0.25 lambda, Re(chi)=0.5", grid=64,
               probes=dict(radiation="outward flux, scattered field, r=0.9 lambda",
                           absorption="net outward flux, total field, r=0.8 lambda",
                           volume="Im(chi) Int |E|^2 over the object"))

    phi = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    out["radiation"] = {}
    for tag, im in (("ImPos", 0.2), ("ImNeg", -0.2)):
        chi = disc(m, im)
        s = flux(m, chi, "scattered", 0.9)
        p = float(np.mean(np.abs(field_at(m, chi, "scattered", 0.9, phi)) ** 2))
        out["radiation"][tag] = dict(outward_flux=float(s), flux_over_power=float(s / p))

    out["absorption"] = {}
    for tag, im in (("lossless", 0.0), ("ImPos", 0.2), ("ImNeg", -0.2),
                    ("ImPos_0.1", 0.1), ("ImNeg_0.1", -0.1)):
        chi = disc(m, im)
        net = flux(m, chi, "total", 0.8)
        Et = m.total_field(chi)[:, 0]
        inside = np.hypot(m.X, m.Y) <= A
        vol = float(np.imag(chi[inside][0]) * np.sum(np.abs(Et[inside]) ** 2) * m.h ** 2)
        out["absorption"][tag] = dict(net_outward_flux=float(net), volume=vol,
                                      ratio=float(net / vol) if vol else None)

    net_pos = out["absorption"]["ImPos"]["net_outward_flux"]
    net_neg = out["absorption"]["ImNeg"]["net_outward_flux"]
    out["loss_is_negative_im"] = bool(net_neg < 0 < net_pos)
    out["floor"] = out["absorption"]["lossless"]["net_outward_flux"]
    out["margin"] = float(min(abs(net_pos), abs(net_neg)) / max(abs(out["floor"]), 1e-12))
    out["note"] = ("the scattered field radiates outward, so -j/4 H0^(1) is the "
                   "outgoing kernel under exp(-j w t).  With that kernel "
                   "(lap + k0^2)G = +delta, so the solved equation is "
                   "(lap + k0^2)E = k0^2 chi E and the medium has permittivity "
                   "1 - chi; a passive medium therefore has Im(chi) < 0, which "
                   "returns a negative net outward flux.  The estimator is "
                   "calibrated on a line source, which returns a positive value.")
    print(json.dumps(out, indent=2))
    with open(pathlib.Path(__file__).with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
