"""2D TM MoM, pulse basis with point matching, line-source illumination.

Kernel inherited from the validated Fresnel pipeline:
    G(r) = -j/4 * H0^(1)(k0 r),   scaled by k0^2 h^2 on the grid,
    self-cell diagonal from the standard pulse-basis singularity integral.

Units are normalised to wavelength: lambda = 1, k0 = 2*pi.
Imaging domain is a square of side L; transmitters and receivers sit on
circles of radius r_tx and r_rx, matching the Institut Fresnel layout.

Convention: time dependence exp(-j w t), so a lossy medium has Im(chi) < 0.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1

EULER = 0.5772156649015329


def grid_centres(n, L):
    """Cell-centre coordinates of an n x n grid covering [-L/2, L/2]^2."""
    h = L / n
    x = (np.arange(n) - (n - 1) / 2.0) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    return X.ravel(), Y.ravel(), h


def green_matrix(xs, ys, xo, yo, k0):
    """Free-space 2D Green's function -j/4 H0^(1)(k0 r) between two point sets."""
    r = np.hypot(xs[:, None] - xo[None, :], ys[:, None] - yo[None, :])
    return -0.25j * hankel1(0, k0 * r)


def circle_points(n_pts, radius, phase=0.0):
    a = phase + 2.0 * np.pi * np.arange(n_pts) / n_pts
    return np.stack([radius * np.cos(a), radius * np.sin(a)])


class MoM2D:
    """Precomputes the domain and receiver operators for one frequency."""

    def __init__(self, n=64, L=2.0, k0=2.0 * np.pi, n_tx=16, n_rx=32,
                 r_tx=2.0, r_rx=2.0, tx_phase=0.0, rx_phase=0.0):
        self.n, self.L, self.k0 = n, L, k0
        self.X, self.Y, self.h = grid_centres(n, L)
        self.Np = self.X.size
        self.n_tx, self.n_rx = n_tx, n_rx
        self.r_tx, self.r_rx = r_tx, r_rx

        self.tx = circle_points(n_tx, r_tx, tx_phase)
        self.rx = circle_points(n_rx, r_rx, rx_phase)

        # Domain operator: unknown interior field values at cell centres.
        G = green_matrix(self.X, self.Y, self.X, self.Y, k0) * k0 ** 2 * self.h ** 2
        diag = (-0.25j) * k0 ** 2 * (
            1.0 - 1.0j * (2.0 / np.pi) * (np.log(k0 * self.h / 2.0) + EULER)
        ) * self.h ** 2
        np.fill_diagonal(G, diag)
        self.G = G
        self.G_diag = diag

        # Illumination: line source at each transmitter, evaluated at cell centres.
        self.Einc = np.stack(
            [-0.25j * hankel1(0, k0 * np.hypot(self.X - self.tx[0, j], self.Y - self.tx[1, j]))
             for j in range(n_tx)], axis=1)

        # Receiver sampling of the total field.
        self.Gr = green_matrix(self.rx[0], self.rx[1], self.X, self.Y, k0) * k0 ** 2 * self.h ** 2

    # -- forward ---------------------------------------------------------
    def object_matrix(self, chi):
        """A = I - G diag(chi), complex dense (Np, Np)."""
        return np.eye(self.Np, dtype=complex) - self.G * np.asarray(chi, dtype=complex)[None, :]

    def total_field(self, chi, lu=None):
        if lu is None:
            lu = lu_factor(self.object_matrix(chi))
        return lu_solve(lu, self.Einc)

    def scattered_field(self, chi, lu=None, return_total=False):
        """Scattered field sampled at receivers, shape (n_tx, n_rx)."""
        Et = self.total_field(chi, lu=lu)
        Es = self.Gr @ (np.asarray(chi, dtype=complex)[:, None] * Et)
        if return_total:
            return Es, Et
        return Es

    def scattered_field_nested(self, chi2d):
        return self.scattered_field(np.asarray(chi2d, dtype=complex).ravel()).reshape(
            self.n_tx, self.n_rx)

    # -- helpers ---------------------------------------------------------
    def to_grid(self, vec):
        return np.asarray(vec, dtype=complex).reshape(self.n, self.n)


def add_noise(es, snr_db, rng):
    """Circular complex Gaussian noise at a given SNR relative to mean signal power."""
    p = np.mean(np.abs(es) ** 2)
    sigma = np.sqrt(p / (10.0 ** (snr_db / 10.0)) / 2.0)
    noise = sigma * (rng.standard_normal(es.shape) + 1j * rng.standard_normal(es.shape))
    return es + noise


def incident_on_receivers(mom):
    """Incident field sampled at receivers, used for normalising measurements."""
    return np.stack(
        [-0.25j * hankel1(0, mom.k0 * np.hypot(mom.rx[0] - mom.tx[0, j], mom.rx[1] - mom.tx[1, j]))
         for j in range(mom.n_tx)], axis=1)
