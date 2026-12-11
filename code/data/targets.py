"""Random complex-medium scenes for 2D TM inverse scattering.

Specification fixed by the principal investigator:
  1-3 targets per image, shapes circle / ellipse / rect / triangle / quad
  with equal probability, equivalent radius 0.05-0.2 lambda, non-overlapping,
  relative permittivity 1.1-1.8 in two bands, loss tangent 0-0.2.

The equivalent radius is the equal-area radius, so every shape carries the
same "amount of material" for a given r_eq. Rasterisation uses 4x4
sub-sampling per cell and stores the coverage fraction, which keeps
sub-cell targets from disappearing at 64x64 resolution.
"""

import numpy as np

SHAPES = ("circle", "ellipse", "rect", "triangle", "quad")
SHAPE_ADJ = {
    "circle": "circular",
    "ellipse": "elliptical",
    "rect": "rectangular",
    "triangle": "triangular",
    "quad": "quadrilateral",
}
SUB = 4
MAX_TRIES = 300


def _ellipse_pts(cx, cy, a, b, th, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = a * np.cos(t)
    y = b * np.sin(t)
    c, s = np.cos(th), np.sin(th)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def _rect_pts(cx, cy, w, h, th):
    lx, ly = w / 2, h / 2
    x = np.array([-lx, lx, lx, -lx])
    y = np.array([-ly, -ly, ly, ly])
    c, s = np.cos(th), np.sin(th)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def _tri_pts(cx, cy, side, th):
    R = side / np.sqrt(3)
    ang = np.deg2rad(np.array([90, 210, 330])) + th
    return np.stack([cx + R * np.cos(ang), cy + R * np.sin(ang)], axis=1)


def _quad_pts(cx, cy, w, h, th, rng):
    lx, ly = w / 2, h / 2
    jx, jy = 0.18 * lx, 0.18 * ly
    x = np.array([-lx + rng.uniform(-jx, jx), lx + rng.uniform(-jx, jx),
                  lx + rng.uniform(-jx, jx), -lx + rng.uniform(-jx, jx)])
    y = np.array([-ly + rng.uniform(-jy, jy), -ly + rng.uniform(-jy, jy),
                  ly + rng.uniform(-jy, jy), ly + rng.uniform(-jy, jy)])
    c, s = np.cos(th), np.sin(th)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def _make_shape(shape, r_eq, rng):
    """Returns (kind, params, circumradius) for the requested shape."""
    if shape == "circle":
        return "circle", dict(r=r_eq), r_eq
    if shape == "ellipse":
        ar = rng.uniform(1.2, 2.0)
        a = r_eq * np.sqrt(ar)
        b = r_eq / np.sqrt(ar)
        return "ellipse", dict(a=a, b=b, th=rng.uniform(0, np.pi)), a
    if shape == "rect":
        ar = rng.uniform(1.3, 2.5)
        w = np.sqrt(np.pi * r_eq ** 2 * ar)
        h = np.sqrt(np.pi * r_eq ** 2 / ar)
        return "rect", dict(w=w, h=h, th=rng.uniform(0, np.pi)), np.hypot(w, h) / 2
    if shape == "triangle":
        side = np.sqrt(4 * np.pi * r_eq ** 2 / np.sqrt(3))
        return "triangle", dict(side=side, th=rng.uniform(0, 2 * np.pi / 3)), side / np.sqrt(3)
    if shape == "quad":
        ar = rng.uniform(1.3, 2.5)
        w = np.sqrt(np.pi * r_eq ** 2 * ar)
        h = np.sqrt(np.pi * r_eq ** 2 / ar)
        return "quad", dict(w=w, h=h, th=rng.uniform(0, np.pi)), np.hypot(w, h) / 2 * 1.18
    raise ValueError(shape)


def _coverage(kind, params, cx, cy, Xsub, Ysub):
    if kind == "circle":
        r2 = params["r"] ** 2
        return ((Xsub - cx) ** 2 + (Ysub - cy) ** 2) <= r2
    if kind == "ellipse":
        a, b, th = params["a"], params["b"], params["th"]
        dx, dy = Xsub - cx, Ysub - cy
        c, s = np.cos(-th), np.sin(-th)
        xr = c * dx - s * dy
        yr = s * dx + c * dy
        return (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
    if kind == "rect":
        return _in_poly(Xsub, Ysub, _rect_pts(cx, cy, params["w"], params["h"], params["th"]))
    if kind == "triangle":
        return _in_poly(Xsub, Ysub, _tri_pts(cx, cy, params["side"], params["th"]))
    if kind == "quad":
        return _in_poly(Xsub, Ysub, params["verts"])
    raise ValueError(kind)


def _in_poly(X, Y, V):
    inside = np.zeros(X.shape, dtype=bool)
    P = np.stack([X, Y], axis=-1)
    for i in range(len(V)):
        a, b = V[i], V[(i + 1) % len(V)]
        cond = (a[1] > P[..., 1]) != (b[1] > P[..., 1])
        xint = (b[0] - a[0]) * (P[..., 1] - a[1]) / (b[1] - a[1] + 1e-30) + a[0]
        inside ^= cond & (P[..., 0] < xint)
    return inside


def sub_points(X, Y, h):
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    return (X[:, None] + (off * h)[None, :]).ravel(), (Y[:, None] + 0 * off[:, None]).ravel()


def build_scene(rng, X, Y, h, L, force_shape=None, eps_range=None, chi_sign=-1):
    """Samples one scene and returns chi grid, mask, coverage and metadata.

    ``chi_sign`` multiplies the imaginary part of the contrast.  The default
    -1 reproduces the released record exactly: chi = (eps_r - 1) - j eps_r tan_d,
    which is absorptive (passive) under the implemented kernel -j/4 H0^(1)
    with e^{-jwt}.  +1 flips the imaginary part to chi = (eps_r - 1)
    + j eps_r tan_d, i.e. the active (emitting) counterpart, not the passive
    one; the RNG stream is untouched, so both variants share scenes,
    captions and seeds.  See supplementary S-XVI and sign_probe.py.
    """
    n_cells = int(round(np.sqrt(X.size)))
    n_targets = int(rng.integers(1, 4))
    if eps_range is None:
        level = int(rng.integers(0, 2))
        eps_lo, eps_hi = (1.10, 1.45) if level == 0 else (1.45, 1.80)
    else:
        level = 1
        eps_lo, eps_hi = eps_range

    placed, tries = [], 0
    while len(placed) < n_targets and tries < MAX_TRIES:
        tries += 1
        shape = force_shape if force_shape else SHAPES[int(rng.integers(0, len(SHAPES)))]
        r_eq = rng.uniform(0.05, 0.20)
        kind, params, R = _make_shape(shape, r_eq, rng)
        m = R + 1.5 * h
        if m >= L / 2:
            continue
        cx = rng.uniform(-L / 2 + m, L / 2 - m)
        cy = rng.uniform(-L / 2 + m, L / 2 - m)
        if any(np.hypot(cx - p["cx"], cy - p["cy"]) <= R + p["R"] + 1.5 * h for p in placed):
            continue
        if kind == "quad":
            params["verts"] = _quad_pts(cx, cy, params["w"], params["h"], params["th"], rng)
        eps_r = rng.uniform(eps_lo, eps_hi + (1e-3 if level else 0))
        tan_d = rng.uniform(0.0, 0.2)
        placed.append(dict(shape=shape, kind=kind, params=params, r_eq=r_eq, R=R,
                           cx=cx, cy=cy, eps_r=eps_r, tan_d=tan_d,
                           chi=(eps_r - 1.0) + 1j * chi_sign * eps_r * tan_d))

    if not placed:
        return None

    # 16 sub-points per cell, shared across targets
    dx = (np.arange(SUB) + 0.5) / SUB - 0.5
    dy = (np.arange(SUB) + 0.5) / SUB - 0.5
    XY = np.stack(np.meshgrid(dx, dy, indexing="ij"), axis=-1).reshape(-1, 2) * h
    Xs = X[:, None] + XY[None, :, 0]
    Ys = Y[:, None] + XY[None, :, 1]

    chi = np.zeros(X.size, dtype=complex)
    mask_cnt = np.zeros(X.size, dtype=np.float32)
    for p in placed:
        cov = _coverage(p["kind"], p["params"], p["cx"], p["cy"], Xs, Ys)
        cov_f = cov.mean(axis=1).astype(np.float32)
        chi += p["chi"] * cov_f
        mask_cnt = np.maximum(mask_cnt, cov_f)

    meta = dict(
        n=len(placed), level=level,
        targets=[dict(shape=p["shape"], cx=round(p["cx"], 4), cy=round(p["cy"], 4),
                      r_eq=round(p["r_eq"], 4), eps_r=round(p["eps_r"], 4),
                      tan_d=round(p["tan_d"], 4)) for p in placed],
    )
    return chi, (mask_cnt >= 0.5).astype(np.uint8), mask_cnt.astype(np.float32), meta
