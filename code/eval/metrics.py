"""Metrics for the small-sample study.

NMSE is the primary number and always computed on the complex contrast,
normalised by the true-field energy. SSIM is computed on the real part
rescaled to [0, 1] because that is what a reader visually compares, with
the same normalisation applied to prediction and reference.
"""

import numpy as np
from skimage.metrics import structural_similarity


def to_complex(chi_t):
    """(N, 2, H, W) tensor or array -> (N, H, W) complex."""
    if hasattr(chi_t, "detach"):
        chi_t = chi_t.detach().cpu().numpy()
    return chi_t[:, 0] + 1j * chi_t[:, 1]


def nmse(pred, true):
    p = to_complex(pred)
    t = to_complex(true)
    num = np.sum(np.abs(p - t) ** 2, axis=(1, 2))
    den = np.sum(np.abs(t) ** 2, axis=(1, 2))
    return num / np.maximum(den, 1e-12)


def ssim_re(pred, true):
    p = to_complex(pred).real
    t = to_complex(true).real
    lo, hi = float(t.min()), float(t.max())
    rng = max(hi - lo, 1e-6)
    out = []
    for i in range(len(p)):
        a = np.clip((p[i] - lo) / rng, 0.0, 1.0)
        b = np.clip((t[i] - lo) / rng, 0.0, 1.0)
        out.append(structural_similarity(b, a, data_range=1.0))
    return np.array(out)


def contrast_bias(pred, true, mask):
    """Mean |chi| over target support, prediction minus truth."""
    p = np.abs(to_complex(pred))
    t = np.abs(to_complex(true))
    m = mask[:, 0] > 0.5 if mask.ndim == 4 else mask > 0.5
    vals = []
    for i in range(len(p)):
        if m[i].sum() == 0:
            continue
        vals.append(p[i][m[i]].mean() - t[i][m[i]].mean())
    return np.array(vals)


def summarise(pred, true, mask=None):
    out = dict(nmse=float(nmse(pred, true).mean()),
               nmse_med=float(np.median(nmse(pred, true))),
               nmse_std=float(nmse(pred, true).std()),
               ssim=float(ssim_re(pred, true).mean()))
    if mask is not None:
        cb = contrast_bias(pred, true, mask)
        out["cbias"] = float(cb.mean()) if len(cb) else 0.0
    return out
