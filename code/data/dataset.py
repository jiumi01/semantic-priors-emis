"""Dataset and preprocessing for the conditional reconstruction task.

Two normalisations are applied and both matter:

1. Scattered fields are divided by the incident field magnitude at the
   receivers. This removes the 1/sqrt(r) decay and the source power, yet keeps
   the scattering amplitude, so permittivity contrast information survives.
   Global standardisation is then applied with statistics from the training
   split only.

2. The image condition is a 16x16 occupancy sketch, four times coarser than
   the 64x64 reconstruction grid. It is deliberately coarse: a pixel-exact
   mask would hand the answer to the image branch and void the ablation.
"""

import json
import os

import numpy as np
import torch
from scipy.special import hankel1
from torch.utils.data import Dataset

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)

SKETCH = 16
IMG_SIZE = 224


def load_split(split, root=None):
    """Reads data/<split>.npz.  SEM_DATA_DIR retargets the whole repository at a
    regenerated dataset without touching the released copies under data/."""
    root = root or os.environ.get("SEM_DATA_DIR") or os.path.join(ROOT, "data")
    d = np.load(os.path.join(root, f"{split}.npz"))
    with open(os.path.join(root, f"meta_{split}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return d, meta


def incident_amplitude(meta):
    """|Einc| at receivers for each transmitter, shape (n_tx, n_rx)."""
    n_tx, n_rx = meta["n_tx"], meta["n_rx"]
    k0 = meta["k0"]
    at = 2 * np.pi * np.arange(n_tx) / n_tx
    ar = meta.get("rx_phase", 0.0) + 2 * np.pi * np.arange(n_rx) / n_rx
    tx = np.stack([meta["r_tx"] * np.cos(at), meta["r_tx"] * np.sin(at)])
    rx = np.stack([meta["r_rx"] * np.cos(ar), meta["r_rx"] * np.sin(ar)])
    D = np.hypot(rx[0][:, None] - tx[0][None, :], rx[1][:, None] - tx[1][None, :])
    amp = 0.25 * np.abs(hankel1(0, k0 * D))          # (n_rx, n_tx)
    return amp.T.astype(np.float32)                  # (n_tx, n_rx)


def calibrated_fields(d, meta, scale):
    """Complex calibrated scattered fields, standardised, shape (N, 2, n_tx, n_rx)."""
    es = d["es_re"] + 1j * d["es_im"]
    amp = incident_amplitude(meta)
    cal = es / amp[None]
    out = np.stack([cal.real, cal.imag], axis=1).astype(np.float32)
    out = out * scale
    return out


def sketch_from_mask(mask, size=IMG_SIZE):
    """16x16 occupancy sketch upsampled to a 3-channel square image."""
    m = torch.from_numpy(mask.astype(np.float32))[:, None]
    pooled = torch.nn.functional.avg_pool2d(m, kernel_size=4).cpu().numpy()[:, 0]
    sk = (pooled > 0.30).astype(np.float32)
    sk_t = torch.from_numpy(sk)[:, None]
    up = torch.nn.functional.interpolate(sk_t, size=(size, size), mode="nearest").cpu().numpy()
    return np.repeat(up, 3, axis=1)


class ScatteringSet(Dataset):
    def __init__(self, split, es_scale=None, es_mean=None, text_emb=None, img_emb=None,
                 root=None):
        self.d, self.meta = load_split(split, root)
        meta = self.meta
        scale = es_scale if es_scale is not None else 1.0
        x = calibrated_fields(self.d, meta, scale)
        if es_mean is not None:
            x = x - es_mean[:, None, None]
        self.x = x
        self.chi = np.stack([self.d["chi_re"], self.d["chi_im"]], axis=1).astype(np.float32)
        self.mask = self.d["mask"].astype(np.float32)
        self.texts = self.d["texts"]
        self.text_emb = text_emb
        self.img_emb = img_emb
        bp_path = os.path.join(root or os.path.join(ROOT, "data"), f"bp_{split}.npz")
        if os.path.exists(bp_path):
            b = np.load(bp_path)
            self.bp = np.stack([b["bp_re"], b["bp_im"]], axis=1).astype(np.float32)
        else:
            self.bp = np.zeros((len(self.x), 2) + self.x.shape[2:], dtype=np.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        item = dict(
            es=torch.from_numpy(self.x[i]),
            bp=torch.from_numpy(self.bp[i]),
            chi=torch.from_numpy(self.chi[i]),
            mask=torch.from_numpy(self.mask[i])[None],
        )
        if self.text_emb is not None:
            item["e_text"] = torch.from_numpy(self.text_emb[i])
        if self.img_emb is not None:
            item["e_img"] = torch.from_numpy(self.img_emb[i])
        return item


def compute_scale(split="train_pool", root=None):
    """Global scalar scale so calibrated fields have unit RMS over the split."""
    d, meta = load_split(split, root)
    es = d["es_re"] + 1j * d["es_im"]
    amp = incident_amplitude(meta)
    cal = es / amp[None]
    rms = float(np.sqrt(np.mean(np.abs(cal) ** 2)))
    return 1.0 / rms, rms
