"""Correspondence control at inference: swap captions between test scenes.

The pretrained backbone, the frozen encoder and the shared projection stay
fixed. Only the caption assigned to a test scene changes, so the difference in
error measures how far the reconstruction depends on the correspondence between
a sentence and the scene it describes.

Four assignments are compared: the scene's own caption, a caption drawn from
another scene at random, a caption drawn from a scene with the same number of
targets, and a caption drawn from a scene with the same contrast band. The last
two preserve one slot and destroy the rest.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from models.condvae import CondVAE
from train.train_run import BackProjector, add_noise, pca_project, subset

DEV = "cuda"


def nmse_per_sample(pred, true):
    d = (np.abs(pred - true) ** 2).reshape(len(pred), -1).sum(1)
    n = (np.abs(true) ** 2).reshape(len(true), -1).sum(1)
    return np.real(d / n)


def to_complex(a):
    return a[:, 0] + 1j * a[:, 1]


@torch.no_grad()
def run(model, X, CHI, ET, bpk, snr, seed, bs=64):
    gen = torch.Generator(device=DEV).manual_seed(seed + 7777)
    outs = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEV)
        eb = ET[i:i + bs].to(DEV)
        es = add_noise(xb, snr, gen)
        out = model.infer(es, bpk(es), eb, None)
        outs.append(out.cpu().numpy())
    pred = np.concatenate(outs)
    return nmse_per_sample(to_complex(pred), to_complex(CHI.cpu().numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--emb_tag", default="clip32")
    ap.add_argument("--pca_from", default="",
                    help="embedding file whose pool fits the projection; "
                         "defaults to the test embedding tag")
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")
    fit_src = a.pca_from or a.emb_tag
    pool = np.load(os.path.join(emb_dir, f"emb_{fit_src}_train_pool.npy"))
    test = np.load(os.path.join(emb_dir, f"emb_{a.emb_tag}_test.npy"))

    keep = np.setdiff1d(np.arange(len(pool)), subset(len(pool), 50, 0))
    fit = pool[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:32].T.astype(np.float32)
    test32 = torch.from_numpy((test - mu) @ w).float()

    ds = ScatteringSet("test", es_scale=scale)
    X = torch.from_numpy(ds.x).float()
    CHI = torch.from_numpy(ds.chi).float()
    N = len(X)

    meta = json.load(open(os.path.join(emb_dir, "meta_test.json"), encoding="utf-8"))
    n_tgt = np.array([len(s["targets"]) for s in meta["samples"]])
    lvl = np.array([s["level"] for s in meta["samples"]])

    model = CondVAE(d_text=32, d_img=32).to(DEV)
    model.load_state_dict(torch.load(a.ckpt, map_location=DEV))
    model.eval()

    ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(ds.meta, ref, es_scale=scale)

    own = run(model, X, CHI, test32, bpk, a.snr, 0)
    res = {"own": dict(mean=float(own.mean()), std=float(own.std()))}
    print(f"own              {own.mean():.4f}", flush=True)

    groups = {"global": None,
              "same_count": n_tgt,
              "same_level": lvl}
    for name, g in groups.items():
        vals = []
        for r in range(a.reps):
            rng = np.random.default_rng(1000 + r)
            perm = np.arange(N)
            if g is None:
                perm = rng.permutation(N)
            else:
                for u in np.unique(g):
                    idx = np.where(g == u)[0]
                    perm[idx] = idx[rng.permutation(len(idx))]
            et = test32[torch.from_numpy(perm)]
            nm = run(model, X, CHI, et, bpk, a.snr, r)
            vals.append(nm.mean())
        vals = np.array(vals)
        res[name] = dict(mean=float(vals.mean()), std=float(vals.std()),
                         runs=[float(v) for v in vals])
        d = (vals.mean() - own.mean()) / own.mean() * 100.0
        print(f"{name:13s} {vals.mean():.4f} +- {vals.std():.4f}  "
              f"vs own {d:+.2f}%", flush=True)

    res["n"] = int(N)
    res["ckpt"] = os.path.basename(os.path.dirname(a.ckpt)) or a.ckpt
    out = a.out or os.path.join(ROOT, "results", f"N1_perm_{a.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
