"""Dose-response of the caption gain as the contrast leaves the training band.

Error is split by the strongest permittivity in a scene. If the caption helps
only where the training contrast law covers the truth, the gap should widen
monotonically with the distance from the band edge at 1.80.
"""

import json
import os
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from data.encode_text import encode
from models.condvae import CondVAE
from train.train_run import BackProjector, add_noise, subset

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
        eb = ET[i:i + bs].to(DEV) if ET is not None else None
        es = add_noise(xb, snr, gen)
        out = model.infer(es, bpk(es), eb, None)
        outs.append(out.cpu().numpy())
    pred = np.concatenate(outs)
    return nmse_per_sample(to_complex(pred), to_complex(CHI.cpu().numpy()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")
    pool = np.load(os.path.join(emb_dir, "emb_clip32_train_pool.npy"))
    keep = np.setdiff1d(np.arange(len(pool)), subset(len(pool), 50, 0))
    fit = pool[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:32].T.astype(np.float32)

    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    tmod = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32",
                                        local_files_only=True).to(DEV).eval()

    ds = ScatteringSet("ood_test", es_scale=scale)
    X = torch.from_numpy(ds.x).float()
    CHI = torch.from_numpy(ds.chi).float()
    with torch.no_grad():
        e512 = encode([str(t) for t in ds.texts], tok, tmod)
    ET = torch.from_numpy((e512 - mu) @ w).float()

    ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(ds.meta, ref, es_scale=scale)

    meta = json.load(open(os.path.join(emb_dir, "meta_ood_test.json"), encoding="utf-8"))
    eps = np.array([max(t["eps_r"] for t in s["targets"]) for s in meta["samples"]])

    models = {}
    for k, p in {"const": f"R6_s{a.seed}_A", "text": f"R6_s{a.seed}_clip"}.items():
        m = CondVAE(d_text=32, d_img=32).to(DEV)
        m.load_state_dict(torch.load(
            os.path.join(ROOT, f"results/robust_R6/runs/{p}/checkpoint.pt"),
            map_location=DEV))
        m.eval()
        models[k] = m

    nm = {}
    for k in ("const", "text"):
        nm[k] = run(models[k], X, CHI, ET if k == "text" else None, bpk, 30.0, 0)

    bins = [(1.80, 1.90), (1.90, 2.00), (2.00, 2.11)]
    res = {"eps_quantiles": [float(np.percentile(eps, q)) for q in (0, 25, 50, 75, 100)]}
    print("eps quantiles", res["eps_quantiles"])
    rows = []
    for lo, hi in bins:
        m = (eps >= lo) & (eps < hi)
        if m.sum() == 0:
            continue
        c, t = float(nm["const"][m].mean()), float(nm["text"][m].mean())
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), const=c, text=t,
                         gain=(c - t) / c * 100.0))
        print(f"eps [{lo:.2f},{hi:.2f})  n={m.sum():3d}  const {c:.4f}  text {t:.4f}  "
              f"gain {(c-t)/c*100:+.2f}%")
    res["bins"] = rows
    out = a.out or os.path.join(ROOT, "results", f"N7_ood_breakdown_s{a.seed}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
