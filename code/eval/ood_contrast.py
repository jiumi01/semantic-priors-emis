"""Does the semantic gain survive outside the training contrast band?

The training distribution stops at eps_r = 1.80. This script evaluates the
constant-conditioned backbone and the caption-conditioned backbone on the
in-distribution test split and on a split whose permittivity reaches 2.10 with
every other factor held at its training law. Captions for the new split are
recovered from ground-truth metadata, so the text branch receives the most
favourable statement available and any loss is not attributable to caption
error.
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood", default="ood_test")
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0,
                    help="training seed of the checkpoint pair to evaluate")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")
    pool = np.load(os.path.join(emb_dir, "emb_clip32_train_pool.npy"))
    # the projection of the main experiments leaves the fifty-shot subset out
    keep = np.setdiff1d(np.arange(len(pool)), subset(len(pool), 50, 0))
    fit = pool[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:32].T.astype(np.float32)

    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    tmod = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32",
                                        local_files_only=True).to(DEV).eval()

    ck = {"const": os.path.join(ROOT, f"results/robust_R6/runs/R6_s{a.seed}_A/checkpoint.pt"),
          "text": os.path.join(ROOT, f"results/robust_R6/runs/R6_s{a.seed}_clip/checkpoint.pt")}
    models = {}
    for k, p in ck.items():
        m = CondVAE(d_text=32, d_img=32).to(DEV)
        m.load_state_dict(torch.load(p, map_location=DEV))
        m.eval()
        models[k] = m

    res = {}
    for split in ("test", a.ood):
        ds = ScatteringSet(split, es_scale=scale)
        X = torch.from_numpy(ds.x).float()
        CHI = torch.from_numpy(ds.chi).float()
        if split == "test":
            e512 = np.load(os.path.join(emb_dir, "emb_clip32_test.npy"))
        else:
            with torch.no_grad():
                e512 = encode([str(t) for t in ds.texts], tok, tmod)
        ET = torch.from_numpy((e512 - mu) @ w).float()

        ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
        bpk = BackProjector(ds.meta, ref, es_scale=scale)

        entry = {}
        for snr in (30.0, 20.0):
            for k in ("const", "text"):
                vals = [run(models[k], X, CHI, ET if k == "text" else None,
                            bpk, snr, r).mean() for r in range(a.reps)]
                entry[f"{k}_{int(snr)}"] = dict(mean=float(np.mean(vals)),
                                                std=float(np.std(vals)))
                print(f"{split:9s} {int(snr)}dB {k:5s} {np.mean(vals):.4f} "
                      f"+- {np.std(vals):.4f}", flush=True)
        res[split] = entry

    for split in res:
        e = res[split]
        for snr in (30, 20):
            c, t = e[f"const_{snr}"]["mean"], e[f"text_{snr}"]["mean"]
            print(f"{split:9s} {snr}dB gain {(c-t)/c*100:+.2f}%", flush=True)

    out = a.out or os.path.join(ROOT, "results", f"N7_ood_contrast_s{a.seed}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
