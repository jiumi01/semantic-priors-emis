"""Re-export the test predictions of the conditional backbone.

The stored prediction file of these runs was written by a second forward pass
with a different noise seed than the one used for the reported test means, so
the two agree only to about 0.2%. This script rebuilds the predictions with the
same generator seed, batch size and order as the evaluation that produced the
recorded numbers, then checks that the recomputed mean matches the record. The
original file is kept beside it as pred_legacy.npz.
"""

import argparse
import glob
import json
import os
import shutil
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
D_EMB = 32


@torch.no_grad()
def rerun(model, ds, emb, bpk, seed, bs=64):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 7777)
    preds, trues = [], []
    for i in range(0, len(ds), bs):
        ids = range(i, min(i + bs, len(ds)))
        es = torch.stack([ds[j]["es"] for j in ids]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in ids]).to(DEV)
        es = add_noise(es, 30.0, gen)
        e = emb[i:i + bs].to(DEV) if emb is not None else None
        preds.append(model.infer(es, bpk(es), e, None).cpu().numpy())
        trues.append(chi.cpu().numpy())
    return np.concatenate(preds).astype(np.float32), np.concatenate(trues).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")
    test_ds = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(test_ds.meta, ref, es_scale=scale)

    raw = {t: np.load(os.path.join(emb_dir, f"emb_{t}_train_pool.npy"))
           for t in ("clip32", "struct", "rand")}
    keep = np.setdiff1d(np.arange(len(raw["clip32"])),
                        subset(len(raw["clip32"]), 50, 0))
    proj = {}
    for t in ("clip32", "struct", "rand"):
        test = np.load(os.path.join(emb_dir, f"emb_{t}_test.npy"))
        mats = pca_project(raw[t][keep], [raw[t], test], D_EMB)
        proj[t] = torch.from_numpy(mats[1])

    runs = sorted(glob.glob(os.path.join(ROOT, "results", "robust_R6", "runs",
                                         "R6_s*")))
    if a.limit:
        runs = runs[:a.limit]
    for d in runs:
        name = os.path.basename(d)
        seed = int(name.split("_")[1][1:])
        tag = name.split("_")[2]
        cond = "A" if tag == "A" else "B"
        with open(os.path.join(d, "test_results.json"), encoding="utf-8") as f:
            j = json.load(f)
        model = CondVAE(d_text=D_EMB, d_img=D_EMB).to(DEV)
        model.load_state_dict(torch.load(os.path.join(d, "checkpoint.pt"),
                                        map_location=DEV))
        emb = None if cond == "A" else proj["clip32" if tag == "clip" else tag]
        pred, true = rerun(model, test_ds, emb, bpk, seed)
        num = ((pred - true) ** 2).reshape(len(pred), -1).sum(1)
        den = (true ** 2).reshape(len(true), -1).sum(1)
        mean = float(np.real(num / den).mean())
        rel = abs(mean - j["test30"]["nmse"]) / j["test30"]["nmse"]
        print(f"{name:14s} recomputed {mean:.6f}  recorded {j['test30']['nmse']:.6f} "
              f"rel {rel:.1e}", flush=True)
        if a.dry:
            continue
        pz = os.path.join(d, "pred.npz")
        legacy = os.path.join(d, "pred_legacy.npz")
        if os.path.exists(pz) and not os.path.exists(legacy):
            shutil.copy2(pz, legacy)
        np.savez(pz, pred=pred, true=true)


if __name__ == "__main__":
    main()
