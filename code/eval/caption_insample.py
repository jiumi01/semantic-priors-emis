"""In-sample versus out-of-sample accuracy of the caption predictor.

The deployment path trains the generator on captions the predictor produced for
scenes it was trained on, while the test captions are out-of-sample. This script
measures the size of that mismatch without retraining anything: the same three
predictor checkpoints are scored on the 4450 pretraining scenes and on the 1000
test scenes.

Usage: python code/eval/caption_insample.py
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
from train.train_caption import CaptionNet, targets_of, bp_of, set_acc
from train.train_run import BackProjector, subset

DEV = "cuda"


def score(net, bp, lab):
    with torch.no_grad():
        pc, pl, ps, pcl = net(bp.to(DEV))
    pc = pc.argmax(1).cpu().numpy(); pl = pl.argmax(1).cpu().numpy()
    ps = ps.argmax(2).cpu().numpy(); pcl = pcl.argmax(2).cpu().numpy()
    c = l = s = k = 0.0
    for i, (n_i, lv, shp, cel, n_true) in enumerate(lab):
        n_hat = int(pc[i]) + 1
        c += (n_hat == n_true)
        l += (int(pl[i]) == lv)
        if n_hat == n_true:
            a, b = set_acc(ps[i], pcl[i], n_true, shp, cel)
            s += a; k += b
    n = len(lab)
    return dict(count=c / n, level=l / n, shape=s / n, cell=k / n)


def main():
    scale, _ = compute_scale("train_pool")
    ref = float(np.load(os.path.join(ROOT, "data/bp_train_pool.npz"))["ref"])
    pool = ScatteringSet("train_pool", es_scale=scale)
    test = ScatteringSet("test", es_scale=scale)
    bpk_pool = BackProjector(pool.meta, ref, es_scale=scale)
    bpk_test = BackProjector(test.meta, ref, es_scale=scale)

    # the 50 adaptation scenes are excluded from the predictor's training set
    ids = np.setdiff1d(np.arange(len(pool)), subset(len(pool), 50, 0))
    sub = torch.utils.data.Subset(pool, ids.tolist())
    lab_tr = targets_of(pool.meta)
    lab_tr = [lab_tr[i] for i in ids]

    print("building back-projection images ...", flush=True)
    bp_tr = bp_of(sub, bpk_pool, 30.0, 11)
    bp_te = bp_of(test, bpk_test, 30.0, 11)
    lab_te = targets_of(test.meta)

    out = {}
    for tag in ("est", "estS1", "estS2"):
        p = os.path.join(ROOT, f"results/caption_{tag}.pt")
        if not os.path.exists(p):
            continue
        net = CaptionNet().to(DEV)
        net.load_state_dict(torch.load(p, map_location=DEV))
        net.eval()
        a_in = score(net, bp_tr, lab_tr)
        a_out = score(net, bp_te, lab_te)
        out[tag] = dict(in_sample=a_in, out_sample=a_out)
        print(f"{tag}: in  " + " ".join(f"{k} {v*100:.1f}" for k, v in a_in.items()))
        print(f"{tag}: out " + " ".join(f"{k} {v*100:.1f}" for k, v in a_out.items()))

    keys = ("count", "level", "shape", "cell")
    agg = {s: {k: float(np.mean([out[t][s][k] for t in out])) for k in keys}
           for s in ("in_sample", "out_sample")}
    print("mean over checkpoints")
    for k in keys:
        print(f"  {k:6s} in {agg['in_sample'][k]*100:.1f}%  out {agg['out_sample'][k]*100:.1f}%  "
              f"gap {(agg['in_sample'][k]-agg['out_sample'][k])*100:+.1f} pts")
    json.dump(dict(per_checkpoint=out, mean=agg), open(
        os.path.join(ROOT, "results", "REVIEW2_caption_insample.json"), "w",
        encoding="utf-8"), indent=1)
    print("saved results/REVIEW2_caption_insample.json")


if __name__ == "__main__":
    main()
