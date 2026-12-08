"""Attribute-error groups: which mispredicted slot costs the most.

The caption predictor is run on the test split, its four slots are compared with
the ground truth under set matching, and every test scene is assigned a
correctness vector. The reconstruction error of the text-conditioned backbone is
then read per group, so the ordering by attribute accuracy can be compared with
the ordering by error contribution.

The reconstruction errors come from the stored prediction file of the same
checkpoint, so no backbone is retrained here.
"""

import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from train.train_caption import CaptionNet, bp_of, set_acc, targets_of
from train.train_occ import BackProjector

DEV = "cuda"
NAMES = ("count", "level", "shape", "cell")


def nmse_of(path):
    d = np.load(path)
    pred = d["pred"][:, 0] + 1j * d["pred"][:, 1]
    true = d["true"][:, 0] + 1j * d["true"][:, 1]
    num = (np.abs(pred - true) ** 2).sum((1, 2))
    den = (np.abs(true) ** 2).sum((1, 2))
    return np.real(num / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/robust_R6/runs/R6_s0_clip/pred.npz")
    ap.add_argument("--caption", default="results/caption_est.pt")
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    scale, _ = compute_scale("train_pool")
    te = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(te.meta, ref, es_scale=scale)
    bp_te = bp_of(te, bpk, a.snr, a.seed)

    net = CaptionNet(in_ch=3).to(DEV)
    net.load_state_dict(torch.load(os.path.join(ROOT, a.caption), map_location=DEV))
    net.eval()
    with torch.no_grad():
        pc, pl, ps, pcl = net(bp_te.to(DEV))
    pc = pc.argmax(1).cpu().numpy()
    pl = pl.argmax(1).cpu().numpy()
    ps = ps.argmax(2).cpu().numpy()
    pcl = pcl.argmax(2).cpu().numpy()

    lab = targets_of(te.meta)
    ok = np.zeros((len(lab), 4), dtype=bool)
    for i, (nv, lv, shp, cel, n_true) in enumerate(lab):
        n_hat = int(pc[i]) + 1
        ok[i, 0] = n_hat == n_true
        ok[i, 1] = int(pl[i]) == lv
        if n_hat == n_true:
            s, c = set_acc(ps[i], pcl[i], n_true, shp, cel)
            ok[i, 2] = s >= 1.0
            ok[i, 3] = c >= 1.0
        else:
            ok[i, 2] = ok[i, 3] = False

    nm = nmse_of(os.path.join(ROOT, a.pred))
    assert len(nm) == len(ok), (len(nm), len(ok))

    res = dict(n=int(len(nm)), overall=float(nm.mean()))
    print(f"n {len(nm)}  overall NMSE {nm.mean():.4f}", flush=True)

    marg = {}
    print(f"\n{'attribute':10s} {'acc':>6s} {'n_ok':>5s} {'ok':>7s} "
          f"{'n_bad':>6s} {'bad':>7s} {'delta':>8s}", flush=True)
    for k, name in enumerate(NAMES):
        m = ok[:, k]
        good = nm[m].mean() if m.any() else float("nan")
        bad = nm[~m].mean() if (~m).any() else float("nan")
        marg[name] = dict(acc=float(m.mean()), n_ok=int(m.sum()),
                          nmse_ok=None if not m.any() else float(good),
                          n_bad=int((~m).sum()),
                          nmse_bad=None if not (~m).any() else float(bad),
                          delta=None if not (m.any() and (~m).any())
                          else float(bad - good))
        print(f"{name:10s} {m.mean():6.3f} {m.sum():5d} {good:7.4f} "
              f"{(~m).sum():6d} {bad:7.4f} "
              f"{bad - good:+8.4f}", flush=True)
    res["marginal"] = marg

    combos = {}
    for i in range(len(nm)):
        key = "".join("1" if ok[i, k] else "0" for k in range(4))
        combos.setdefault(key, []).append(nm[i])
    table = []
    for key, vals in sorted(combos.items(), key=lambda x: -len(x[1])):
        table.append(dict(pattern=key, n=len(vals), nmse=float(np.mean(vals))))
        print(f"  {key}  n={len(vals):4d}  NMSE {np.mean(vals):.4f}", flush=True)
    res["combos"] = table

    only_shape = [nm[i] for i in range(len(nm))
                  if (not ok[i, 2]) and ok[i, 0] and ok[i, 1] and ok[i, 3]]
    all_ok = [nm[i] for i in range(len(nm)) if ok[i].all()]
    shape_ok_rest_bad = [nm[i] for i in range(len(nm))
                         if ok[i, 2] and not ok[:3].all()]
    res["only_shape_wrong"] = dict(n=len(only_shape),
                                   nmse=float(np.mean(only_shape)) if only_shape else None)
    res["all_correct"] = dict(n=len(all_ok),
                              nmse=float(np.mean(all_ok)) if all_ok else None)
    res["shape_ok_others_wrong"] = dict(
        n=len(shape_ok_rest_bad),
        nmse=float(np.mean(shape_ok_rest_bad)) if shape_ok_rest_bad else None)
    print(f"\nonly shape wrong  n={len(only_shape)}  "
          f"NMSE {np.mean(only_shape) if only_shape else float('nan'):.4f}", flush=True)
    print(f"all four correct  n={len(all_ok)}  "
          f"NMSE {np.mean(all_ok) if all_ok else float('nan'):.4f}", flush=True)
    print(f"shape ok, others wrong  n={len(shape_ok_rest_bad)}  "
          f"NMSE {np.mean(shape_ok_rest_bad) if shape_ok_rest_bad else float('nan'):.4f}",
          flush=True)

    out = a.out or os.path.join(ROOT, "results", "N3_attr_groups.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
