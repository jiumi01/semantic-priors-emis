"""Analysis of the fidelity-repair sweep: set-matched accuracy, bootstrap CI.

Rebuilds the same repair arms with the same seed as caption_fidelity.py,
measures shape accuracy with the paper's set-matching convention, and turns
the stored per-scene NMSE into a bootstrap interval for the break-even repair
fraction and the shape accuracy at that break-even.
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
from train.train_caption import (CaptionNet, bp_of, make_caption, set_acc,
                                 targets_of)
from train.train_run import BackProjector, subset

DEV = "cuda"


def main():
    scale, _ = compute_scale("train_pool")
    te = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(te.meta, ref, es_scale=scale)
    bp_te = bp_of(te, bpk, 30.0, 11)
    net = CaptionNet(in_ch=3).to(DEV)
    net.load_state_dict(torch.load(os.path.join(ROOT, "results", "caption_est.pt"),
                                   map_location=DEV))
    net.eval()
    with torch.no_grad():
        pc, pl, ps, pcl = net(bp_te.to(DEV))
    pc = pc.argmax(1).cpu().numpy(); pl = pl.argmax(1).cpu().numpy()
    ps = ps.argmax(2).cpu().numpy(); pcl = pcl.argmax(2).cpu().numpy()

    lab = targets_of(te.meta)
    aligned = np.zeros(len(lab), dtype=bool)
    wrong = np.zeros(len(lab), dtype=bool)
    acc_est = np.zeros(len(lab))
    for i, (lv_t, lvl_t, shp_t, cel_t, n_t) in enumerate(lab):
        n_hat = int(pc[i]) + 1
        aligned[i] = n_hat == n_t
        if n_hat == n_t:
            wrong[i] = not np.array_equal(np.asarray(ps[i][:n_t]),
                                          np.asarray(shp_t[:n_t]))
            acc_est[i] = set_acc(ps[i], pcl[i], n_t, shp_t, cel_t)[0]
    pool = np.where(aligned & wrong)[0]

    # rebuild the repair arms in the same order as the sweep
    q_list = [0.2, 0.4, 0.6, 0.8, 1.0]
    rng = np.random.default_rng(0)
    acc = {"gt": np.where(aligned, 1.0, 0.0), "est": acc_est}
    sel_by_arm = {"gt": None, "est": None}
    for q in q_list:
        if q >= 1:
            picks, tags = [pool], ["q1.00"]
        else:
            picks = [rng.choice(pool, size=int(round(q * len(pool))),
                                replace=False) for _ in range(3)]
            tags = [f"q{q:.2f}_d{k}" for k in range(3)]
        for tag, sel in zip(tags, picks):
            a = acc_est.copy()
            for i in sel:
                a[i] = 1.0
            acc[tag] = a
            sel_by_arm[tag] = sel

    npz = np.load(os.path.join(ROOT, "results", "caption_fidelity.npz"))
    nm = {k[3:]: npz[k] for k in npz.files if k.startswith("nm_")}
    js = json.load(open(os.path.join(ROOT, "results", "caption_fidelity.json"),
                        encoding="utf-8"))
    const = js["constant_seed0"]

    def curve(idx=None):
        out = {}
        for tag, v in nm.items():
            out[tag] = float(v.mean() if idx is None else v[idx].mean())
        return out

    def qstar_from(means, accs):
        pts = []
        for q in [0.0] + q_list:
            arm_q = [t for t, v in js["arms"].items()
                     if abs(v["q"] - q) < 1e-9]
            if arm_q:
                pts.append((q, float(np.mean([means[t] for t in arm_q])),
                            float(np.mean([accs[t] for t in arm_q]))))
        for (q0, v0, a0), (q1, v1, a1) in zip(pts, pts[1:]):
            if (v0 - const) * (v1 - const) <= 0 and v0 != v1:
                qs = q0 + (const - v0) * (q1 - q0) / (v1 - v0)
                return qs, a0 + (a1 - a0) * (qs - q0) / (q1 - q0)
        return None, None

    means = curve()
    q0, a0 = qstar_from(means, acc)
    print(f"point: q* {q0:.3f}  set-matched shape accuracy {a0:.3f}")
    print(f"est set-matched accuracy {acc['est'][aligned].mean():.3f} "
          f"(paper 0.291)")

    rngb = np.random.default_rng(20261212)
    boots = []
    for _ in range(2000):
        idx = rngb.integers(0, len(lab), len(lab))
        m = curve(idx)
        qs, as_ = qstar_from(m, acc)
        if qs is not None:
            boots.append((qs, as_))
    boots = np.array(boots)
    out = dict(
        q_star=float(q0),
        shape_acc_star=float(a0),
        est_shape_acc=float(acc["est"][aligned].mean()),
        q_star_ci=[float(np.percentile(boots[:, 0], 2.5)),
                   float(np.percentile(boots[:, 0], 97.5))],
        shape_acc_star_ci=[float(np.percentile(boots[:, 1], 2.5)),
                           float(np.percentile(boots[:, 1], 97.5))],
        n_boot=int(len(boots)),
        per_arm={t: dict(mean=float(nm[t].mean()),
                         shape_set=float(acc[t][aligned].mean()))
                 for t in nm},
    )
    print(f"bootstrap q* {out['q_star_ci']}  acc* {out['shape_acc_star_ci']}")
    json.dump(out, open(os.path.join(ROOT, "results",
                                     "caption_fidelity_analysis.json"), "w",
                        encoding="utf-8"), indent=1)
    print("saved results/caption_fidelity_analysis.json")


if __name__ == "__main__":
    main()
