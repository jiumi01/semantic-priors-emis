"""Fidelity-repair sweep on the deployment caption path.

The deployment arm of the paper retrains the generator on measurement-driven
captions and lands on the constant baseline.  This script asks whether that
null is a property of semantic conditioning or the predicted consequence of
low shape fidelity: it starts from the predicted captions, repairs a
controlled fraction of the mispredicted shape slots with the true shapes, and
measures complex NMSE on the seed-0 text checkpoint.  Every repaired scene
keeps its predicted count, contrast band and location cell, so only shape
fidelity changes.

Arms:
  gt     ground-truth captions (upper anchor)
  est    predicted captions, no repair (the deployment condition)
  q      fraction of the count-aligned mispredicted scenes whose shape words
         are replaced by the true shapes; three selection draws for q < 1

Outputs mean NMSE, achieved per-target and scene-exact shape accuracy, the
fraction of scenes improved against est, and the break-even repair fraction
against the seed-0 constant condition.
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
from eval.perm_control import run
from eval.shape_swap import encode
from models.condvae import CondVAE
from train.train_caption import CaptionNet, bp_of, make_caption, targets_of
from train.train_run import BackProjector, subset

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",
                    default="results/robust_R6/runs/R6_s0_clip/checkpoint.pt")
    ap.add_argument("--pca_tag", default="clip32")
    ap.add_argument("--qs", default="0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--out", default="results/caption_fidelity.json")
    a = ap.parse_args()
    q_list = [float(x) for x in a.qs.split(",")]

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
    pc = pc.argmax(1).cpu().numpy()
    pl = pl.argmax(1).cpu().numpy()
    ps = ps.argmax(2).cpu().numpy()
    pcl = pcl.argmax(2).cpu().numpy()

    lab = targets_of(te.meta)
    est, gt = [], []
    aligned = np.zeros(len(lab), dtype=bool)
    wrong = np.zeros(len(lab), dtype=bool)
    for i, (lv_t, lvl_t, shp_t, cel_t, n_t) in enumerate(lab):
        n_hat = int(pc[i]) + 1
        est.append(make_caption(n_hat, int(pl[i]), ps[i], pcl[i]))
        gt.append(make_caption(n_t, lvl_t, shp_t, cel_t))
        aligned[i] = n_hat == n_t
        if n_hat == n_t:
            wrong[i] = not np.array_equal(np.asarray(ps[i][:n_t]),
                                          np.asarray(shp_t[:n_t]))
    pool = np.where(aligned & wrong)[0]
    print(f"scenes {len(lab)}  aligned {aligned.sum()}  repair pool {len(pool)}",
          flush=True)

    arms = {"gt": gt, "est": est}
    meta = {"gt": -1.0, "est": 0.0}
    correct = {"gt": np.zeros(len(lab)), "est": np.zeros(len(lab))}
    n_targets = np.array([n for (_, _, _, _, n) in lab], dtype=float)
    for i, (lv_t, lvl_t, shp_t, cel_t, n_t) in enumerate(lab):
        correct["gt"][i] = 1.0 if aligned[i] else 0.0
        if aligned[i]:
            correct["est"][i] = float(np.mean(np.asarray(ps[i][:n_t]) ==
                                              np.asarray(shp_t[:n_t])))

    rng = np.random.default_rng(a.rng_seed)
    for q in q_list:
        if q <= 0:
            continue
        if q >= 1:
            picks, tags = [pool], ["q1.00"]
        else:
            picks = [rng.choice(pool, size=int(round(q * len(pool))),
                                replace=False) for _ in range(a.draws)]
            tags = [f"q{q:.2f}_d{k}" for k in range(a.draws)]
        for tag, sel in zip(tags, picks):
            caps = list(est)
            cor = correct["est"].copy()
            for i in sel:
                lv_t, lvl_t, shp_t, cel_t, n_t = lab[i]
                n_hat = int(pc[i]) + 1
                caps[i] = make_caption(n_hat, int(pl[i]), shp_t[:n_t], pcl[i])
                cor[i] = 1.0
            arms[tag], correct[tag], meta[tag] = caps, cor, float(q)

    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32",
                                        local_files_only=True)
    mdl = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32",
                                        local_files_only=True).to(DEV).eval()
    emb_dir = os.path.join(ROOT, "data")
    gt_pub = np.load(os.path.join(emb_dir, "emb_clip32_test.npy"))
    raw = {}
    for tag, caps in arms.items():
        raw[tag] = encode(caps, tok, mdl)
        print(f"encoded {tag} {raw[tag].shape}", flush=True)
    cos_gt = float(np.mean(np.sum(raw["gt"] * gt_pub, axis=1)))
    print(f"cosine(rebuilt gt, published) {cos_gt:.4f}", flush=True)
    if cos_gt < 0.99:
        raise SystemExit("gt caption rebuild drifted; abort")

    pool_emb = np.load(os.path.join(emb_dir, f"emb_{a.pca_tag}_train_pool.npy"))
    keep = np.setdiff1d(np.arange(len(pool_emb)), subset(len(pool_emb), 50, 0))
    fit = pool_emb[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:32].T.astype(np.float32)

    ds = ScatteringSet("test", es_scale=scale)
    X = torch.from_numpy(ds.x).float()
    CHI = torch.from_numpy(ds.chi).float()
    model = CondVAE(d_text=32, d_img=32).to(DEV)
    model.load_state_dict(torch.load(os.path.join(ROOT, a.ckpt), map_location=DEV))
    model.eval()

    per_scene, res = {}, {"n": int(len(lab)), "aligned": int(aligned.sum()),
                          "pool": int(len(pool)), "cos_gt": cos_gt, "arms": {}}
    for tag in arms:
        e32 = torch.from_numpy((raw[tag] - mu) @ w).float()
        nm = run(model, X, CHI, e32, bpk, 30.0, 0)
        per_scene[tag] = nm
        res["arms"][tag] = dict(
            q=meta[tag], mean=float(nm.mean()), std=float(nm.std()),
            shape_per_target=float((correct[tag] * n_targets)[aligned].sum()
                                   / n_targets[aligned].sum()),
            shape_scene_exact=float(np.mean(correct[tag][aligned] == 1.0)))
        print(f"{tag:10s} q={meta[tag]:.2f}  NMSE {nm.mean():.4f}  "
              f"shape {res['arms'][tag]['shape_per_target']:.3f}", flush=True)

    for tag in arms:
        res["arms"][tag]["improved_vs_est"] = float(
            np.mean(per_scene[tag] < per_scene["est"]))
    print("fraction of scenes improved vs est:",
          {k: round(v["improved_vs_est"], 3) for k, v in res["arms"].items()},
          flush=True)

    const = 0.0675
    pts = []
    for q in [0.0] + q_list:
        arm_q = [v for v in res["arms"].values() if abs(v["q"] - q) < 1e-9]
        if arm_q:
            pts.append((q, float(np.mean([v["mean"] for v in arm_q])),
                        float(np.mean([v["shape_per_target"] for v in arm_q]))))
    qstar = acc_star = None
    for (q0, v0, a0), (q1, v1, a1) in zip(pts, pts[1:]):
        if (v0 - const) * (v1 - const) <= 0 and v0 != v1:
            qstar = q0 + (const - v0) * (q1 - q0) / (v1 - v0)
            acc_star = a0 + (a1 - a0) * (qstar - q0) / (q1 - q0)
            break
    res["constant_seed0"] = const
    res["break_even_q"] = qstar
    res["break_even_shape_acc"] = acc_star
    print(f"break-even q {qstar}  shape accuracy {acc_star}", flush=True)

    with open(os.path.join(ROOT, a.out), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    np.savez_compressed(os.path.join(ROOT, "results", "caption_fidelity.npz"),
                        **{f"nm_{k}": v for k, v in per_scene.items()},
                        aligned=aligned, wrong=wrong)
    print(f"saved {a.out}", flush=True)


if __name__ == "__main__":
    main()

