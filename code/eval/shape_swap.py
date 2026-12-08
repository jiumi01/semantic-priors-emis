"""Deployment-path shape intervention: fix the shape slot of predicted captions.

The paper shows that predicted captions retain 1.3% of the 7.4% ground-truth
gain and that shape is the least recoverable attribute, but the link between
the two is observational: the slot ablation destroys shape inside ground-truth
captions, and the grouping compares scenes the predictor found easy. This
script runs the missing intervention on the deployment path itself.

Four caption sources are encoded with the same frozen CLIP encoder and the
same projection as the paired runs, and each is evaluated on the seed-0 text
checkpoint:

  est      captions predicted from the measurement, the published deployment
           condition; rebuilt here and checked against emb_est_test.npy
  estfix   predicted captions with the shape slot replaced by the true shape,
           only on scenes where the predicted count equals the true count so
           that the targets stay index-aligned; other scenes keep est
  gtshp    ground-truth captions with the shape slot replaced by the predicted
           shape, again only where the counts agree; other scenes keep gt
  gt       ground-truth captions, rebuilt from test.npz and checked against
           emb_clip32_test.npy

The primary quantity is the recovery fraction
    R = (NMSE_est - NMSE_estfix) / (NMSE_est - NMSE_gt)
estimated per scene and bootstrapped, together with the paired difference of
gtshp against gt, which measures how much of the ground-truth gain a wrong
shape destroys.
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
from eval.perm_control import run, nmse_per_sample, to_complex
from models.condvae import CondVAE
from train.train_caption import CaptionNet, bp_of, make_caption, targets_of
from train.train_run import BackProjector, subset

DEV = "cuda"


def encode(texts, tok, mdl, bs=256):
    import torch.nn.functional as F
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True,
                    return_tensors="pt").to(DEV)
            h = mdl(**b).last_hidden_state
            pos = b["input_ids"].argmax(dim=1)
            e = h[torch.arange(len(pos), device=DEV), pos]
            out.append(F.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def build_captions():
    """Predicted slots, true slots and the four caption variants."""
    scale, _ = compute_scale("train_pool")
    te = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(te.meta, ref, es_scale=scale)
    # seed 11 is the noise draw used for the published emb_est_test.npy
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
    est, estfix, estcell, estsc, gtshp, gt = [], [], [], [], [], []
    aligned = np.zeros(len(lab), dtype=bool)
    shape_ok = np.zeros(len(lab), dtype=bool)
    for i, (lv_t, lvl_t, shp_t, cel_t, n_t) in enumerate(lab):
        n_hat = int(pc[i]) + 1
        lvl_hat = int(pl[i])
        shp_hat = ps[i]
        cel_hat = pcl[i]
        est.append(make_caption(n_hat, lvl_hat, shp_hat, cel_hat))
        gt.append(make_caption(n_t, lvl_t, shp_t, cel_t))
        ok = n_hat == n_t
        aligned[i] = ok
        if ok:
            # index-aligned swaps of single slots into the predicted caption
            estfix.append(make_caption(n_hat, lvl_hat, shp_t[:n_t], cel_hat))
            estcell.append(make_caption(n_hat, lvl_hat, shp_hat[:n_t],
                                        cel_t[:n_t]))
            estsc.append(make_caption(n_hat, lvl_hat, shp_t[:n_t],
                                      cel_t[:n_t]))
            # predicted shapes into the ground-truth caption
            gtshp.append(make_caption(n_t, lvl_t, shp_hat[:n_t], cel_t))
            shape_ok[i] = bool(np.array_equal(np.asarray(shp_hat[:n_t]),
                                              np.asarray(shp_t[:n_t])))
        else:
            estfix.append(est[-1])
            estcell.append(est[-1])
            estsc.append(est[-1])
            gtshp.append(gt[-1])
    return dict(est=est, estfix=estfix, estcell=estcell, estsc=estsc,
                gtshp=gtshp, gt=gt,
                aligned=aligned, shape_ok=shape_ok, n_scene=len(lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",
                    default="results/robust_R6/runs/R6_s0_clip/checkpoint.pt")
    ap.add_argument("--pca_tag", default="clip32",
                    help="embedding pool whose PCA-32 defines the projection; "
                         "clip32 for the text-trained checkpoint, est for the "
                         "deployment checkpoint trained on predicted captions")
    ap.add_argument("--out", default="results/N8_shape_swap.json")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    caps = build_captions()
    n = caps["aligned"].sum()
    print(f"scenes {caps['aligned'].size}  count-aligned {n}  "
          f"shape already correct among aligned {caps['shape_ok'].sum()}",
          flush=True)

    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32",
                                         local_files_only=True)
    mdl = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32",
                                         local_files_only=True).to(DEV).eval()

    emb_dir = os.path.join(ROOT, "data")
    # published embeddings, read before this run overwrites them
    est_pub_path = os.path.join(emb_dir, "emb_est_test.npy")
    est_pub = (np.load(est_pub_path) if os.path.exists(est_pub_path)
               else None)
    raw = {}
    for k in ("est", "estfix", "estcell", "estsc", "gtshp", "gt"):
        raw[k] = encode(caps[k], tok, mdl)
        np.save(os.path.join(emb_dir, f"emb_{k}_test.npy"), raw[k])
        print(f"encoded {k} {raw[k].shape}", flush=True)

    # validation: the rebuilt est and gt captions must match the published
    # embedding files, otherwise the arms are not comparable
    gt_pub = np.load(os.path.join(emb_dir, "emb_clip32_test.npy"))
    cos_gt = float(np.mean(np.sum(raw["gt"] * gt_pub, axis=1)))
    print(f"cosine(rebuilt gt, published clip32 test) {cos_gt:.4f}", flush=True)
    cos_est = None
    if est_pub is not None:
        cos_est = float(np.mean(np.sum(raw["est"] * est_pub, axis=1)))
        print(f"cosine(rebuilt est, published est) {cos_est:.4f}", flush=True)
    if cos_gt < 0.99 or (cos_est is not None and cos_est < 0.99):
        raise SystemExit("rebuilt captions do not match the published "
                         "embeddings; template drift, abort before eval")

    # projection: PCA-32 fitted on the pool of the condition the checkpoint
    # was trained on, excluding the 50 adaptation scenes
    pool = np.load(os.path.join(emb_dir, f"emb_{a.pca_tag}_train_pool.npy"))
    keep = np.setdiff1d(np.arange(len(pool)), subset(len(pool), 50, 0))
    fit = pool[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:32].T.astype(np.float32)

    ds = ScatteringSet("test", es_scale=compute_scale("train_pool")[0])
    X = torch.from_numpy(ds.x).float()
    CHI = torch.from_numpy(ds.chi).float()

    model = CondVAE(d_text=32, d_img=32).to(DEV)
    model.load_state_dict(torch.load(os.path.join(ROOT, a.ckpt),
                                     map_location=DEV))
    model.eval()
    ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(ds.meta, ref, es_scale=compute_scale("train_pool")[0])

    # published reference: the ground-truth text arm on this checkpoint
    emb_gt_pub32 = torch.from_numpy(
        (np.load(os.path.join(emb_dir, "emb_clip32_test.npy")) - mu) @ w
    ).float()
    nm_gt = run(model, X, CHI, emb_gt_pub32, bpk, 30.0, 0)

    res = {"n": int(len(nm_gt)), "aligned": int(caps["aligned"].sum()),
           "gt": dict(mean=float(nm_gt.mean()), std=float(nm_gt.std())),
           "gt_published": dict(mean=float(nm_gt.mean())),
           "cosine_gt_vs_clip32": cos_gt,
           "cosine_est_vs_published": cos_est}
    print(f"gt published embedding   {nm_gt.mean():.4f}", flush=True)

    per_scene = {"gt": nm_gt}
    for k in ("est", "estfix", "estcell", "estsc", "gtshp"):
        e32 = torch.from_numpy((raw[k] - mu) @ w).float()
        nm = run(model, X, CHI, e32, bpk, 30.0, 0)
        per_scene[k] = nm
        res[k] = dict(mean=float(nm.mean()), std=float(nm.std()))
        print(f"{k:8s} {nm.mean():.4f}  vs gt "
              f"{(nm.mean() - nm_gt.mean()) / nm_gt.mean() * 100:+.2f}%",
              flush=True)

    m = caps["aligned"]
    print("\ncount-aligned subset:", flush=True)
    for k in ("est", "estfix", "estcell", "estsc", "gtshp", "gt"):
        res[k]["aligned_mean"] = float(per_scene[k][m].mean())
        print(f"  {k:8s} {per_scene[k][m].mean():.4f}", flush=True)

    # primary statistics on the aligned subset
    from scipy import stats as sps

    def paired(name, x, y):
        d = x - y
        t, p = sps.ttest_rel(x, y)
        se = d.std(ddof=1) / np.sqrt(len(d))
        tc = sps.t.ppf(0.975, len(d) - 1)
        res[name] = dict(mean=float(d.mean()),
                         ci=[float(d.mean() - tc * se),
                             float(d.mean() + tc * se)],
                         t=float(t), p=float(p))
        print(f"{name:14s} {d.mean():+.5f} "
              f"[{d.mean() - tc * se:+.5f},{d.mean() + tc * se:+.5f}] "
              f"p {p:.3g}", flush=True)

    est_ = per_scene["est"][m]
    gt_ = per_scene["gt"][m]
    rng = np.random.default_rng(0)
    print(f"\nest - gt on aligned {est_.mean() - gt_.mean():+.5f}", flush=True)
    for k in ("estfix", "estcell", "estsc"):
        x = per_scene[k][m]
        r_point = float((est_.mean() - x.mean()) /
                        max(est_.mean() - gt_.mean(), 1e-12))
        boots = []
        for _ in range(a.boot):
            idx = rng.choice(len(est_), size=len(est_), replace=True)
            e, f, g = est_[idx], x[idx], gt_[idx]
            den = e.mean() - g.mean()
            if den > 1e-9:
                boots.append((e.mean() - f.mean()) / den)
        boots = np.array(boots)
        res[f"recovery_{k}"] = dict(
            point=r_point,
            ci95=[float(np.percentile(boots, 2.5)),
                  float(np.percentile(boots, 97.5))],
            n_boot=int(len(boots)))
        print(f"recovery {k:8s} R {r_point:.3f} "
              f"CI [{res[f'recovery_{k}']['ci95'][0]:.3f},"
              f"{res[f'recovery_{k}']['ci95'][1]:.3f}]", flush=True)
        paired(f"{k} - est", x, est_)

    paired("gtshp - gt", per_scene["gtshp"][m], gt_)
    paired("est - gt", est_, gt_)

    with open(os.path.join(ROOT, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
