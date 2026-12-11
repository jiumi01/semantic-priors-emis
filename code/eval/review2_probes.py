"""Review-round probes: condition-space distance, contrast shrinkage, parameter drift.

Three analyses requested by the external review, each computed from artifacts
that already exist in the repository. No training is performed here.

A. Condition-space distance (review 4.3). In the withheld-shape setting the
   backbone is trained on 919 circle/ellipse scenes and tested on the 395 test
   cases whose targets are neither. For every such case we compute the distance
   in the 32-d condition space to the nearest training caption and correlate it
   with the per-scene text-minus-constant gap.

B. Contrast shrinkage (review 4.4). On the held-out band eps_r in [1.80, 2.10]
   we compute, per scene, the mean |chi| over the target support for the
   prediction and for the truth, and regress the difference on the truth. A
   text branch that pulls the magnitude toward the training range shows a
   steeper negative slope than the constant branch.

C. Parameter drift (review 4.5). Relative L2 drift per top-level module between
   the pretrained checkpoint and (i) the conditioner-only adaptation and
   (ii) the full-model adaptation.

Usage
    python code/eval/review2_probes.py --what all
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

DEV = "cuda"


# ---------------------------------------------------------------- A. distance
def _pca_project(pool, others):
    keep = np.setdiff1d(np.arange(len(pool)), _subset(len(pool), 50, 0))
    fit = pool[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:32].T.astype(np.float32)
    return [(o - mu) @ w for o in others]


def _subset(n, k, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


def probe_distance(out_path):
    meta = json.load(open(os.path.join(ROOT, "data/meta_test.json"), encoding="utf-8"))
    samples = meta["samples"]
    unseen = np.array([all(t["shape"] in ("quad", "rect", "triangle") for t in s["targets"])
                       for s in samples])
    cfg = json.load(open(os.path.join(ROOT, "results/preBN_A_4500_0_config.json"),
                         encoding="utf-8"))
    train_ids = np.array(cfg["subset_ids"])

    pool = np.load(os.path.join(ROOT, "data/emb_clip32_train_pool.npy"))
    test = np.load(os.path.join(ROOT, "data/emb_clip32_test.npy"))
    z_pool, z_test = _pca_project(pool, [pool, test])
    z_train = z_pool[train_ids]

    d = np.sqrt(((z_test[:, None, :] - z_train[None, :, :]) ** 2).sum(-1)).min(1)

    gaps = []
    for seed in (0, 1, 2):
        a = np.load(os.path.join(ROOT, f"results/preBN_A_4500_{seed}_pred.npz"))
        b = np.load(os.path.join(ROOT, f"results/preBN_B_4500_{seed}_pred.npz"))

        def per(p):
            pr = p["pred"][:, 0] + 1j * p["pred"][:, 1]
            tr = p["true"][:, 0] + 1j * p["true"][:, 1]
            num = (np.abs(pr - tr) ** 2).reshape(len(pr), -1).sum(1)
            den = (np.abs(tr) ** 2).reshape(len(tr), -1).sum(1)
            return num / den

        gaps.append(per(b) / per(a) - 1.0)
    gap = np.mean(gaps, 0)

    m = unseen
    from scipy.stats import spearmanr, pearsonr
    rho, p_rho = spearmanr(d[m], gap[m])
    r, p_r = pearsonr(d[m], gap[m])
    q = np.quantile(d[m], [0, 1 / 3, 2 / 3, 1])
    bins = []
    for i in range(3):
        sel = m & (d >= q[i]) & (d <= q[i + 1])
        bins.append(dict(lo=float(q[i]), hi=float(q[i + 1]), n=int(sel.sum()),
                         gap_mean=float(gap[sel].mean()),
                         gap_sd=float(gap[sel].std(ddof=1))))
    seen = ~m
    res = dict(n_unseen=int(m.sum()), spearman=float(rho), spearman_p=float(p_rho),
               pearson=float(r), pearson_p=float(p_r), bins=bins,
               distance=dict(mean=float(d[m].mean()), sd=float(d[m].std(ddof=1)),
                             min=float(d[m].min()), max=float(d[m].max())),
               distance_seen=dict(n=int(seen.sum()), mean=float(d[seen].mean()),
                                  sd=float(d[seen].std(ddof=1))))
    json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1)
    print(f"[A] n={res['n_unseen']} spearman={rho:+.3f} (p={p_rho:.2g})")
    for b in bins:
        print(f"    d in [{b['lo']:.2f},{b['hi']:.2f}] n={b['n']:3d} gap={100*b['gap_mean']:+.1f}%")
    return res


# --------------------------------------------------------------- B. contrast
def probe_contrast(out_path, seeds=(0, 1)):
    from data.dataset import ScatteringSet, compute_scale
    from data.encode_text import encode
    from models.condvae import CondVAE
    from train.train_run import BackProjector, add_noise

    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")
    pool = np.load(os.path.join(emb_dir, "emb_clip32_train_pool.npy"))
    keep = np.setdiff1d(np.arange(len(pool)), _subset(len(pool), 50, 0))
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

    eps_true = np.array([max(t["eps_r"] for t in s["targets"]) for s in ds.meta["samples"]])
    mask = (np.abs(CHI.numpy()[:, 0] + 1j * CHI.numpy()[:, 1]) > 1e-6)

    rows = []
    for seed in seeds:
        for tag, key in (("const", f"R6_s{seed}_A"), ("text", f"R6_s{seed}_clip")):
            p = os.path.join(ROOT, f"results/robust_R6/runs/{key}/checkpoint.pt")
            if not os.path.exists(p):
                continue
            m = CondVAE(d_text=32, d_img=32).to(DEV)
            m.load_state_dict(torch.load(p, map_location=DEV))
            m.eval()
            gen = torch.Generator(device=DEV).manual_seed(9999)
            outs = []
            with torch.no_grad():
                for i in range(0, len(X), 64):
                    xb = X[i:i + 64].to(DEV)
                    eb = ET[i:i + 64].to(DEV) if tag == "text" else None
                    es = add_noise(xb, 30.0, gen)
                    outs.append(m.infer(es, bpk(es), eb, None).cpu().numpy())
            pred = np.concatenate(outs)
            pc = np.abs(pred[:, 0] + 1j * pred[:, 1])
            tc = np.abs(CHI.numpy()[:, 0] + 1j * CHI.numpy()[:, 1])
            bias = np.array([pc[i][mask[i]].mean() - tc[i][mask[i]].mean()
                             for i in range(len(pc))])
            slope, intercept = np.polyfit(eps_true, bias, 1)
            rows.append(dict(seed=seed, cond=tag, slope=float(slope),
                             intercept=float(intercept),
                             bias_mean=float(bias.mean()),
                             bias_sd=float(bias.std(ddof=1)),
                             eps_min=float(eps_true.min()), eps_max=float(eps_true.max())))
            print(f"[B] seed{seed} {tag:5s} slope={slope:+.4f} "
                  f"bias={bias.mean():+.4f}+-{bias.std(ddof=1):.4f}")
    json.dump(rows, open(out_path, "w", encoding="utf-8"), indent=1)
    return rows


# ----------------------------------------------------------------- C. drift
def probe_drift(out_path):
    pre = {"A": "results/robust_R6/runs/R6_s0_A/checkpoint.pt",
           "B": "results/robust_R6/runs/R6_s0_clip/checkpoint.pt"}
    post = {"cond": {"A": "results/R6fc_A_A_50_0.pt", "B": "results/R6fc_B_B_50_0.pt"},
            "full": {"A": "results/R6fs_A_A_50_0.pt", "B": "results/R6fs_B_B_50_0.pt"}}
    out = {}
    for mode, paths in post.items():
        for cond in ("A", "B"):
            a = torch.load(os.path.join(ROOT, pre[cond]), map_location="cpu")
            b = torch.load(os.path.join(ROOT, paths[cond]), map_location="cpu")
            groups = {}
            for k in a:
                if k not in b:
                    continue
                g = k.split(".")[0]
                num = torch.norm((b[k] - a[k]).float()).item()
                den = torch.norm(a[k].float()).item() + 1e-12
                groups.setdefault(g, [0.0, 0.0, 0])
                groups[g][0] += num ** 2
                groups[g][1] += den ** 2
                groups[g][2] += a[k].numel()
            rows = {g: dict(rel=float(np.sqrt(v[0] / v[1])), params=int(v[2]))
                    for g, v in groups.items()}
            out[f"{mode}_{cond}"] = rows
            print(f"[C] {mode} cond{cond}: " +
                  ", ".join(f"{g}={r['rel']:.3f}" for g, r in sorted(rows.items())))
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["all", "distance", "contrast", "drift"])
    a = ap.parse_args()
    rdir = os.path.join(ROOT, "results")
    if a.what in ("all", "distance"):
        probe_distance(os.path.join(rdir, "REVIEW2_distance.json"))
    if a.what in ("all", "contrast"):
        probe_contrast(os.path.join(rdir, "REVIEW2_contrast.json"))
    if a.what in ("all", "drift"):
        probe_drift(os.path.join(rdir, "REVIEW2_drift.json"))


if __name__ == "__main__":
    main()
