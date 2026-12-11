"""One training run: one condition variant, one sample budget, one seed.

Every budget is trained for the same number of optimisation steps. With 50
samples and a batch of 32 that means one step per epoch, so an epoch-based
schedule would silently starve the smallest budgets and let budget and training
compute vary together. Step-based budgeting keeps the comparison honest: any
difference between curves is then attributable to data, not to how long the
optimiser ran.

The back-projection image is recomputed from the *noisy* field at every step and
at test time, so the 20 dB and 10 dB conditions genuinely degrade the starting
point and the network cannot lean on a pristine guide while ignoring the
measurement.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from data.bp import operators
from models.condvae import CondVAE, vae_loss
from eval.metrics import summarise

DEV = "cuda"


def subset(n_total, n_use, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.permutation(n_total)[:n_use])


def add_noise(es, snr_db, gen):
    p = es.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    sigma = (p / (10.0 ** (snr_db / 10.0))).sqrt() / np.sqrt(2.0)
    return es + sigma * torch.randn(es.shape, generator=gen, device=es.device, dtype=es.dtype)


class BackProjector:
    """Turns a measured field into the two-channel spatial starting point."""

    def __init__(self, meta, ref, es_scale=1.0, n=64):
        Gr, Einc, den = operators(meta)
        self.GRH = torch.from_numpy(np.conj(Gr)).to(DEV)      # (n_rx, Np)
        self.EINC = torch.from_numpy(np.conj(Einc)).to(DEV)   # (Np, n_tx)
        self.DEN = torch.from_numpy(den).to(DEV)              # (Np,)
        self.ref = float(ref)
        self.es_scale = float(es_scale)
        self.n = n
        self.n_tx = len(self.EINC[0])

    def __call__(self, es):
        if es.shape[1] == 2:                                  # (B, 2, n_tx, n_rx)
            es = torch.complex(es[:, 0], es[:, 1]) * self.es_scale
        B = es.shape[0]
        num = torch.zeros(B, self.DEN.numel(), dtype=torch.complex64, device=es.device)
        for j in range(self.n_tx):
            num += self.EINC[None, :, j] * (es[:, j] @ self.GRH)
        bp = (num / self.DEN[None]) / self.ref
        return torch.cat([bp.real.reshape(B, 1, self.n, self.n),
                          bp.imag.reshape(B, 1, self.n, self.n)], dim=1)


def cond_batch(batch, cond):
    et = batch.get("e_text") if cond in ("B", "D") else None
    ei = batch.get("e_img") if cond in ("C", "D") else None
    return (et.to(DEV) if et is not None else None,
            ei.to(DEV) if ei is not None else None)


def pca_project(fit, mats, k):
    """Unsupervised projection fitted on the train pool only.

    A frozen 512-d CLIP embedding feeding a 512->128 adapter is 65k trainable
    weights, which fifty samples cannot fit: the adapter memorises the
    fifty captions and the condition turns into noise at test time. Projecting
    the embedding onto its leading directions first cuts the adapter to a few
    thousand weights without touching the encoder.
    """
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    w = vt[:k].T.astype(np.float32)
    return [(m - mu) @ w for m in mats]


def gauss_kernel(device, sigma=1.0, r=2):
    ax = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    g = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    k = torch.outer(g, g)
    k = k / k.sum()
    return k.reshape(1, 1, 2 * r + 1, 2 * r + 1)


def spatial_prior(mb, oracle, mode="pool", gen=None):
    """Occupancy prior at k x k cells, under three ways of forming it.

    pool  pools the ground-truth mask, so the cells carry the true support.
    rand  keeps the occupancy density of each scene but places the cells at
          random, which removes the spatial content and keeps the amount.
    blur  smooths the ground-truth mask before pooling, which keeps the
          location and softens the boundary.
    """
    mb = mb.reshape(-1, 1, 64, 64).float()
    if mode == "pool":
        return F.avg_pool2d(mb, 64 // oracle)
    if mode == "rand":
        p = F.avg_pool2d(mb, 64 // oracle).mean(dim=(2, 3), keepdim=True)
        if gen is None:
            gen = torch.Generator(device=mb.device).manual_seed(1234)
        u = torch.rand(mb.shape[0], 1, oracle, oracle, device=mb.device, generator=gen)
        return (u < p).float()
    if mode == "blur":
        mb2 = F.conv2d(mb, gauss_kernel(mb.device), padding=2)
        return F.avg_pool2d(mb2, 64 // oracle)
    raise ValueError(mode)


@torch.no_grad()
def evaluate(model, ds, cond, snr, seed, bpk, oracle=0, bs=64, mask_mode="pool"):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 7777)
    preds, trues, masks = [], [], []
    for i in range(0, len(ds), bs):
        idx = range(i, min(i + bs, len(ds)))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in idx]).to(DEV)
        keys = [k for k in ("e_text", "e_img") if k in ds[0]]
        et, ei = cond_batch({k: torch.stack([ds[j][k] for j in idx]) for k in keys}, cond) \
            if keys else (None, None)
        es = add_noise(es, snr, gen)
        sp = None
        if oracle:
            mb = torch.stack([ds[j]["mask"].float() for j in idx]).to(DEV)
            sp = spatial_prior(mb, oracle, mask_mode, gen)
        out = model.infer(es, bpk(es), et, ei, sprior=sp)
        preds.append(out.cpu().numpy())
        trues.append(chi.cpu().numpy())
        masks.append(torch.stack([ds[j]["mask"] for j in idx]).cpu().numpy())
    return summarise(np.concatenate(preds), np.concatenate(trues), np.concatenate(masks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list("ABCD"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--patience", type=int, default=2000, help="in steps")
    ap.add_argument("--eval_steps", type=int, default=250)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--snr", type=float, default=30.0, help="training SNR in dB")
    ap.add_argument("--init", default="", help="checkpoint to start from")
    ap.add_argument("--oracle", type=int, default=0,
                    help="side of the true-support grid fed as spatial prior, 0 disables")
    ap.add_argument("--mask_mode", default="pool", choices=["pool", "rand", "blur"],
                    help="pool uses the ground-truth support, rand places the same "
                         "occupancy at random, blur smooths the support before pooling")
    ap.add_argument("--exclude_n", type=int, default=0,
                    help="hold out the first N ids drawn by --exclude_seed, so that a "
                         "pretraining run never sees the few-shot subset")
    ap.add_argument("--exclude_seed", type=int, default=0)
    ap.add_argument("--subset_seed", type=int, default=-1,
                    help="seed that chooses the few-shot subset; -1 ties it to --seed")
    ap.add_argument("--freeze_body", action="store_true",
                    help="train only the 91k conditioner, keep the generator frozen")
    ap.add_argument("--keep_shapes", default="",
                    help="comma list of shapes; a sample is kept only if every target "
                         "carries one of them, which builds the base/novel split")
    ap.add_argument("--eval_shapes", default="",
                    help="comma list of shapes; restrict validation and test to samples "
                         "whose targets all carry one of them")
    ap.add_argument("--only_count", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--emb_tag", default="clip32",
                    help="which text embedding file to read, emb_<tag>_<split>.npy")
    ap.add_argument("--pca_fit_n", type=int, default=0,
                    help="hold out this many ids from the PCA fit, independently of exclude_n; "
                         "used by adaptation runs that train on those ids")
    ap.add_argument("--pca_fit_seed", type=int, default=0)
    ap.add_argument("--pca_pool", type=int, default=0,
                    help="1 fits the PCA on the whole pool, held-out subset included, "
                         "which reproduces the earlier protocol; 0 excludes the held-out ids")
    ap.add_argument("--pca_fit_tag", default="",
                    help="fit the projection on emb_<tag>_train_pool instead of the "
                         "condition file; keeps two conditions on one basis so they "
                         "differ only in the embeddings being projected")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    scale, _ = compute_scale("train_pool")
    emb_dir = os.environ.get("SEM_DATA_DIR") or os.path.join(ROOT, "data")

    def emb(name):
        p = os.path.join(emb_dir, name)
        return np.load(p) if os.path.exists(p) else None

    text_pool, text_val, text_test = (emb(f"emb_{a.emb_tag}_{s}.npy")
                                      for s in ("train_pool", "val", "test"))
    img_pool, img_val, img_test = (emb(f"emb_dino_{s}.npy")
                                   for s in ("train_pool", "val", "test"))
    has_img = img_pool is not None and img_val is not None and img_test is not None
    if a.cond in "CD" and not has_img:
        raise SystemExit("image embeddings missing, run code/data/encode_images.py first")
    if a.cond in "BD" and text_pool is None:
        raise SystemExit("text embeddings missing, run code/probe/semantic_probe.py")

    D_EMB = 32
    if text_pool is not None:
        fit = text_pool
        if a.pca_fit_tag:
            fit = emb(f"emb_{a.pca_fit_tag}_train_pool.npy")
            if fit is None:
                raise SystemExit(f"pca_fit_tag {a.pca_fit_tag} has no train_pool embedding")
            print(f"  projection fitted on emb_{a.pca_fit_tag}, shared basis", flush=True)
        _pn = a.pca_fit_n or (0 if a.pca_pool else a.exclude_n)
        if _pn:
            keep = np.setdiff1d(np.arange(len(fit)),
                                subset(len(fit), _pn, a.pca_fit_seed if a.pca_fit_n else a.exclude_seed))
            fit = fit[keep]
            print(f"  PCA fitted on {len(fit)} pretraining captions", flush=True)
        text_pool, text_val, text_test = pca_project(fit, [text_pool, text_val, text_test], D_EMB)
    if has_img:
        fit_i = img_pool
        _pn_i = a.pca_fit_n or (0 if a.pca_pool else a.exclude_n)
        if _pn_i:
            keep = np.setdiff1d(np.arange(len(img_pool)),
                                subset(len(img_pool), _pn_i, a.pca_fit_seed if a.pca_fit_n else a.exclude_seed))
            fit_i = img_pool[keep]
        img_pool, img_val, img_test = pca_project(fit_i, [img_pool, img_val, img_test], D_EMB)

    train_ds = ScatteringSet("train_pool", es_scale=scale, text_emb=text_pool,
                             img_emb=img_pool if a.cond in "CD" else None)
    val_ds = ScatteringSet("val", es_scale=scale, text_emb=text_val,
                           img_emb=img_val if a.cond in "CD" else None)
    test_ds = ScatteringSet("test", es_scale=scale, text_emb=text_test,
                            img_emb=img_test if a.cond in "CD" else None)

    ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(train_ds.meta, ref, es_scale=scale)

    if a.eval_shapes:
        from torch.utils.data import Subset
        keep_e = set(a.eval_shapes.split(","))
        for name, ds in (("val", val_ds), ("test", test_ds)):
            ids = [i for i, s in enumerate(ds.meta["samples"])
                   if all(t["shape"] in keep_e for t in s["targets"])]
            if name == "val":
                val_ds = Subset(ds, ids)
            else:
                test_ds = Subset(ds, ids)
            print(f"  {name} restricted to {len(ids)} samples", flush=True)

    idx = subset(len(train_ds), a.n, a.seed)
    if a.keep_shapes or a.only_count:
        keep = set(a.keep_shapes.split(",")) if a.keep_shapes else None
        cand = []
        for i, s in enumerate(train_ds.meta["samples"]):
            if keep is not None and not all(t["shape"] in keep for t in s["targets"]):
                continue
            if a.only_count and s["n"] != a.only_count:
                continue
            cand.append(i)
        cand = np.array(cand, dtype=int)
        sel = subset(len(cand), min(a.n, len(cand)), a.seed if a.subset_seed < 0 else a.subset_seed)
        idx = cand[sel]
        print(f"  restricted pool {len(cand)} -> {len(idx)} sampled", flush=True)
    elif a.subset_seed >= 0:
        idx = subset(len(train_ds), a.n, a.subset_seed)
    if a.exclude_n:
        hold = set(subset(len(train_ds), a.exclude_n, a.exclude_seed).tolist())
        idx = np.array([i for i in idx if i not in hold])
        print(f"  held out {len(hold)} ids -> {len(idx)} training samples", flush=True)
    x = torch.from_numpy(train_ds.x[idx])
    chi = torch.from_numpy(train_ds.chi[idx])
    et_all = torch.from_numpy(text_pool[idx]) if a.cond in "BD" else None
    ei_all = torch.from_numpy(img_pool[idx]) if a.cond in "CD" else None
    mask_all = (torch.stack([train_ds[j]["mask"].float() for j in idx])
                if a.oracle else None)

    img_dim = D_EMB
    model = CondVAE(d_text=D_EMB, d_img=D_EMB).to(DEV)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=DEV))
        print(f"  init from {os.path.basename(a.init)}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    if a.freeze_body:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.cond.parameters():
            p.requires_grad_(True)
        n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  frozen body, training {n_par} conditioner weights", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    g_cpu = torch.Generator().manual_seed(a.seed + 100)
    g_gpu = torch.Generator(device=DEV).manual_seed(a.seed + 101)
    g_mask = torch.Generator(device=DEV).manual_seed(a.seed + 102)

    best = dict(nmse=1e9, step=-1, state=None)
    hist = []
    t0 = time.time()
    N = len(idx)
    bs = max(2, min(a.bs, N))
    spe = max(1, N // bs)
    n_ep = int(math.ceil(a.steps / spe))

    step = 0
    stop = False
    for ep in range(n_ep):
        model.train()
        perm = torch.randperm(N, generator=g_cpu)
        ep_loss = 0.0
        n_b = 0
        for s in range(spe):
            if step >= a.steps:
                break
            b = perm[s * bs:(s + 1) * bs]
            if len(b) < 2:
                continue
            es_b = x[b].to(DEV, non_blocking=True)
            chi_b = chi[b].to(DEV, non_blocking=True)
            et_b = et_all[b].to(DEV) if et_all is not None else None
            ei_b = ei_all[b].to(DEV) if ei_all is not None else None
            es_b = add_noise(es_b, a.snr, g_gpu)
            bp_b = bpk(es_b)
            sp_b = (spatial_prior(mask_all[b].to(DEV), a.oracle, a.mask_mode, g_mask)
                    if a.oracle else None)
            out, mu, lv = model(es_b, bp_b, et_b, ei_b, chi_b, sprior=sp_b)
            loss, parts = vae_loss(out, chi_b, mu, lv, beta=a.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += loss.item()
            n_b += 1

            if step % a.eval_steps == 0 or step == a.steps:
                v = evaluate(model, val_ds, a.cond, a.snr, a.seed, bpk, a.oracle, mask_mode=a.mask_mode)
                hist.append(dict(step=step, loss=ep_loss / max(1, n_b),
                                 val_nmse=v["nmse"], val_ssim=v["ssim"]))
                if v["nmse"] < best["nmse"]:
                    best = dict(nmse=v["nmse"], step=step,
                                state={k: t.detach().clone()
                                       for k, t in model.state_dict().items()})
                print(f"  step {step:5d} loss {ep_loss/max(1,n_b):.4f} "
                      f"valNMSE {v['nmse']:.4f} best@{best['step']} {time.time()-t0:.0f}s",
                      flush=True)
                if step - best["step"] >= a.patience:
                    stop = True
                    break
        if stop or step >= a.steps:
            break

    model.load_state_dict(best["state"])
    res = dict(cond=a.cond, n=a.n, n_actual=N, seed=a.seed, tag=a.tag, params=n_par,
               steps_run=step, best_step=best["step"], best_val_nmse=best["nmse"],
               seconds=round(time.time() - t0, 1),
               lr=a.lr, beta=a.beta, snr=a.snr, bs=bs, steps=a.steps, oracle=a.oracle,
               init=os.path.basename(a.init) if a.init else "",
               val=evaluate(model, val_ds, a.cond, a.snr, a.seed, bpk, a.oracle, mask_mode=a.mask_mode),
               test30=evaluate(model, test_ds, a.cond, 30.0, a.seed, bpk, a.oracle, mask_mode=a.mask_mode),
               test20=evaluate(model, test_ds, a.cond, 20.0, a.seed, bpk, a.oracle, mask_mode=a.mask_mode),
               test10=evaluate(model, test_ds, a.cond, 10.0, a.seed, bpk, a.oracle, mask_mode=a.mask_mode),
               hist=hist)
    name = f"{a.tag}_{a.cond}_{a.n}_{a.seed}"
    with open(os.path.join(ROOT, "results", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    torch.save(best["state"], os.path.join(ROOT, "results", name + ".pt"))

    cfg = dict(cond=a.cond, n=a.n, seed=a.seed, steps=a.steps, bs=bs, lr=a.lr,
               beta=a.beta, snr=a.snr, oracle=a.oracle, params=n_par,
               d_text=D_EMB, d_img=D_EMB, init=os.path.basename(a.init) if a.init else "",
               subset_N=a.n, subset_ids=[int(i) for i in idx],
               freeze_body=bool(a.freeze_body), keep_shapes=a.keep_shapes,
               only_count=a.only_count,
               subset_seed=a.subset_seed if a.subset_seed >= 0 else a.seed,
               exclude_n=a.exclude_n, exclude_seed=a.exclude_seed,
               emb_tag=a.emb_tag, pca_fit_tag=a.pca_fit_tag)
    with open(os.path.join(ROOT, "results", name + "_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    if hist:
        with open(os.path.join(ROOT, "results", name + "_train_log.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)

    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(a.seed + 999)
    preds, trues = [], []
    with torch.no_grad():
        for i in range(len(test_ds)):
            it = test_ds[i]
            keys = [k for k in ("e_text", "e_img") if k in it]
            et, ei = cond_batch({k: it[k][None] for k in keys}, a.cond) if keys else (None, None)
            es = add_noise(it["es"][None].to(DEV), 30.0, gen)
            sp = (spatial_prior(it["mask"].float().reshape(1, 64, 64).to(DEV),
                                a.oracle, a.mask_mode, gen)
                  if a.oracle else None)
            preds.append(model.infer(es, bpk(es), et, ei, sprior=sp)[0].cpu().numpy())
            trues.append(it["chi"].numpy())
    np.savez(os.path.join(ROOT, "results", name + "_pred.npz"),
             pred=np.stack(preds), true=np.stack(trues))

    print(f"[{name}] steps {step} best@{best['step']} | test30 NMSE {res['test30']['nmse']:.4f} "
          f"SSIM {res['test30']['ssim']:.4f} | test20 {res['test20']['nmse']:.4f} "
          f"| test10 {res['test10']['nmse']:.4f} | {res['seconds']}s | {n_par/1e6:.2f}M")


if __name__ == "__main__":
    main()
