"""Train the second architecture under three semantic conditions.

The split, the noise model, the back-projection operator, the few-shot
exclusion and the metric are those of the conditional study. The only change is
the reconstruction network, so a comparison across conditions inside this
script carries the same design as Table III of the paper and a comparison
against the conditional backbone tests the attribution across architectures.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale, load_split
from eval.metrics import summarise
from models.cond_unet import CondUNet
from train.train_run import (BackProjector, add_noise, pca_project, subset)

DEV = "cuda"
D_COND = 32


def nmse_loss(pred, true):
    num = (pred - true).pow(2).sum(dim=(1, 2, 3))
    den = true.pow(2).sum(dim=(1, 2, 3))
    return (num / den.clamp_min(1e-12)).mean()


@torch.no_grad()
def evaluate(model, ds, cond_mat, snr, seed, bpk, bs=64):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 7777)
    preds, trues, masks = [], [], []
    for i in range(0, len(ds), bs):
        idx = range(i, min(i + bs, len(ds)))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        c = cond_mat[i:i + bs].to(DEV)
        preds.append(model(bpk(es), c).cpu().numpy())
        trues.append(chi.cpu().numpy())
        masks.append(torch.stack([ds[j]["mask"] for j in idx]).cpu().numpy())
    return summarise(np.concatenate(preds), np.concatenate(trues),
                     np.concatenate(masks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["A", "B", "C"])
    ap.add_argument("--n", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval_steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--exclude_n", type=int, default=50)
    ap.add_argument("--exclude_seed", type=int, default=0)
    ap.add_argument("--emb_tag", default="clip32")
    ap.add_argument("--tag", default="CU")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")

    def emb(name):
        p = os.path.join(emb_dir, name)
        return np.load(p) if os.path.exists(p) else None

    if a.cond == "B":
        raw = [emb(f"emb_{a.emb_tag}_{s}.npy") for s in ("train_pool", "val", "test")]
        fit = raw[0]
        if a.exclude_n:
            keep = np.setdiff1d(np.arange(len(fit)),
                                subset(len(fit), a.exclude_n, a.exclude_seed))
            fit = fit[keep]
        mats = pca_project(fit, raw, D_COND)
    elif a.cond == "C":
        mats = [emb(f"emb_struct_{s}.npy") for s in ("train_pool", "val", "test")]
        if any(m is None for m in mats):
            raise SystemExit("struct embeddings missing")
        mats = [m[:, :D_COND].astype(np.float32) for m in mats]
    else:
        mats = [np.zeros((len(load_split(s)[0]["texts"]), D_COND), dtype=np.float32)
                for s in ("train_pool", "val", "test")]

    train_ds = ScatteringSet("train_pool", es_scale=scale)
    val_ds = ScatteringSet("val", es_scale=scale)
    test_ds = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(emb_dir, "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(train_ds.meta, ref, es_scale=scale)

    idx = subset(len(train_ds), a.n, a.seed)
    if a.exclude_n:
        hold = set(subset(len(train_ds), a.exclude_n, a.exclude_seed).tolist())
        idx = np.array([i for i in idx if i not in hold])

    x = torch.from_numpy(train_ds.x[idx])
    chi = torch.from_numpy(train_ds.chi[idx])
    c_all = torch.from_numpy(mats[0][idx])
    c_val = torch.from_numpy(mats[1])
    c_test = torch.from_numpy(mats[2])

    model = CondUNet(d_cond=D_COND, base=a.base).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  CondUNet params {n_par}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    g_cpu = torch.Generator().manual_seed(a.seed + 100)
    g_gpu = torch.Generator(device=DEV).manual_seed(a.seed + 101)

    best = dict(nmse=1e9, step=-1, state=None)
    hist = []
    N = len(idx)
    bs = max(2, min(a.bs, N))
    spe = max(1, N // bs)
    n_ep = int(math.ceil(a.steps / spe))
    t0 = time.time()
    step = 0
    for ep in range(n_ep):
        model.train()
        perm = torch.randperm(N, generator=g_cpu)
        for s in range(spe):
            if step >= a.steps:
                break
            b = perm[s * bs:(s + 1) * bs]
            if len(b) < 2:
                continue
            es_b = x[b].to(DEV)
            chi_b = chi[b].to(DEV)
            c_b = c_all[b].to(DEV)
            es_b = add_noise(es_b, a.snr, g_gpu)
            out = model(bpk(es_b), c_b)
            loss = nmse_loss(out, chi_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % a.eval_steps == 0 or step == a.steps:
                v = evaluate(model, val_ds, c_val, a.snr, a.seed, bpk)
                hist.append(dict(step=step, loss=float(loss.item()),
                                 val_nmse=float(v["nmse"]), val_ssim=float(v["ssim"])))
                print(f"  {step:5d} loss {loss.item():.4f} val {v['nmse']:.4f}", flush=True)
                if v["nmse"] < best["nmse"]:
                    best = dict(nmse=float(v["nmse"]), step=step,
                                state={k: t.detach().cpu().clone()
                                       for k, t in model.state_dict().items()})
        sched.step()

    model.load_state_dict(best["state"])
    out = dict(cond=a.cond, n=a.n, n_actual=N, seed=a.seed, tag=a.tag,
               params=n_par, steps_run=step, best_step=best["step"],
               best_val_nmse=best["nmse"], seconds=time.time() - t0,
               lr=a.lr, snr=a.snr, bs=a.bs, steps=a.steps, base=a.base,
               emb_tag=a.emb_tag if a.cond == "B" else "")
    for snr in (30.0, 20.0, 10.0):
        r = evaluate(model, test_ds, c_test, snr, a.seed, bpk)
        out[f"test{int(snr)}"] = {k: float(r[k]) for k in
                                  ("nmse", "nmse_med", "nmse_std", "ssim", "cbias")}
    out["val"] = dict(nmse=float(best["nmse"]))
    out["hist"] = hist

    # predictions of the 30 dB test condition, for paired tests downstream
    with torch.no_grad():
        gen = torch.Generator(device=DEV).manual_seed(a.seed + 7777)
        preds = []
        for i in range(0, len(test_ds), 64):
            ids = range(i, min(i + 64, len(test_ds)))
            es = torch.stack([test_ds[j]["es"] for j in ids]).to(DEV)
            es = add_noise(es, 30.0, gen)
            preds.append(model(bpk(es), c_test[i:i + 64].to(DEV)).cpu().numpy())
    pred = np.concatenate(preds).astype(np.float32)

    run_dir = os.path.join(ROOT, "results", "CU", f"{a.tag}_{a.cond}_{a.n}_{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    np.savez(os.path.join(run_dir, "pred.npz"), pred=pred,
             chi=np.stack([test_ds.d["chi_re"], test_ds.d["chi_im"]], 1).astype(np.float32))
    torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint.pt"))
    print(f"  saved {run_dir}  test30 {out['test30']['nmse']:.4f}", flush=True)


if __name__ == "__main__":
    main()
