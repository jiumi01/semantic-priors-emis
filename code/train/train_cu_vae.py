"""Train the jump-free VAE under the same protocol as the conditional backbone.

Every schedule parameter follows the backbone runs of Table II so that the two
architectures differ in the decoder and in nothing else: 4000 steps, learning
rate 1e-3, batch 32, fifty held-out ids, validation-selected checkpoint, and
the same complex NMSE objective with the same KL weight.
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
from models.cu_vae import CuVAE
from train.train_run import (BackProjector, add_noise, pca_project, subset,
                             vae_loss)

DEV = "cuda"
D_EMB = 32


@torch.no_grad()
def evaluate(model, ds, emb, snr, seed, bpk, bs=64):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 7777)
    preds, trues, masks = [], [], []
    for i in range(0, len(ds), bs):
        ids = range(i, min(i + bs, len(ds)))
        es = torch.stack([ds[j]["es"] for j in ids]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in ids]).to(DEV)
        es = add_noise(es, snr, gen)
        e = emb[i:i + bs].to(DEV) if emb is not None else None
        preds.append(model.infer(es, bpk(es), e, None).cpu().numpy())
        trues.append(chi.cpu().numpy())
        masks.append(torch.stack([ds[j]["mask"] for j in ids]).cpu().numpy())
    return summarise(np.concatenate(preds), np.concatenate(trues),
                     np.concatenate(masks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["A", "B"])
    ap.add_argument("--emb_tag", default="clip32")
    ap.add_argument("--n", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval_steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--c", type=int, default=48)
    ap.add_argument("--arch", default="seq", choices=["seq", "unet4"],
                    help="seq removes the skip path, unet4 deepens it to four stages")
    ap.add_argument("--exclude_n", type=int, default=50)
    ap.add_argument("--exclude_seed", type=int, default=0)
    ap.add_argument("--tag", default="CU2")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scale, _ = compute_scale("train_pool")
    emb_dir = os.path.join(ROOT, "data")

    mats = [None, None, None]
    if a.cond == "B":
        raw = [np.load(os.path.join(emb_dir, f"emb_{a.emb_tag}_{s}.npy"))
               for s in ("train_pool", "val", "test")]
        fit = raw[0]
        if a.exclude_n:
            keep = np.setdiff1d(np.arange(len(fit)),
                                subset(len(fit), a.exclude_n, a.exclude_seed))
            fit = fit[keep]
        mats = pca_project(fit, raw, D_EMB)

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
    e_all = torch.from_numpy(mats[0][idx]) if mats[0] is not None else None
    e_val = torch.from_numpy(mats[1]) if mats[1] is not None else None
    e_test = torch.from_numpy(mats[2]) if mats[2] is not None else None

    model = CuVAE(z=32, d=128, c=a.c, d_text=D_EMB, d_img=D_EMB,
                  arch=a.arch).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  CuVAE params {n_par}", flush=True)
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
            e_b = e_all[b].to(DEV) if e_all is not None else None
            es_b = add_noise(es_b, a.snr, g_gpu)
            out, mu, lv = model(es_b, bpk(es_b), e_b, None, chi_b)
            loss, parts = vae_loss(out, chi_b, mu, lv, beta=a.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % a.eval_steps == 0 or step == a.steps:
                v = evaluate(model, val_ds, e_val, a.snr, a.seed, bpk)
                hist.append(dict(step=step, loss=float(loss.item()),
                                 rec=parts["rec"], kl=parts["kl"],
                                 val_nmse=float(v["nmse"]), val_ssim=float(v["ssim"])))
                print(f"  {step:5d} loss {loss.item():.4f} rec {parts['rec']:.4f} "
                      f"kl {parts['kl']:.3f} val {v['nmse']:.4f}", flush=True)
                if v["nmse"] < best["nmse"]:
                    best = dict(nmse=float(v["nmse"]), step=step,
                                state={k: t.detach().cpu().clone()
                                       for k, t in model.state_dict().items()})
        sched.step()

    model.load_state_dict(best["state"])
    out = dict(cond=a.cond, emb_tag=a.emb_tag if a.cond == "B" else "",
               n=a.n, n_actual=N, seed=a.seed, tag=a.tag, arch="CuVAE",
               params=n_par, steps_run=step, best_step=best["step"],
               best_val_nmse=best["nmse"], seconds=time.time() - t0,
               lr=a.lr, beta=a.beta, snr=a.snr, bs=a.bs, steps=a.steps, c=a.c)
    for snr in (30.0, 20.0, 10.0):
        r = evaluate(model, test_ds, e_test, snr, a.seed, bpk)
        out[f"test{int(snr)}"] = {k: float(r[k]) for k in
                                  ("nmse", "nmse_med", "nmse_std", "ssim", "cbias")}
    out["val"] = dict(nmse=float(best["nmse"]))
    out["hist"] = hist

    with torch.no_grad():
        gen = torch.Generator(device=DEV).manual_seed(a.seed + 7777)
        preds = []
        for i in range(0, len(test_ds), 64):
            ids = range(i, min(i + 64, len(test_ds)))
            es = torch.stack([test_ds[j]["es"] for j in ids]).to(DEV)
            es = add_noise(es, 30.0, gen)
            e = e_test[i:i + 64].to(DEV) if e_test is not None else None
            preds.append(model.infer(es, bpk(es), e, None).cpu().numpy())
    pred = np.concatenate(preds).astype(np.float32)

    run_dir = os.path.join(ROOT, "results", a.tag,
                           f"{a.tag}_{a.cond}_{a.emb_tag if a.cond == 'B' else 'null'}"
                           f"_{a.n}_{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    np.savez(os.path.join(run_dir, "pred.npz"), pred=pred,
             chi=np.stack([test_ds.d["chi_re"], test_ds.d["chi_im"]], 1).astype(np.float32))
    torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint.pt"))
    print(f"  saved {run_dir}  test30 {out['test30']['nmse']:.4f}", flush=True)


if __name__ == "__main__":
    main()
