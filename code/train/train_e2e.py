"""Train the end-to-end baseline on the split of the conditional study.

The training pool is the same 4500 scenes with the 50 adaptation samples
removed, the noise model is the same, and the reported metric is the same
complex NMSE. Model selection uses the validation split, as in the
conditional runs.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from models.e2e_unet import E2EUNet
from eval.metrics import summarise

DEV = "cuda"


def subset(n_total, n_use, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.permutation(n_total)[:n_use])


def add_noise(es, snr_db, gen):
    p = es.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    sigma = (p / (10.0 ** (snr_db / 10.0))).sqrt() / np.sqrt(2.0)
    return es + sigma * torch.randn(es.shape, generator=gen,
                                    device=es.device, dtype=es.dtype)


def nmse_loss(pred, true):
    num = (pred - true).pow(2).sum(dim=(1, 2, 3))
    den = true.pow(2).sum(dim=(1, 2, 3))
    return (num / den.clamp_min(1e-12)).mean()


@torch.no_grad()
def evaluate(model, ds, snr, seed, bs=64):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 7777)
    preds, trues, masks = [], [], []
    for i in range(0, len(ds), bs):
        idx = list(range(i, min(i + bs, len(ds))))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        preds.append(model(es).cpu().numpy())
        trues.append(chi.cpu().numpy())
        masks.append(torch.stack([ds[j]["mask"] for j in idx]).numpy())
    return summarise(np.concatenate(preds), np.concatenate(trues),
                     np.concatenate(masks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval_steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--exclude_n", type=int, default=50)
    ap.add_argument("--exclude_seed", type=int, default=0)
    ap.add_argument("--tag", default="e2e")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scale, _ = compute_scale("train_pool")

    train_ds = ScatteringSet("train_pool", es_scale=scale)
    val_ds = ScatteringSet("val", es_scale=scale)
    test_ds = ScatteringSet("test", es_scale=scale)

    n_all = len(train_ds)
    hold = set(subset(n_all, a.exclude_n, a.exclude_seed).tolist())
    keep = [i for i in range(n_all) if i not in hold]
    train_ds = Subset(train_ds, keep)
    print(f"  held out {len(hold)} ids -> {len(train_ds)} training samples",
          flush=True)

    model = E2EUNet(base=a.base).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    g_cpu = torch.Generator().manual_seed(a.seed + 100)
    g_gpu = torch.Generator(device=DEV).manual_seed(a.seed + 101)

    N = len(train_ds)
    bs = max(2, min(a.bs, N))
    spe = max(1, N // bs)
    n_ep = int(np.ceil(a.steps / spe))

    best = dict(nmse=1e9, step=-1, state=None)
    hist = []
    t0 = time.time()
    step = 0
    for _ in range(n_ep):
        model.train()
        perm = torch.randperm(N, generator=g_cpu)
        ep_loss, n_b = 0.0, 0
        for s in range(spe):
            if step >= a.steps:
                break
            b = perm[s * bs:(s + 1) * bs]
            if len(b) < 2:
                continue
            es = torch.stack([train_ds[int(j)]["es"] for j in b]).to(DEV)
            chi = torch.stack([train_ds[int(j)]["chi"] for j in b]).to(DEV)
            es = add_noise(es, a.snr, g_gpu)
            pred = model(es)
            loss = nmse_loss(pred, chi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += loss.item()
            n_b += 1
            if step % a.eval_steps == 0 or step == a.steps:
                v = evaluate(model, val_ds, a.snr, a.seed)
                hist.append(dict(step=step, loss=ep_loss / max(1, n_b),
                                 val_nmse=v["nmse"], val_ssim=v["ssim"]))
                if v["nmse"] < best["nmse"]:
                    best = dict(nmse=v["nmse"], step=step,
                                state={k: t.detach().clone()
                                       for k, t in model.state_dict().items()})
                print(f"  step {step:5d} loss {ep_loss/max(1,n_b):.4f} "
                      f"valNMSE {v['nmse']:.4f} best@{best['step']} "
                      f"{time.time()-t0:.0f}s", flush=True)
        if step >= a.steps:
            break

    model.load_state_dict(best["state"])
    res = dict(kind="e2e", seed=a.seed, params=n_par, steps_run=step,
               best_step=best["step"], best_val_nmse=best["nmse"],
               seconds=round(time.time() - t0, 1), lr=a.lr, snr=a.snr, bs=bs,
               steps=a.steps, base=a.base, exclude_n=a.exclude_n,
               val=evaluate(model, val_ds, a.snr, a.seed),
               test30=evaluate(model, test_ds, 30.0, a.seed),
               test20=evaluate(model, test_ds, 20.0, a.seed),
               test10=evaluate(model, test_ds, 10.0, a.seed), hist=hist)
    name = f"{a.tag}_{a.seed}"
    with open(os.path.join(ROOT, "results", name + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    torch.save(best["state"], os.path.join(ROOT, "results", name + ".pt"))
    if hist:
        with open(os.path.join(ROOT, "results", name + "_train_log.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)
    print(f"[{name}] steps {step} best@{best['step']} | "
          f"test30 NMSE {res['test30']['nmse']:.4f} "
          f"SSIM {res['test30']['ssim']:.4f} | test20 "
          f"{res['test20']['nmse']:.4f} | test10 {res['test10']['nmse']:.4f} "
          f"| {res['seconds']}s | {n_par/1e6:.2f}M")


if __name__ == "__main__":
    main()
