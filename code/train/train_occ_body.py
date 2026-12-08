"""Backbone pretrained with *predicted* occupancy instead of the answer.

The lambda/16 backbone is trained with a ground-truth map, so at test time it
sees a distribution it never met when the map comes from a predictor. This run
trains the occupancy head on one half of the pool and the backbone on the other
half, with the predicted map as the spatial prior, so training and test share
the same imperfect map. It measures whether a learnable support closes any of
the oracle gap without touching the answer at test time.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from models.condvae import CondVAE, vae_loss
from eval.metrics import summarise
from train.train_occ import BackProjector, OccNet, with_magnitude, add_noise, subset, prepare

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIDE = 16


def occ_maps(occ, bp, in_ch):
    occ.eval()
    with torch.no_grad():
        inp = with_magnitude(bp) if in_ch == 3 else bp
        return torch.sigmoid(occ(inp))


@torch.no_grad()
def evaluate(model, occ, ds, bpk, snr, seed, in_ch, bs=64):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 555)
    preds, trues, masks = [], [], []
    for i in range(0, len(ds), bs):
        idx = range(i, min(i + bs, len(ds)))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        bp = bpk(es)
        sp = occ_maps(occ, bp, in_ch)
        out = model.infer(es, bp, sprior=sp)
        preds.append(out.cpu().numpy())
        trues.append(chi.cpu().numpy())
        masks.append(torch.stack([ds[j]["mask"] for j in idx]).cpu().numpy())
    return summarise(np.concatenate(preds), np.concatenate(trues), np.concatenate(masks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--occ_epochs", type=int, default=30)
    ap.add_argument("--in_ch", type=int, default=3, choices=[2, 3])
    ap.add_argument("--tag", default="po16p")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scale, _ = compute_scale("train_pool")
    train_ds = ScatteringSet("train_pool", es_scale=scale)
    val_ds = ScatteringSet("val", es_scale=scale)
    test_ds = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(train_ds.meta, ref, es_scale=scale)

    N = len(train_ds)
    occ_ids = np.sort(np.random.default_rng(31).permutation(N)[:2000])
    body_ids = np.array([i for i in range(N) if i not in set(occ_ids.tolist())])
    hold = set(subset(N, 50, 0).tolist())
    body_ids = np.array([i for i in body_ids if i not in hold])
    print(f"occ {len(occ_ids)} | body {len(body_ids)}", flush=True)

    t0 = time.time()
    bp_o, tg_o, _ = prepare(torch.utils.data.Subset(train_ds, occ_ids.tolist()), bpk, a.snr, a.seed, 21)
    occ = OccNet(in_ch=a.in_ch).to(DEV)
    opt = torch.optim.AdamW(occ.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(a.occ_epochs):
        occ.train()
        perm = torch.randperm(len(bp_o))
        for s in range(0, len(bp_o), 64):
            b = perm[s:s + 64]
            if len(b) < 4:
                continue
            xb = bp_o[b].to(DEV)
            xb = with_magnitude(xb) if a.in_ch == 3 else xb
            loss = lossf(occ(xb), tg_o[b].to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    print(f"  occ trained in {time.time()-t0:.0f}s", flush=True)

    # spatial priors for the body come from the predictor, never from the answer
    bp_b = prepare(torch.utils.data.Subset(train_ds, body_ids.tolist()), bpk, a.snr, a.seed, 22)[0]
    sp_b = occ_maps(occ, bp_b.to(DEV), a.in_ch).cpu()
    es_b = torch.stack([train_ds[int(i)]["es"] for i in body_ids])
    print(f"  priors {tuple(sp_b.shape)} mean {sp_b.mean():.3f}", flush=True)

    model = CondVAE(d_text=32, d_img=32).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    g_cpu = torch.Generator().manual_seed(a.seed + 100)
    g_gpu = torch.Generator(device=DEV).manual_seed(a.seed + 101)
    Nb = len(bp_b)
    bs = a.bs
    spe = max(1, Nb // bs)
    best = dict(nmse=1e9, step=-1, state=None)
    hist = []
    step = 0
    for ep in range(int(math.ceil(a.steps / spe))):
        model.train()
        perm = torch.randperm(Nb, generator=g_cpu)
        for s in range(spe):
            if step >= a.steps:
                break
            b = perm[s * bs:(s + 1) * bs]
            if len(b) < 2:
                continue
            es = es_b[b].to(DEV)     # clean field; noise is added below, bp is fresh
            chi = torch.stack([train_ds[int(body_ids[j])]["chi"] for j in b]).to(DEV)
            es = add_noise(es, a.snr, g_gpu)
            bp = bpk(es)
            sp = sp_b[b].to(DEV)
            out, mu, lv = model(es, bp, None, None, chi, sprior=sp)
            loss, _ = vae_loss(out, chi, mu, lv, beta=a.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 1000 == 0:
                v = evaluate(model, occ, val_ds, bpk, a.snr, a.seed, a.in_ch)
                hist.append(dict(step=step, val=v["nmse"]))
                print(f"  step {step:5d} valNMSE {v['nmse']:.4f} {time.time()-t0:.0f}s", flush=True)
                if v["nmse"] < best["nmse"]:
                    best = dict(nmse=v["nmse"], step=step,
                                state={k: t.detach().clone() for k, t in model.state_dict().items()})
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    res = dict(tag=a.tag, steps=a.steps, best_step=best["step"], best_val=best["nmse"],
               occ_n=len(occ_ids), body_n=len(body_ids), in_ch=a.in_ch,
               seconds=round(time.time() - t0, 1), hist=hist)
    for snr in (30.0, 20.0, 10.0):
        res[f"test{int(snr)}"] = evaluate(model, occ, test_ds, bpk, snr, a.seed, a.in_ch)
        print(f"  test{int(snr)} NMSE {res[f'test{int(snr)}']['nmse']:.4f}", flush=True)

    name = f"{a.tag}_A_{len(body_ids)}_{a.seed}"
    with open(os.path.join(ROOT, "results", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    torch.save(model.state_dict(), os.path.join(ROOT, "results", name + ".pt"))
    print(f"[{name}] done in {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
