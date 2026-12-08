"""Occupancy predicted from the back-propagation image, then fed as the spatial prior.

The support sweep shows the only large lever is a fine occupancy map, but the
map used there is the answer itself. This script replaces the answer with a
16x16 occupancy head trained on the back-propagation image, keeps the lambda/16
backbone frozen, and measures how much of the oracle drop survives.

Training ids exclude the fifty-sample subset used by the adaptation protocols,
so the head never sees the samples it is scored on.
"""

import argparse
import json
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
from data.bp import operators
from models.condvae import CondVAE
from eval.metrics import summarise

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIDE = 16


class BackProjector:
    def __init__(self, meta, ref, es_scale=1.0, n=64):
        Gr, Einc, den = operators(meta)
        self.GRH = torch.from_numpy(np.conj(Gr)).to(DEV)
        self.EINC = torch.from_numpy(np.conj(Einc)).to(DEV)
        self.DEN = torch.from_numpy(den).to(DEV)
        self.ref = float(ref)
        self.es_scale = float(es_scale)
        self.n_tx = len(Einc[0])

    def __call__(self, es):
        if es.shape[1] == 2:
            es = torch.complex(es[:, 0], es[:, 1]) * self.es_scale
        B = es.shape[0]
        num = torch.zeros(B, self.DEN.numel(), dtype=torch.complex64, device=es.device)
        for j in range(self.n_tx):
            num += self.EINC[None, :, j] * (es[:, j] @ self.GRH)
        bp = (num / self.DEN[None]) / self.ref
        return torch.cat([bp.real.reshape(B, 1, 64, 64),
                          bp.imag.reshape(B, 1, 64, 64)], dim=1)


def add_noise(es, snr_db, gen):
    p = es.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    sigma = (p / (10.0 ** (snr_db / 10.0))).sqrt() / np.sqrt(2.0)
    return es + sigma * torch.randn(es.shape, generator=gen, device=es.device, dtype=es.dtype)


def subset(n_total, n_use, seed):
    return np.sort(np.random.default_rng(seed).permutation(n_total)[:n_use])


class OccNet(nn.Module):
    """back-projection image -> 16x16 occupancy logits."""

    def __init__(self, c=32, in_ch=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * c, 1, 1),
        )

    def forward(self, bp):
        return self.net(bp)


def with_magnitude(bp):
    """Append log|bp| so the head sees intensity as well as phase."""
    mag = torch.log1p(bp.abs().amax(dim=1, keepdim=True) * 4.0)
    return torch.cat([bp, mag], dim=1)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2.0 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return float((1.0 - num / den).mean())


def prepare(ds, bpk, snr, seed, gen_seed):
    """Back-projection images and pooled occupancy targets for one split."""
    gen = torch.Generator(device=DEV).manual_seed(gen_seed)
    bps, tgts, masks = [], [], []
    for i in range(0, len(ds), 64):
        idx = range(i, min(i + 64, len(ds)))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        bps.append(bpk(es).cpu())
        m = torch.stack([ds[j]["mask"].float() for j in idx]).reshape(-1, 1, 64, 64)
        tgts.append(F.avg_pool2d(m, 64 // SIDE).cpu())
        masks.append(torch.stack([ds[j]["mask"] for j in idx]).cpu())
    return (torch.cat(bps), torch.cat(tgts), torch.cat(masks))


def iou_stats(pred, tgt, thr=0.5):
    p = (pred > thr).float()
    t = (tgt > thr).float()
    inter = (p * t).sum(dim=(1, 2, 3))
    union = ((p + t) > 0).float().sum(dim=(1, 2, 3))
    iou = inter / union.clamp_min(1.0)
    tp = inter
    fp = (p * (1 - t)).sum(dim=(1, 2, 3))
    fn = ((1 - p) * t).sum(dim=(1, 2, 3))
    prec = tp / (tp + fp).clamp_min(1.0)
    rec = tp / (tp + fn).clamp_min(1.0)
    return dict(iou=float(iou.mean()), prec=float(prec.mean()), rec=float(rec.mean()),
                cell_acc=float(((p == t).float().mean(dim=(1, 2, 3))).mean()),
                iou_by=dict(iou=iou.numpy().tolist()))


@torch.no_grad()
def eval_with_prior(model, occ, ds, bpk, snr, seed, mode="prob", thr=0.5, in_ch=2):
    model.eval()
    occ.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed + 4242)
    preds, trues, masks = [], [], []
    for i in range(0, len(ds), 64):
        idx = range(i, min(i + 64, len(ds)))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        chi = torch.stack([ds[j]["chi"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        bp = bpk(es)
        inp = with_magnitude(bp) if in_ch == 3 else bp
        sp = torch.sigmoid(occ(inp))
        if mode == "bin":
            sp = (sp > thr).float()
        out = model.infer(es, bp, sprior=sp)
        preds.append(out.cpu().numpy())
        trues.append(chi.cpu().numpy())
        masks.append(torch.stack([ds[j]["mask"] for j in idx]).cpu().numpy())
    return summarise(np.concatenate(preds), np.concatenate(trues), np.concatenate(masks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_n", type=int, default=50,
                    help="ids drawn by --exclude_seed are held out of occupancy training")
    ap.add_argument("--exclude_seed", type=int, default=0)
    ap.add_argument("--tag", default="occ16")
    ap.add_argument("--in_ch", type=int, default=2, choices=[2, 3],
                    help="3 appends log|bp| as a third channel")
    ap.add_argument("--dice", type=float, default=0.0, help="weight of the dice term")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scale, _ = compute_scale("train_pool")
    train_ds = ScatteringSet("train_pool", es_scale=scale)
    val_ds = ScatteringSet("val", es_scale=scale)
    test_ds = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(train_ds.meta, ref, es_scale=scale)

    ids = np.arange(len(train_ds))
    if a.exclude_n:
        hold = set(subset(len(train_ds), a.exclude_n, a.exclude_seed).tolist())
        ids = np.array([i for i in ids if i not in hold])
    print(f"occupancy training ids {len(ids)} (held out {a.exclude_n})", flush=True)

    t0 = time.time()
    bp_tr, tg_tr, _ = prepare(torch.utils.data.Subset(train_ds, ids.tolist()), bpk, a.snr, a.seed, 11)
    bp_va, tg_va, mk_va = prepare(val_ds, bpk, a.snr, a.seed, 12)
    bp_te, tg_te, mk_te = prepare(test_ds, bpk, a.snr, a.seed, 13)
    print(f"prepared bp in {time.time()-t0:.0f}s", flush=True)

    occ = OccNet(in_ch=a.in_ch).to(DEV)
    print(f"occ params {sum(p.numel() for p in occ.parameters())/1e3:.1f}k in_ch {a.in_ch}", flush=True)
    opt = torch.optim.AdamW(occ.parameters(), lr=a.lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    N = len(bp_tr)
    hist = []
    best = dict(loss=1e9, state=None, epoch=-1)
    for ep in range(a.epochs):
        occ.train()
        perm = torch.randperm(N)
        tot = 0.0
        nb = 0
        for s in range(0, N, a.bs):
            b = perm[s:s + a.bs]
            if len(b) < 4:
                continue
            xb = with_magnitude(bp_tr[b].to(DEV)) if a.in_ch == 3 else bp_tr[b].to(DEV)
            yb = tg_tr[b].to(DEV)
            out = occ(xb)
            loss = lossf(out, yb) + a.dice * dice_loss(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        occ.eval()
        with torch.no_grad():
            vb = bp_va.to(DEV)
            vb = with_magnitude(vb) if a.in_ch == 3 else vb
            vp = occ(vb)
            vloss = lossf(vp, tg_va.to(DEV)).item()
        hist.append(dict(epoch=ep, train=tot / max(1, nb), val=vloss))
        print(f"  ep {ep:2d} train {tot/max(1,nb):.4f} val {vloss:.4f} {time.time()-t0:.0f}s", flush=True)
        if vloss < best["loss"]:
            best = dict(loss=vloss, epoch=ep,
                        state={k: v.detach().clone() for k, v in occ.state_dict().items()})
    occ.load_state_dict(best["state"])

    with torch.no_grad():
        tb = bp_te.to(DEV)
        tb = with_magnitude(tb) if a.in_ch == 3 else tb
        te_logit = occ(tb)
    stat = iou_stats(torch.sigmoid(te_logit).cpu(), tg_te)
    stat.pop("iou_by")
    print(f"occupancy on test: IoU {stat['iou']:.3f} P {stat['prec']:.3f} "
          f"R {stat['rec']:.3f} cell {stat['cell_acc']:.3f}", flush=True)

    res = dict(tag=a.tag, epochs=a.epochs, best_epoch=best["epoch"],
               best_val_loss=best["loss"], hist=hist, occ=stat,
               params=sum(p.numel() for p in occ.parameters()),
               held_out=a.exclude_n, seconds=round(time.time() - t0, 1),
               protocols={})

    for side in (16, 8):
        ck = os.path.join(ROOT, "results", f"po{side}_A_4500_0.pt")
        if not os.path.exists(ck):
            continue
        model = CondVAE(d_text=32, d_img=32).to(DEV)
        model.load_state_dict(torch.load(ck, map_location=DEV))
        if side == 16:
            sweep = {}
            for thr in (0.4, 0.5, 0.6, 0.7):
                sweep[thr] = eval_with_prior(model, occ, val_ds, bpk, 30.0, a.seed,
                                             "bin", thr, a.in_ch)["nmse"]
            best_thr = min(sweep, key=sweep.get)
            print("  thr sweep on val: " +
                  " ".join(f"{t:.1f}:{v:.4f}" for t, v in sweep.items()) +
                  f" -> {best_thr:.1f}", flush=True)
        else:
            best_thr = 0.5
        for mode in ("prob", "bin"):
            got = {}
            for snr in (30.0, 20.0, 10.0):
                if side == 16:
                    got[f"test{int(snr)}"] = eval_with_prior(model, occ, test_ds, bpk, snr,
                                                             a.seed, mode, best_thr, a.in_ch)
                else:
                    # lambda/8 backbone expects an 8x8 map, so pool the 16x16 output
                    class Pooled(nn.Module):
                        def __init__(self, base, side):
                            super().__init__()
                            self.base = base
                            self.side = side

                        def forward(self, inp):
                            return F.avg_pool2d(self.base(inp), 64 // self.side)
                    got[f"test{int(snr)}"] = eval_with_prior(
                        model, Pooled(occ, side), test_ds, bpk, snr, a.seed, mode, best_thr, a.in_ch)
            res["protocols"][f"po{side}_{mode}"] = got
            print(f"  po{side} {mode}: test30 {got['test30']['nmse']:.4f} "
                  f"test20 {got['test20']['nmse']:.4f} test10 {got['test10']['nmse']:.4f}", flush=True)
        res.setdefault("thr", {})[f"po{side}"] = best_thr

    name = f"{a.tag}_{a.seed}"
    with open(os.path.join(ROOT, "results", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    torch.save(occ.state_dict(), os.path.join(ROOT, "results", name + ".pt"))
    print(f"[{name}] done in {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
