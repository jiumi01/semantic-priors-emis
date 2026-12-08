"""Captions estimated from the measurement, instead of read off the answer.

A multi-head predictor reads the back-projection image and outputs the four
slots the caption template needs: count, per-target shape, per-target 3x3 cell,
and contrast band. The predicted slots are assembled into the same template,
encoded by the same frozen CLIP encoder, and projected by the same PCA. A
backbone pretrained on these estimated captions measures what the text branch
is worth when no ground-truth attribute is available at test time.

Accuracy is reported with set matching, because the order of targets carries no
meaning and a slot-by-slot comparison would understate the predictor.
"""

import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from train.train_occ import BackProjector, add_noise, with_magnitude, subset

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CELL = ["the upper left", "the upper middle", "the upper right",
        "the left middle", "the center", "the right middle",
        "the lower left", "the lower middle", "the lower right"]
ADJ = {"circle": "circular", "ellipse": "elliptical", "rect": "rectangular",
       "triangle": "triangular", "quad": "quadrilateral"}
SHAPES = ["circle", "ellipse", "rect", "triangle", "quad"]
WORD = {1: "one", 2: "two", 3: "three"}


def cell_index(cx, cy, L=2.0):
    bx = L / 6.0
    x = 0 if cx < -bx else (2 if cx > bx else 1)
    y = 0 if cy < -bx else (2 if cy > bx else 1)
    # rows: 0 upper, 1 middle, 2 lower; cols: 0 left, 1 center, 2 right
    return int(y * 3 + x)


class CaptionNet(nn.Module):
    def __init__(self, c=48, in_ch=3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
        )
        d = 2 * c
        self.count = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3))
        self.level = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))
        self.shape = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3 * 5))
        self.cell = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3 * 9))

    def forward(self, x):
        h = self.body(x)
        g = h.mean(dim=(2, 3))
        return (self.count(g), self.level(g),
                self.shape(g).reshape(-1, 3, 5),
                self.cell(g).reshape(-1, 3, 9))


def targets_of(meta, L=2.0):
    out = []
    for s in meta["samples"]:
        t = s["targets"]
        n = len(t)
        shp = [SHAPES.index(x["shape"]) for x in t] + [0] * (3 - n)
        cel = [cell_index(x["cx"], x["cy"], L) for x in t] + [4] * (3 - n)
        out.append((n - 1, s["level"], shp, cel, n))
    return out


def make_caption(n, lvl, shp, cel):
    adj = [ADJ[SHAPES[s]] for s in shp[:n]]
    uniq = list(dict.fromkeys(adj))
    if len(uniq) == 1:
        head = f"{WORD[n]} {uniq[0]} target" + ("s" if n > 1 else "")
    else:
        parts = []
        for a in uniq:
            cnt = adj.count(a)
            parts.append(f"one {a} target" if cnt == 1 else f"{WORD[cnt]} {a} targets")
        head = " and ".join(parts)
    qs = list(dict.fromkeys(CELL[c] for c in cel[:n]))
    if len(qs) == 1:
        loc = f"located at {qs[0]}"
    else:
        loc = "located at " + ", ".join(qs[:-1]) + f" and {qs[-1]}"
    con = "low contrast" if lvl == 0 else "high contrast"
    return f"{head} {loc}, {con}."


def bp_of(ds, bpk, snr, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    outs = []
    for i in range(0, len(ds), 64):
        idx = range(i, min(i + 64, len(ds)))
        es = torch.stack([ds[j]["es"] for j in idx]).to(DEV)
        es = add_noise(es, snr, gen)
        outs.append(with_magnitude(bpk(es)).cpu())
    return torch.cat(outs)


def set_acc(pred_shp, pred_cell, n, shp, cel):
    ps, pc = [], []
    js, jc = [], []
    for k in range(n):
        ps.append(pred_shp[k]); pc.append(pred_cell[k])
        js.append(shp[k]); jc.append(cel[k])
    a = np.array([ps[i] == js[j] for i in range(n) for j in range(n)]).reshape(n, n)
    r, c = linear_sum_assignment(-a.astype(float))
    s_ok = a[r, c].mean()
    b = np.array([pc[i] == jc[j] for i in range(n) for j in range(n)]).reshape(n, n)
    r2, c2 = linear_sum_assignment(-b.astype(float))
    c_ok = b[r2, c2].mean()
    return s_ok, c_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_n", type=int, default=50)
    ap.add_argument("--tag", default="est")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    scale, _ = compute_scale("train_pool")
    tr = ScatteringSet("train_pool", es_scale=scale)
    va = ScatteringSet("val", es_scale=scale)
    te = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(tr.meta, ref, es_scale=scale)

    ids = np.arange(len(tr))
    if a.exclude_n:
        hold = set(subset(len(tr), a.exclude_n, 0).tolist())
        ids = np.array([i for i in ids if i not in hold])
    t0 = time.time()
    bp_tr = bp_of(torch.utils.data.Subset(tr, ids.tolist()), bpk, a.snr, a.seed + 11)
    bp_va = bp_of(va, bpk, a.snr, a.seed + 12)
    bp_te = bp_of(te, bpk, a.snr, a.seed + 13)
    lab_tr = targets_of(tr.meta)
    lab_tr = [lab_tr[i] for i in ids]
    lab_va = targets_of(va.meta)
    lab_te = targets_of(te.meta)
    print(f"bp prepared {time.time()-t0:.0f}s", flush=True)

    net = CaptionNet(in_ch=3).to(DEV)
    print(f"caption net {sum(p.numel() for p in net.parameters())/1e3:.1f}k", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()

    def batch_labels(lab):
        n = torch.tensor([x[0] for x in lab]).long().to(DEV)
        lv = torch.tensor([x[1] for x in lab]).long().to(DEV)
        sh = torch.tensor([x[2] for x in lab]).long().to(DEV)
        ce_ = torch.tensor([x[3] for x in lab]).long().to(DEV)
        cnt = torch.tensor([[1.0 if k < x[4] else 0.0 for k in range(3)] for x in lab])
        return n, lv, sh, ce_, cnt

    N = len(bp_tr)
    best = dict(loss=1e9, state=None)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(N)
        tot, nb = 0.0, 0
        for s in range(0, N, a.bs):
            b = perm[s:s + a.bs]
            if len(b) < 4:
                continue
            xb = bp_tr[b].to(DEV)
            n, lv, sh, cel, cnt = batch_labels([lab_tr[i] for i in b.tolist()])
            pc, pl, ps, pcell = net(xb)
            loss = ce(pc, n) + ce(pl, lv)
            for k in range(3):
                m = cnt[:, k] > 0
                if m.any():
                    loss = loss + ce(ps[m, k], sh[m, k]) + ce(pcell[m, k], cel[m, k])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        net.eval()
        with torch.no_grad():
            n, lv, sh, cel, cnt = batch_labels(lab_va)
            pc, pl, ps, pcl = net(bp_va.to(DEV))
            v = ce(pc, n).item() + ce(pl, lv).item()
        print(f"  ep {ep:2d} train {tot/max(1,nb):.3f} val {v:.3f} {time.time()-t0:.0f}s", flush=True)
        if v < best["loss"]:
            best = dict(loss=v, state={k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best["state"])

    # accuracy on test with set matching
    with torch.no_grad():
        pc, pl, ps, pcl = net(bp_te.to(DEV))
    pc = pc.argmax(1).cpu().numpy()
    pl = pl.argmax(1).cpu().numpy()
    ps = ps.argmax(2).cpu().numpy()
    pcl = pcl.argmax(2).cpu().numpy()
    c_ok = l_ok = s_ok = k_ok = 0.0
    caps = []
    for i, (n_i, lv, shp, cel, n_true) in enumerate(lab_te):
        n_hat = int(pc[i]) + 1
        c_ok += (n_hat == n_true)
        l_ok += (int(pl[i]) == lv)
        if n_hat == n_true:
            s, c = set_acc(ps[i], pcl[i], n_true, shp, cel)
            s_ok += s; k_ok += c
            k_ok_den = 1
        else:
            s_ok += 0.0; k_ok += 0.0
        caps.append(make_caption(n_hat, int(pl[i]), ps[i], pcl[i]))
    Nte = len(lab_te)
    acc = dict(count=float(c_ok / Nte), level=float(l_ok / Nte),
               shape=float(s_ok / Nte), cell=float(k_ok / Nte))
    print(f"estimated caption accuracy: " +
          " ".join(f"{k} {v:.3f}" for k, v in acc.items()), flush=True)
    print(f"  sample: {caps[0]}", flush=True)
    print(f"  truth : {te.meta['samples'][0]['caption']}", flush=True)

    # encode estimated captions for every split
    tok = None
    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    mdl = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEV).eval()

    def encode(texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, return_tensors="pt").to(DEV)
            h = mdl(**b).last_hidden_state
            pos = b["input_ids"].argmax(dim=1)
            e = h[torch.arange(len(pos), device=DEV), pos]
            out.append(F.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    for split, bp_x, lab_x in (("train_pool", bp_tr, lab_tr), ("val", bp_va, lab_va), ("test", bp_te, lab_te)):
        with torch.no_grad():
            pc, pl, ps, pcl = net(bp_x.to(DEV))
        pc = pc.argmax(1).cpu().numpy(); pl = pl.argmax(1).cpu().numpy()
        ps = ps.argmax(2).cpu().numpy(); pcl = pcl.argmax(2).cpu().numpy()
        texts = [make_caption(int(pc[i]) + 1, int(pl[i]), ps[i], pcl[i]) for i in range(len(bp_x))]
        with torch.no_grad():
            emb = encode(texts)
        np.save(os.path.join(ROOT, "data", f"emb_{a.tag}_{split}.npy"), emb)
        print(f"{split}: saved {emb.shape}", flush=True)

    with open(os.path.join(ROOT, "results", f"caption_{a.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(acc=acc, params=sum(p.numel() for p in net.parameters()),
                       epochs=a.epochs, seconds=round(time.time() - t0, 1),
                       sample=caps[0], truth=te.meta["samples"][0]["caption"]), f, indent=1)
    torch.save(net.state_dict(), os.path.join(ROOT, "results", f"caption_{a.tag}.pt"))


if __name__ == "__main__":
    main()
