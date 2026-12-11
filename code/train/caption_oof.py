"""Five-fold cross-fitting of the caption predictor.

The published deployment arm trains the generator on captions that the
predictor produced for scenes it had already seen. At test time the predictor
meets unseen scenes, so the training captions are easier than the ones the
deployed system will supply, and the generator could in principle be tuned to a
cleaner condition distribution than it will ever receive.

This script removes that asymmetry. The 4450 pretraining scenes are split into
five folds; five predictors are trained, each on four folds, and each predicts
the fold it did not see. Every pretraining scene then carries a caption written
by a predictor that never saw it, while the validation and test captions stay
exactly the ones the deployment arm used. The generator retrained on this
condition differs from the published one in the training captions alone.

The fifty scenes held out of pretraining (exclude_seed 0, the adaptation set)
are not used for training, so their rows are filled from the final predictor and
are marked as such in the output.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from train import train_caption as tc
from train.train_occ import subset

DEV = tc.DEV


def batch_labels(lab):
    n = torch.tensor([x[0] for x in lab]).long().to(DEV)
    lv = torch.tensor([x[1] for x in lab]).long().to(DEV)
    sh = torch.tensor([x[2] for x in lab]).long().to(DEV)
    ce_ = torch.tensor([x[3] for x in lab]).long().to(DEV)
    cnt = torch.tensor([[1.0 if k < x[4] else 0.0 for k in range(3)] for x in lab])
    return n, lv, sh, ce_, cnt


def fit_predictor(bp_tr, lab_tr, bp_va, lab_va, seed, epochs, bs, lr, tag=""):
    """Same optimiser, schedule and model selection as train_caption.py."""
    torch.manual_seed(seed)
    net = tc.CaptionNet(in_ch=3).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    N = len(bp_tr)
    best = dict(loss=1e9, state=None, epoch=-1)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N)
        tot, nb = 0.0, 0
        for s in range(0, N, bs):
            b = perm[s:s + bs]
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
            pc, pl, _, _ = net(bp_va.to(DEV))
            v = ce(pc, n).item() + ce(pl, lv).item()
        if v < best["loss"]:
            best = dict(loss=v, epoch=ep,
                        state={k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best["state"])
    net.eval()
    return net, best


@torch.no_grad()
def predict(net, bp):
    pc, pl, ps, pcl = net(bp.to(DEV))
    return (pc.argmax(1).cpu().numpy(), pl.argmax(1).cpu().numpy(),
            ps.argmax(2).cpu().numpy(), pcl.argmax(2).cpu().numpy())


def captions_of(pc, pl, ps, pcl):
    return [tc.make_caption(int(pc[i]) + 1, int(pl[i]), ps[i], pcl[i]) for i in range(len(pc))]


def accuracy(labs, pc, pl, ps, pcl):
    """Set-matched accuracy, identical to the protocol of train_caption.py."""
    c_ok = l_ok = s_ok = k_ok = 0.0
    for i, (n_i, lv, shp, cel, n_true) in enumerate(labs):
        n_hat = int(pc[i]) + 1
        c_ok += (n_hat == n_true)
        l_ok += (int(pl[i]) == lv)
        if n_hat == n_true:
            s, c = tc.set_acc(ps[i], pcl[i], n_true, shp, cel)
            s_ok += s; k_ok += c
    N = len(labs)
    return dict(count=float(c_ok / N), level=float(l_ok / N),
                shape=float(s_ok / N), cell=float(k_ok / N))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_seed", type=int, default=0)
    ap.add_argument("--tag", default="oof")
    ap.add_argument("--base_tag", default="est",
                    help="published predictor whose val/test captions are reused")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold_seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--exclude_n", type=int, default=50)
    ap.add_argument("--exclude_seed", type=int, default=0)
    ap.add_argument("--probe_epochs", type=int, default=0,
                    help="if set, train one fold for this many epochs and stop")
    a = ap.parse_args()

    t0 = time.time()
    scale, _ = compute_scale("train_pool")
    tr = ScatteringSet("train_pool", es_scale=scale)
    va = ScatteringSet("val", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = tc.BackProjector(tr.meta, ref, es_scale=scale)

    bp_pool = tc.bp_of(tr, bpk, a.snr, a.pred_seed + 11)
    bp_val = tc.bp_of(va, bpk, a.snr, a.pred_seed + 12)
    lab_pool = tc.targets_of(tr.meta)
    lab_val = tc.targets_of(va.meta)
    print(f"bp prepared {time.time() - t0:.0f}s  pool {len(bp_pool)}  val {len(bp_val)}", flush=True)

    hold = set(subset(len(tr), a.exclude_n, a.exclude_seed).tolist())
    fit_ids = np.array([i for i in range(len(tr)) if i not in hold])
    rng = np.random.default_rng(a.fold_seed)
    perm = rng.permutation(len(fit_ids))
    chunks = np.array_split(perm, a.folds)

    # Start from the published predictor: it supplies the fifty held-out rows,
    # which never enter generator training, and a floor for the OOF rows.
    base = tc.CaptionNet(in_ch=3).to(DEV)
    base.load_state_dict(torch.load(os.path.join(ROOT, "results", f"caption_{a.base_tag}.pt"),
                                    map_location=DEV))
    base.eval()
    pc, pl, ps, pcl = predict(base, bp_pool)
    caps_all = captions_of(pc, pl, ps, pcl)

    folds = []
    for k, ch in enumerate(chunks):
        if a.probe_epochs:
            epochs = a.probe_epochs
        else:
            epochs = a.epochs
        te_idx = fit_ids[ch]
        tr_idx = np.setdiff1d(fit_ids, te_idx)
        t1 = time.time()
        net, best = fit_predictor(bp_pool[torch.from_numpy(tr_idx)],
                                  [lab_pool[i] for i in tr_idx],
                                  bp_val, lab_val,
                                  seed=a.pred_seed * 100 + k, epochs=epochs,
                                  bs=a.bs, lr=a.lr)
        pc_k, pl_k, ps_k, pcl_k = predict(net, bp_pool[torch.from_numpy(te_idx)])
        labs_k = [lab_pool[i] for i in te_idx]
        acc_k = accuracy(labs_k, pc_k, pl_k, ps_k, pcl_k)
        caps_k = captions_of(pc_k, pl_k, ps_k, pcl_k)
        # The same model on the rows it did see separates a smaller training set
        # from the cost of generalising: both are folded into the out-of-fold
        # number, and only the second one is what cross-fitting is meant to expose.
        pc_i, pl_i, ps_i, pcl_i = predict(net, bp_pool[torch.from_numpy(tr_idx)])
        acc_in = accuracy([lab_pool[i] for i in tr_idx], pc_i, pl_i, ps_i, pcl_i)
        for i, c in zip(te_idx.tolist(), caps_k):
            caps_all[i] = c
        folds.append(dict(fold=k, n_train=int(len(tr_idx)), n_test=int(len(te_idx)),
                          val_loss=round(best["loss"], 4), best_epoch=int(best["epoch"]),
                          seconds=round(time.time() - t1, 1),
                          acc={kk: round(vv, 4) for kk, vv in acc_k.items()},
                          acc_in_sample={kk: round(vv, 4) for kk, vv in acc_in.items()}))
        print(f"  fold {k}: train {len(tr_idx)} test {len(te_idx)} "
              f"val {best['loss']:.3f}@{best['epoch']} "
              f"oof shape {acc_k['shape']:.3f} cell {acc_k['cell']:.3f} level {acc_k['level']:.3f} | "
              f"in-sample level {acc_in['level']:.3f} shape {acc_in['shape']:.3f} "
              f"{time.time() - t1:.0f}s", flush=True)
        if a.probe_epochs:
            print("probe only, nothing written", flush=True)
            return

    # OOF accuracy over the 4450 pretraining scenes, pooled from the fold counts
    n_tot = sum(f["n_test"] for f in folds)
    pooled = {k: sum(f["acc"][k] * f["n_test"] for f in folds) / n_tot
              for k in ("count", "level", "shape", "cell")}
    pooled_in = {k: sum(f["acc_in_sample"][k] * f["n_train"] for f in folds)
                 / sum(f["n_train"] for f in folds)
                 for k in ("count", "level", "shape", "cell")}
    print("OOF accuracy: " + " ".join(f"{k} {v:.3f}" for k, v in pooled.items()), flush=True)
    print("same models in-sample: " + " ".join(f"{k} {v:.3f}" for k, v in pooled_in.items()),
          flush=True)

    with open(os.path.join(ROOT, "results", f"oof_captions_{a.tag}.json"), "w",
              encoding="utf-8") as f:
        json.dump(caps_all, f)
    print(f"captions cached: results/oof_captions_{a.tag}.json", flush=True)

    tok = None
    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    mdl = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEV).eval()

    def encode(texts, bs=256):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = tok(texts[i:i + bs], padding=True, truncation=True, return_tensors="pt").to(DEV)
                h = mdl(**b).last_hidden_state
                pos = b["input_ids"].argmax(dim=1)
                e = h[torch.arange(len(pos), device=DEV), pos]
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    emb = encode(caps_all)
    np.save(os.path.join(ROOT, "data", f"emb_{a.tag}_train_pool.npy"), emb)
    for split in ("val", "test"):
        src = np.load(os.path.join(ROOT, "data", f"emb_{a.base_tag}_{split}.npy"))
        np.save(os.path.join(ROOT, "data", f"emb_{a.tag}_{split}.npy"), src)
    caps_in = captions_of(pc, pl, ps, pcl)
    changed = sum(caps_all[i] != caps_in[i] for i in fit_ids.tolist())
    print(f"emb_{a.tag}: pool {emb.shape}; {changed}/{len(fit_ids)} captions differ from in-sample",
          flush=True)

    out = dict(tag=a.tag, pred_seed=a.pred_seed, base_tag=a.base_tag, folds=a.folds,
               fold_seed=a.fold_seed, epochs=a.epochs,
               n_fit=int(len(fit_ids)), n_hold=int(len(hold)),
               oof_acc=pooled, in_sample_acc=pooled_in, per_fold=folds,
               captions_changed=int(changed),
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(ROOT, "results", f"caption_{a.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
