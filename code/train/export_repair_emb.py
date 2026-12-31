"""Export CLIP embeddings of shape-repaired captions for all splits.

The deployment arm trains the generator on captions predicted from the
measurement.  This script repairs a controlled fraction of the mispredicted
shape slots with the true shapes and writes the resulting embeddings under a
new tag, so train_run.py can train a generator on a caption set of known shape
fidelity.  Count, contrast band and location stay as predicted; only shape
changes.

Usage:
  python code/train/export_repair_emb.py --q 1.0 --tag rep100
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from train import train_caption as tc

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, required=True,
                    help="fraction of the count-aligned mispredicted scenes "
                         "whose shape words are replaced by the true shapes")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    scale, _ = compute_scale("train_pool")
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    net = tc.CaptionNet(in_ch=3).to(DEV)
    net.load_state_dict(torch.load(os.path.join(ROOT, "results", "caption_est.pt"),
                                   map_location=DEV))
    net.eval()

    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32",
                                        local_files_only=True)
    mdl = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32",
                                        local_files_only=True).to(DEV).eval()

    def encode(texts, bs=256):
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

    rng = np.random.default_rng(0)
    for split in ("train_pool", "val", "test"):
        ds = ScatteringSet(split, es_scale=scale)
        bpk = tc.BackProjector(ds.meta, ref, es_scale=scale)
        bp_x = tc.bp_of(ds, bpk, 30.0, 11).detach()
        n_scene = len(bp_x)
        outs = []
        with torch.no_grad():
            for i in range(0, len(bp_x), 64):
                outs.append([t.cpu() for t in net(bp_x[i:i + 64].to(DEV))])
        pc = torch.cat([o[0] for o in outs]).argmax(1).numpy()
        pl = torch.cat([o[1] for o in outs]).argmax(1).numpy()
        ps = torch.cat([o[2] for o in outs]).argmax(2).numpy()
        pcl = torch.cat([o[3] for o in outs]).argmax(2).numpy()
        del bp_x, outs
        torch.cuda.empty_cache()
        lab = tc.targets_of(ds.meta)

        caps = [tc.make_caption(int(pc[i]) + 1, int(pl[i]), ps[i], pcl[i])
                for i in range(n_scene)]
        pool = []
        for i, (lv_t, lvl_t, shp_t, cel_t, n_t) in enumerate(lab):
            if int(pc[i]) + 1 == n_t and not np.array_equal(
                    np.asarray(ps[i][:n_t]), np.asarray(shp_t[:n_t])):
                pool.append(i)
        pool = np.array(pool, dtype=int)
        if a.q <= 0:
            sel = []
        elif a.q >= 1:
            sel = pool
        else:
            sel = np.random.default_rng(0).choice(
                pool, size=int(round(a.q * len(pool))), replace=False)
        for i in sel:
            lv_t, lvl_t, shp_t, cel_t, n_t = lab[i]
            caps[i] = tc.make_caption(int(pc[i]) + 1, int(pl[i]),
                                      shp_t[:n_t], pcl[i])
        emb = encode(caps)
        np.save(os.path.join(ROOT, "data", f"emb_{a.tag}_{split}.npy"), emb)
        print(f"{split}: {emb.shape}  repaired {len(sel)}/{len(pool)}",
              flush=True)


if __name__ == "__main__":
    main()
