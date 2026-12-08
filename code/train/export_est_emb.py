"""Export CLIP embeddings of estimated captions for the full training pool.

train_caption.py writes the train_pool embedding for the 4450-sample fitting
subset only; train_run.py indexes the full 4500-row pool, so this script redoes
the export in pool order.
"""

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

scale, _ = compute_scale("train_pool")
ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
bpk = tc.BackProjector(ScatteringSet("train_pool", es_scale=scale).meta, ref, es_scale=scale)

net = tc.CaptionNet(in_ch=3).to(DEV)
net.load_state_dict(torch.load(os.path.join(ROOT, "results", "caption_est.pt"), map_location=DEV))
net.eval()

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
            out.append(F.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


for split in ("train_pool", "val", "test"):
    ds = ScatteringSet(split, es_scale=scale)
    bp_x = tc.bp_of(ds, bpk, 30.0, 11).detach()
    with torch.no_grad():
        pc, pl, ps, pcl = net(bp_x.to(DEV))
    pc = pc.argmax(1).cpu().numpy(); pl = pl.argmax(1).cpu().numpy()
    ps = ps.argmax(2).cpu().numpy(); pcl = pcl.argmax(2).cpu().numpy()
    texts = [tc.make_caption(int(pc[i]) + 1, int(pl[i]), ps[i], pcl[i]) for i in range(len(bp_x))]
    emb = encode(texts)
    np.save(os.path.join(ROOT, "data", f"emb_est_{split}.npy"), emb)
    print(f"{split}: {emb.shape}", flush=True)
