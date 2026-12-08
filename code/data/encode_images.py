"""Frozen DINOv2 embeddings of the coarse reference sketches.

The sketch is a 16x16 occupancy map upsampled to 224x224, i.e. four times
coarser than the reconstruction grid, so the image condition carries
placement and rough shape but not the answer.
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

from data.dataset import load_split, SKETCH, IMG_SIZE

MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def encode(split, model_name, bs=32):
    d, meta = load_split(split)
    mask = torch.from_numpy(d["mask"].astype(np.float32))[:, None]
    from transformers import AutoModel
    m = AutoModel.from_pretrained(model_name).eval().cuda()
    dim = m.config.hidden_size
    out = np.empty((len(mask), dim), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(mask), bs):
            mm = mask[i:i + bs].cuda()
            pooled = F.avg_pool2d(mm, kernel_size=64 // SKETCH)
            sk = (pooled > 0.30).float()
            up = F.interpolate(sk, size=(IMG_SIZE, IMG_SIZE), mode="nearest").repeat(1, 3, 1, 1)
            up = (up - MEAN.to("cuda")) / STD.to("cuda")
            emb = m(pixel_values=up).last_hidden_state[:, 0]
            out[i:i + bs] = emb.float().cpu().numpy()
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    # report how much the sketch still reveals
    area = (mask.reshape(len(mask), -1).mean(1) > 0).float().mean()
    print(f"{split}: sketch emb {out.shape}, dim {dim}, coarse area frac {area:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--tag", default="dino")
    a = ap.parse_args()
    for split in ("train_pool", "val", "test"):
        emb = encode(split, a.model)
        np.save(os.path.join(ROOT, "data", f"emb_{a.tag}_{split}.npy"), emb)
        print(f"saved emb_{a.tag}_{split}.npy")


if __name__ == "__main__":
    main()
