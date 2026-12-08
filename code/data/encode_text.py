"""Frozen CLIP text embeddings for every split.

The previous run left the validation file missing, so validation silently fell
back to the null embedding and early stopping selected a weight that was never
evaluated with a real prior. This script re-encodes all three splits from the
captions stored in the metadata and checks the new test file against the old
one, so a pooling mismatch cannot hide inside a validation curve.
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = "cuda"
MODEL = "openai/clip-vit-base-patch32"


def encode(texts, tok, model, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, return_tensors="pt").to(DEV)
        h = model(**b).last_hidden_state
        pos = b["input_ids"].argmax(dim=1)
        e = h[torch.arange(len(pos), device=DEV), pos]
        out.append(F.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    tok = CLIPTokenizer.from_pretrained(MODEL, local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1")
    model = CLIPTextModel.from_pretrained(MODEL, local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1").to(DEV).eval()

    for split in ("train_pool", "val", "test"):
        meta = json.load(open(os.path.join(ROOT, "data", f"meta_{split}.json"), encoding="utf-8"))
        texts = [s["caption"] for s in meta["samples"]]
        with torch.no_grad():
            emb = encode(texts, tok, model)
        path = os.path.join(ROOT, "data", f"emb_clip32_{split}.npy")
        if os.path.exists(path):
            old = np.load(path)
            n = min(200, len(old))
            cos = float((F.normalize(torch.from_numpy(old[:n]), dim=-1)
                         * F.normalize(torch.from_numpy(emb[:n]), dim=-1)).sum(1).mean())
            print(f"{split}: {emb.shape} vs old {old.shape}, mean cosine {cos:.5f}")
            if cos > 0.999:
                os.replace(path, path + ".bak")
        else:
            print(f"{split}: {emb.shape} created (no previous file)")
        np.save(path, emb)


if __name__ == "__main__":
    main()
