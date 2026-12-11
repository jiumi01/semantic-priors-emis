"""Captions with one semantic slot destroyed, encoded by the same frozen CLIP.

Four variants, each breaking exactly one slot of the template
"<count> <shape> targets located at <locations>, <contrast> contrast.":

  loc      locations replaced by a random legal placement, count and shape kept
  shape    shape adjectives removed, count and locations kept
  count    numerals removed, shape and locations kept
  contrast contrast band replaced by "unknown"

Each variant is re-encoded and stored as emb_clip32_<tag>_<split>.npy, so a
pretraining run can be repeated with one slot cut and compared against the
untouched 0.06246.
"""

import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = "cuda"
MODEL = "openai/clip-vit-base-patch32"
PAT = re.compile(r"^(.*?) located at (.*?), (high|low) contrast\.$")
SEG = re.compile(r"(one|two|three) (\w+) target")
POS = ["upper left", "upper middle", "upper right",
       "left middle", "center", "right middle",
       "lower left", "lower middle", "lower right"]
WORD = {1: "one", 2: "two", 3: "three"}


def build(cap, kind, rng):
    m = PAT.match(cap)
    if not m:
        return cap
    head, locs, con = m.group(1), m.group(2), m.group(3)
    segs = [s for s in SEG.finditer(head)]
    n = sum({"one": 1, "two": 2, "three": 3}[s.group(1)] for s in segs)
    shapes = [s.group(2) for s in segs]
    if kind == "loc":
        pick = [POS[i] for i in rng.permutation(len(POS))[:n]]
        if n == 1:
            new_l = f"the {pick[0]}"
        elif n == 2:
            new_l = f"the {pick[0]} and the {pick[1]}"
        else:
            new_l = f"the {pick[0]}, the {pick[1]} and the {pick[2]}"
        return f"{head} located at {new_l}, {con} contrast."
    if kind == "shape":
        return f"{WORD[n]} target{'s' if n > 1 else ''} located at {locs}, {con} contrast."
    if kind == "count":
        uniq = list(dict.fromkeys(shapes))
        return (f"{' and '.join(uniq)} target{'s' if n > 1 else ''} "
                f"located at {locs}, {con} contrast.")
    if kind == "contrast":
        return f"{head} located at {locs}, unknown contrast."
    raise ValueError(kind)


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
    kinds = sys.argv[1:] or ["loc", "shape", "count", "contrast"]
    tok = CLIPTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = CLIPTextModel.from_pretrained(MODEL, local_files_only=True).to(DEV).eval()
    for kind in kinds:
        rng = np.random.default_rng(7)
        for split in ("train_pool", "val", "test"):
            meta = json.load(open(os.path.join(ROOT, "data", f"meta_{split}.json"), encoding="utf-8"))
            caps = [s["caption"] for s in meta["samples"]]
            new = [build(c, kind, rng) for c in caps]
            with torch.no_grad():
                emb = encode(new, tok, model)
            np.save(os.path.join(ROOT, "data", f"emb_clip32_{kind}_{split}.npy"), emb)
            print(f"{kind}/{split}: {emb.shape} | {new[0]}", flush=True)
            if split == "train_pool":
                print(f"    orig: {caps[0]}", flush=True)


if __name__ == "__main__":
    main()
