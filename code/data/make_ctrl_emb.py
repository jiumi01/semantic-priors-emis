"""Control conditions for the text slot.

Two alternatives to a frozen CLIP sentence embedding, both 32-d so that the
conditioner sees exactly the same input width:

  rand   -- fixed isotropic Gaussian noise, no information at all;
  struct -- a hand-built ordinal descriptor of the same four slots the caption
            names (count, shape, cell, contrast level), one-hot / count coded
            and zero padded to 32-d.

If CLIP beats these two at equal width and equal budget, the gain is carried by
the pretrained language representation rather than by the extra input channel.
"""

import argparse
import os
import re
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import load_split

CELLS = ["upper left", "upper middle", "upper right",
         "left middle", "center", "right middle",
         "lower left", "lower middle", "lower right"]
SHAPES = ["circular", "elliptical", "quadrilateral", "rectangular", "triangular"]
NUM = {"one": 1, "two": 2, "three": 3}

def parse(text):
    low = text.lower()
    cnt = 1
    for w, v in NUM.items():
        if low.startswith(w + " "):
            cnt = v
    shapes = [s for s in SHAPES if s in low]
    cells = [c for c in CELLS if c in low]
    level = 1 if "high contrast" in low else 0
    return cnt, shapes, cells, level

def struct_vec(text, dim=32):
    cnt, shapes, cells, level = parse(text)
    v = np.zeros(dim, dtype=np.float32)
    v[cnt - 1] = 1.0
    for s in shapes:
        v[3 + SHAPES.index(s)] += 1.0
    for c in cells:
        v[8 + CELLS.index(c)] += 1.0
    v[17 + level] = 1.0
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for split in ["train_pool", "val", "test"]:
        d, _ = load_split(split)
        texts = d["texts"]
        s = np.stack([struct_vec(t, a.dim) for t in texts])
        r = rng.standard_normal((len(texts), a.dim)).astype(np.float32)
        np.save(os.path.join(ROOT, "data", f"emb_struct_{split}.npy"), s)
        np.save(os.path.join(ROOT, "data", f"emb_rand_{split}.npy"), r)
        print(split, s.shape, "struct nonzero cols", int((np.abs(s).sum(0) > 0).sum()))

if __name__ == "__main__":
    main()
