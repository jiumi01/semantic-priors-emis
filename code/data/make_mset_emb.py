"""Multiset control embedding for the shape slot.

Purpose
-------
This is the P0-3 control requested in the pre-submission review.  The released
hand-coded condition (``make_ctrl_emb.py``) records each shape slot as a
*presence* indicator, so a scene with two circular targets and a scene with one
circular target can share the same shape vector.  The text condition, read by
the frozen language encoder, does carry the count ("two circular targets").
The two conditions therefore differ in information content, not only in
representation.  This script builds a control that isolates that difference.

Strict single-variable design
-----------------------------
``mset`` is byte-for-byte identical to ``struct`` in every slot except the
shape slot:

  * count one-hot   : v[0:3]   same as struct
  * shape slot      : v[3:8]   COUNT per shape (1/2/3) instead of presence (0/1)
  * cell slot       : v[8:17]  same as struct (presence)
  * contrast one-hot: v[17:19] same as struct
  * padding         : v[19:32] zero, same as struct

Both ``struct`` and ``mset`` are read from the *same caption string*, so the
comparison hand-coded-vs-multiset changes exactly one thing: whether the shape
slot keeps the count that the caption states.  It therefore answers the review
question directly -- does the shape-count information, which presence drops,
account for the text-condition gain?  No information unavailable to the text
branch is added: the caption template lists locations as a de-duplicated set,
so a shape-to-cell correspondence is not encoded in the caption and cannot be
recovered by either branch.

The shape-count parse is exact on all 6000 captions (train_pool + val + test):
the parsed per-shape counts always sum to the scene target count in meta.

Run:  python code/data/make_mset_emb.py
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

# Same orders as make_ctrl_emb.py so columns align exactly.
CELLS = ["upper left", "upper middle", "upper right",
         "left middle", "center", "right middle",
         "lower left", "lower middle", "lower right"]
SHAPES = ["circular", "elliptical", "quadrilateral", "rectangular", "triangular"]
NUM = {"one": 1, "two": 2, "three": 3}
SHAPE_PAT = re.compile(
    r"\b(one|two|three)\s+(circular|elliptical|rectangular|triangular|quadrilateral)\s+target")


def mset_vec(text, dim=32):
    """Like struct_vec, but the shape slot holds the caption-stated count."""
    low = str(text).lower()
    cnt = 1
    for w, v in NUM.items():
        if low.startswith(w + " "):
            cnt = v
    cells = [c for c in CELLS if c in low]
    level = 1 if "high contrast" in low else 0
    shape_counts = {}
    for word, shape in SHAPE_PAT.findall(low):
        shape_counts[shape] = shape_counts.get(shape, 0) + NUM[word]

    v = np.zeros(dim, dtype=np.float32)
    v[cnt - 1] = 1.0
    for shape, k in shape_counts.items():
        v[3 + SHAPES.index(shape)] += float(k)   # COUNT, not presence
    for c in cells:
        v[8 + CELLS.index(c)] += 1.0
    v[17 + level] = 1.0
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=32)
    a = ap.parse_args()
    grand = 0
    for split in ["train_pool", "val", "test"]:
        d, _ = load_split(split)
        s = np.stack([mset_vec(t, a.dim) for t in d["texts"]])
        out = os.path.join(ROOT, "data", f"emb_mset_{split}.npy")
        np.save(out, s)
        grand += len(s)
        print(split, s.shape, "nonzero cols",
              int((np.abs(s).sum(0) > 0).sum()), "->", out)
    print("total", grand)


if __name__ == "__main__":
    main()
