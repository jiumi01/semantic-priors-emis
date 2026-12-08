"""Turn the template caption into a deterministic coarse layout map.

A learned text-to-layout adapter cannot be fitted from fifty samples, so the
prior is instead decoded analytically: the caption is parsed into count, shape
list and azimuth list, and each azimuth cell receives one blob. This carries
exactly the information a human would read off the sentence, no more.
"""

import json
import os
import re
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

N = 64
L = 2.0

AZ = [
    ("the upper left", (-1, 1)), ("the upper right", (1, 1)),
    ("the lower left", (-1, -1)), ("the lower right", (1, -1)),
    ("the upper middle", (0, 1)), ("the lower middle", (0, -1)),
    ("the left middle", (-1, 0)), ("the right middle", (1, 0)),
    ("the center", (0, 0)),
]

ADJ = [("circular", "circle"), ("elliptical", "ellipse"), ("rectangular", "rect"),
       ("triangular", "triangle"), ("quadrilateral", "quad")]

# anisotropy keeps the blob from looking like a circle when the noun says rect
ANISO = {"circle": (1.0, 1.0), "ellipse": (1.45, 0.75), "rect": (1.35, 0.80),
         "triangle": (1.0, 1.0), "quad": (1.25, 0.85)}


def parse(caption):
    low = caption.lower()
    shapes = []
    for adj, shape in ADJ:
        m = re.search(rf"(one|two|three) {adj} target(s)?", low)
        if m:
            shapes += [shape] * {"one": 1, "two": 2, "three": 3}[m.group(1)]
        elif re.search(rf"{adj} target", low):
            shapes.append(shape)
    order = []
    for phrase, cell in AZ:
        pos = low.find(phrase)
        if pos >= 0:
            order.append((pos, cell))
    cells = [c for _, c in sorted(order)]
    level = 1 if "high contrast" in low else 0
    return shapes, cells, level


def layout(caption, n=N, l=L):
    shapes, cells, level = parse(caption)
    img = np.zeros((n, n), np.float32)
    if not cells:
        return img
    amp = 0.62 if level == 0 else 1.0
    h = l / n
    for i, (ix, iy) in enumerate(cells):
        shape = shapes[i % len(shapes)] if shapes else "circle"
        sx, sy = ANISO[shape]
        cx = ix * l / 3.0
        cy = iy * l / 3.0
        sig = 0.085
        x = -l / 2 + (np.arange(n) + 0.5) * h
        yy, xx = np.meshgrid(x, x, indexing="ij")
        g = np.exp(-((xx - cx) ** 2 / (2 * (sig * sx) ** 2)
                     + (yy - cy) ** 2 / (2 * (sig * sy) ** 2)))
        img = np.maximum(img, g * amp)
    return img.astype(np.float32)


def main():
    for split in ("train_pool", "val", "test"):
        meta = json.load(open(os.path.join(ROOT, "data", f"meta_{split}.json"), encoding="utf-8"))
        caps = [s["caption"] for s in meta["samples"]]
        lay = np.stack([layout(c) for c in caps])
        masks = np.load(os.path.join(ROOT, "data", f"{split}.npz"))["mask"].astype(np.float32)
        pool = masks.reshape(len(masks), 16, 4, 16, 4).mean(axis=(2, 4))
        lay16 = lay.reshape(len(lay), 16, 4, 16, 4).mean(axis=(2, 4))
        rs = []
        for a, b in zip(lay16, pool):
            a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
            rs.append(float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
        rs = np.array(rs)
        np.save(os.path.join(ROOT, "data", f"semlayout_{split}.npy"), lay[:, None])
        print(f"{split}: {lay.shape} corr to pooled mask mean {rs.mean():.3f} "
              f"p10 {np.percentile(rs,10):.3f} p90 {np.percentile(rs,90):.3f}")


if __name__ == "__main__":
    main()
