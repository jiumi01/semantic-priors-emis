"""Per-sample numbers behind Fig. 2 and Table S-IV under the R6 run."""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")


def nmse(pred, true):
    num = ((pred - true) ** 2).sum(axis=(1, 2, 3))
    den = (true ** 2).sum(axis=(1, 2, 3))
    return num / den


def load(name):
    z = np.load(os.path.join(RES, name + "_pred.npz"))
    return nmse(z["pred"], z["true"])


const = load("R6fc_A_A_50_0")
text = load("R6fc_B_B_50_0")
orc = load("R6po16_A_4500_0")
d = (const - text) / const
print("improved fraction %.1f%%" % (100.0 * (d > 0).mean()))
print("median ratio const/text %.3f" % np.median(const / text))
print("mean per-sample change %.2f%%" % (100 * ((const.mean() - text.mean()) / const.mean())))
for q, lab in ((90, "gain"), (50, "median"), (10, "damage")):
    i = int(np.argsort(d)[int(round((q / 100.0) * (len(d) - 1)))])
    print("p%d sample %d: const %.4f text %.4f oracle16 %.4f | delta %+.1f%%"
          % (q, i, const[i], text[i], orc[i], 100 * d[i]))

fs = json.load(open(os.path.join(RES, "R6fs_A_A_50_0.json"), encoding="utf-8"))
hist = fs["hist"]
print("fs hist keys:", list(hist[0].keys()) if isinstance(hist, list) else type(hist))
if isinstance(hist, list):
    print("first", hist[0]); print("last", hist[-1])
