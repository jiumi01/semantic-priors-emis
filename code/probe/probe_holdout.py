"""Hold-out version of the semantic probe.

The published protocol has to fit the probe on data the network never sees and
then score it once on the test split. Here the probe is fitted on the 4450-sample
training pool, the regularisation weight is chosen on the 500 validation samples
with the scaler fitted on the training pool only, and the 1000 test samples are
scored once. The cross-validated numbers inside the test split are kept only as a
reference point, never as the headline result.
"""

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)

SHAPES = ["circle", "ellipse", "rect", "triangle", "quad"]
CELL_NAMES = [f"{a}-{b}" for b in ("lower", "mid", "upper") for a in ("left", "mid", "right")]
CS = [0.01, 0.1, 1.0, 10.0]


def labels(split):
    with open(os.path.join(ROOT, "data", f"meta_{split}.json"), encoding="utf-8") as f:
        metas = json.load(f)["samples"]
    bx = 1.0 / 3.0
    N = len(metas)
    cnt = np.array([s["n"] - 1 for s in metas], dtype=np.int64)
    shapes = np.zeros((N, 5), np.float32)
    cells = np.zeros((N, 9), np.float32)
    lev = np.array([s["level"] for s in metas], dtype=np.int64)
    for i, s in enumerate(metas):
        for t in s["targets"]:
            shapes[i, SHAPES.index(t["shape"])] = 1.0
            ix = 0 if t["cx"] < -bx else (2 if t["cx"] > bx else 1)
            iy = 0 if t["cy"] < -bx else (2 if t["cy"] > bx else 1)
            cells[i, iy * 3 + ix] = 1.0
    return dict(count=cnt, shapes=shapes, cells=cells, level=lev)


def emb(split):
    return np.load(os.path.join(ROOT, "data", f"emb_clip32_{split}.npy"))


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    Xtr, Xva, Xte = emb("train_pool"), emb("val"), emb("test")
    # the 50 reserved adaptation samples are part of the pool on disk; a probe for
    # this letter must not see them
    with open(os.path.join(ROOT, "results", "nsc_A_50_0_config.json"), encoding="utf-8") as f:
        sub = np.array(json.load(f)["subset_ids"], dtype=int)
    Ltr, Lva, Lte = labels("train_pool"), labels("val"), labels("test")
    print("shapes", Xtr.shape, Xva.shape, Xte.shape)

    mask = np.ones(len(Xtr), bool)
    mask[sub] = False
    Xtr = Xtr[mask]
    Ltr = {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in Ltr.items()}
    print("probe train pool", Xtr.shape[0], "excluded", int((~mask).sum()))

    sc = StandardScaler().fit(Xtr)
    A, V, T = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

    def pick_C(y):
        best = None
        for c in CS:
            clf = LogisticRegression(max_iter=3000, C=c).fit(A, y)
            acc = (clf.predict(V) == y_val(y)).mean()
            if best is None or acc > best[0]:
                best = (acc, c)
        return best[1], best[0]

    y_count = Ltr["count"]
    # count: 3-way
    scores = []
    for c in CS:
        clf = LogisticRegression(max_iter=3000, C=c).fit(A, Ltr["count"])
        scores.append(((clf.predict(V) == Lva["count"]).mean(), c))
    c_cnt = max(scores)[1]
    clf = LogisticRegression(max_iter=3000, C=c_cnt).fit(A, Ltr["count"])
    acc_cnt = float((clf.predict(T) == Lte["count"]).mean())
    print(f"count      C={c_cnt}  val {max(scores)[0]:.3f}  test {acc_cnt:.3f}")

    scores = [( (LogisticRegression(max_iter=3000, C=c).fit(A, Ltr["level"]).predict(V) == Lva["level"]).mean(), c) for c in CS]
    c_lev = max(scores)[1]
    clf = LogisticRegression(max_iter=3000, C=c_lev).fit(A, Ltr["level"])
    acc_lev = float((clf.predict(T) == Lte["level"]).mean())
    print(f"contrast   C={c_lev}  val {max(scores)[0]:.3f}  test {acc_lev:.3f}")

    c_def = c_cnt
    sh = np.zeros(5)
    for j in range(5):
        y, yv, yt = Ltr["shapes"][:, j], Lva["shapes"][:, j], Lte["shapes"][:, j]
        if len(np.unique(y)) < 2:
            sh[j] = np.nan
            continue
        clf = LogisticRegression(max_iter=3000, C=c_def).fit(A, y)
        sh[j] = float((clf.predict(T) == yt).mean())
    print("shape test acc", np.round(sh, 3), "mean", round(float(np.nanmean(sh)), 3))

    ce = np.zeros(9)
    for j in range(9):
        y, yt = Ltr["cells"][:, j], Lte["cells"][:, j]
        if len(np.unique(y)) < 2:
            ce[j] = np.nan
            continue
        clf = LogisticRegression(max_iter=3000, C=c_def).fit(A, y)
        ce[j] = float((clf.predict(T) == yt).mean())
    print("cell test acc", np.round(ce, 3), "min", round(float(np.nanmin(ce)), 3))

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Ltr["count"]))
    clf = LogisticRegression(max_iter=3000, C=c_cnt).fit(A, Ltr["count"][perm])
    acc_sh = float((clf.predict(T) == Lte["count"]).mean())
    print(f"shuffled   test {acc_sh:.3f}")

    res = dict(protocol="train on 4450 pool, C on 500 val, score once on 1000 test",
               C_count=c_cnt, C_contrast=c_lev, C_default=c_def,
               count_acc=acc_cnt, contrast_acc=acc_lev,
               shape_acc=[None if np.isnan(x) else float(x) for x in sh],
               shape_mean=float(np.nanmean(sh)),
               cell_acc=[None if np.isnan(x) else float(x) for x in ce],
               shuffled_count_acc=acc_sh)
    with open(os.path.join(ROOT, "results", "probe_holdout.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("written results/probe_holdout.json")


if __name__ == "__main__":
    main()
