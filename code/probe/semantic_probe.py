"""Is the semantic content of the captions actually recoverable from a frozen
CLIP text encoder?

This is the go/no-go probe for the whole letter. Four slots are tested:
count, shape composition, azimuth occupancy on a 3x3 grid, contrast band.
A linear probe shows what is present in the embedding; a two-layer MLP
probe shows what a trained adapter could extract.

Reference points: chance level, and a shuffled-label control that must
collapse to chance.
"""

import argparse
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

SHAPES = ["circle", "ellipse", "rect", "triangle", "quad"]
CELL_NAMES = [f"{a}-{b}" for b in ("lower", "mid", "upper") for a in ("left", "mid", "right")]


def load(split):
    npz = np.load(os.path.join(ROOT, "data", f"{split}.npz"))
    with open(os.path.join(ROOT, "data", f"meta_{split}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return npz, meta["samples"]


def build_labels(metas, L=2.0):
    bx = L / 6.0
    N = len(metas)
    cnt = np.array([s["n"] - 1 for s in metas], dtype=np.int64)          # 0,1,2 -> 1..3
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


def encode(texts, cache, model_name="openai/clip-vit-base-patch32", batch=64):
    if os.path.exists(cache):
        return np.load(cache)
    import torch
    from transformers import CLIPTextModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(model_name)
    mdl = CLIPTextModel.from_pretrained(model_name).eval().cuda()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = [str(t) for t in texts[i:i + batch]]
            ids = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
            out = mdl(**ids).last_hidden_state
            # CLIP pools at the EOS token, which is the highest id present
            idx = ids["input_ids"].argmax(dim=1)
            emb = out[torch.arange(out.size(0)), idx]
            embs.append(emb.float().cpu().numpy())
    E = np.concatenate(embs).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    np.save(cache, E)
    return E


def cv_eval(X, y, kind, seeds=(0, 1, 2)):
    """5-fold CV, averaged over seeds. kind: 'multi' or 'binary-vec'."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    accs, cls_accs = [], []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.zeros(len(y), dtype=np.int64)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(sc.transform(X[tr]), y[tr])
            pred[te] = clf.predict(sc.transform(X[te]))
        accs.append((pred == y).mean())
    return float(np.mean(accs)), float(np.std(accs))


def cv_binary(X, Y, seeds=(0, 1, 2)):
    """Per-column binary accuracy for multi-label slots."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    out = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        y = Y[:, j].astype(np.int64)
        if len(np.unique(y)) < 2:
            out[j] = np.nan
            continue
        accs = []
        for seed in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            pred = np.zeros(len(y), dtype=np.int64)
            for tr, te in skf.split(X, y):
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(max_iter=2000, C=1.0)
                clf.fit(sc.transform(X[tr]), y[tr])
                pred[te] = clf.predict(sc.transform(X[te]))
            accs.append((pred == y).mean())
        out[j] = float(np.mean(accs))
    return out


def mlp_cv(X, y, seeds=(0, 1)):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    accs = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.zeros(len(y), dtype=np.int64)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=1500,
                                early_stopping=True, random_state=seed)
            clf.fit(sc.transform(X[tr]), y[tr])
            pred[te] = clf.predict(sc.transform(X[te]))
        accs.append((pred == y).mean())
    return float(np.mean(accs)), float(np.std(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train_pool")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--tag", default="clip32")
    a = ap.parse_args()

    npz, metas = load(a.split)
    texts = npz["texts"]
    L = build_labels(metas)
    N = len(texts)
    print(f"split {a.split}: {N} captions")

    E = encode(texts, os.path.join(ROOT, "data", f"emb_{a.tag}_{a.split}.npy"), a.model)
    print(f"embedding {E.shape}")

    rng = np.random.default_rng(0)

    # 1. count
    acc, sd = cv_eval(E, L["count"], "multi")
    chance = 1.0 / 3
    print(f"count      3-way acc {acc:.3f} +- {sd:.3f}   chance {chance:.2f}")

    # 2. contrast band
    acc_l, sd_l = cv_eval(E, L["level"], "binary")
    print(f"contrast   2-way acc {acc_l:.3f} +- {sd_l:.3f}   chance 0.50")

    # 3. shape composition, per shape presence
    sh = cv_binary(E, L["shapes"])
    prev = L["shapes"].mean(0)
    print("shape      per-class acc: " + "  ".join(
        f"{s}:{a:.2f}(base{max(p,1-p):.2f})" for s, a, p in zip(SHAPES, sh, prev)))

    # 4. azimuth occupancy
    ce = cv_binary(E, L["cells"])
    occ = L["cells"].mean(0)
    print("azimuth    per-cell acc:")
    for k in range(9):
        print(f"   {CELL_NAMES[k]:9s} acc {ce[k]:.3f}  occupancy {occ[k]:.2f}")

    # 5. shuffled control
    perm = rng.permutation(N)
    acc_s, _ = cv_eval(E, L["count"][perm], "multi")
    print(f"shuffled   count 3-way acc {acc_s:.3f} (must be near {chance:.2f})")

    # 6. nonlinear adapter head, only for the slots that matter
    acc_m, sd_m = mlp_cv(E, L["count"])
    print(f"MLP head   count 3-way acc {acc_m:.3f} +- {sd_m:.3f}")

    res = dict(model=a.model, split=a.split, n=N,
               count_acc=acc, count_std=sd, contrast_acc=acc_l, contrast_std=sd_l,
               shape_acc=[None if np.isnan(x) else float(x) for x in sh],
               cell_acc=[float(x) for x in ce],
               cell_occ=[float(x) for x in occ],
               shuffled_count_acc=acc_s, mlp_count_acc=acc_m, mlp_count_std=sd_m)
    out = os.path.join(ROOT, "results", f"probe_{a.tag}_{a.split}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
