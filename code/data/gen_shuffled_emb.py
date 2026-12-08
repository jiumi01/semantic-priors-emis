"""Shuffled-caption embeddings for the training-time correspondence control.

The pretraining captions are permuted across scenes with a derangement, so no
scene keeps its own sentence. Validation and test keep their own captions. A
backbone trained on these embeddings never sees a correct pairing, which
separates a model that uses the correspondence from one that only uses the
presence of a condition.

The projection is fitted on the permuted pool. A permutation leaves the mean and
the covariance unchanged, so the projection is the same one the main runs use.
"""

import argparse
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)


def derange(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="clip32")
    ap.add_argument("--dst", default="clip32shuf")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = os.path.join(ROOT, "data")
    pool = np.load(os.path.join(d, f"emb_{a.src}_train_pool.npy"))
    val = np.load(os.path.join(d, f"emb_{a.src}_val.npy"))
    test = np.load(os.path.join(d, f"emb_{a.src}_test.npy"))

    p = derange(len(pool), a.seed)
    np.save(os.path.join(d, f"emb_{a.dst}_train_pool.npy"), pool[p])
    np.save(os.path.join(d, f"emb_{a.dst}_val.npy"), val)
    np.save(os.path.join(d, f"emb_{a.dst}_test.npy"), test)

    fixed = int(np.sum(p == np.arange(len(pool))))
    print(f"pool {pool.shape} permuted, fixed points {fixed}")
    print(f"val {val.shape} test {test.shape} copied unchanged")
    print(f"wrote emb_{a.dst}_*.npy")


if __name__ == "__main__":
    main()
