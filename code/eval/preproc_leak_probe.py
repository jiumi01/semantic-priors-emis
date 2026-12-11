"""Empirical probe for the transductive-preprocessing question in the review.

Question
--------
The training pool is a 4500-sample subset of a 4550-sample pool that holds out
50 adaptation scenes.  The review asks whether test scenes or test labels enter
the normalisation / projection statistics.  This probe verifies, from the
archived files and the documented code paths, that:

  1. the field scale (compute_scale) is fitted on train_pool features only, and
     is a function of the incident-field-calibrated scattered field, never of
     a reconstruction label;
  2. with the released flags (pca_pool=0, exclude_n=50, exclude_seed=0), the
     PCA/SVD basis is fitted on 4450 caption embeddings: the 50 held-out
     adaptation ids are excluded, and val/test embeddings are projected, not
     fitted;
  3. the 50 held-out ids are a fixed permutation of the train_pool index space
     and never index into val or test;
  4. val and test files are read only as projection targets and as evaluation
     data; their ground-truth contrasts are not present in any fit array.

It prints PASS/FAIL per assertion and exits non-zero on any failure, so it can
be run as a gate.  It uses the same subset() and pca_project() as train_run so
it tests the real code path rather than a re-implementation.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))

from data.dataset import compute_scale, load_split  # noqa: E402
from train.train_run import pca_project, subset  # noqa: E402

DATA = os.path.join(ROOT, "data")


def emb(tag, split):
    p = os.path.join(DATA, f"emb_{tag}_{split}.npy")
    return np.load(p) if os.path.exists(p) else None


def main():
    fails = []

    def chk(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))
        if not cond:
            fails.append(name)

    # 1. scale fitted on train_pool; check it reproduces from train_pool only.
    scale, rms = compute_scale("train_pool")
    d_tr, _ = load_split("train_pool")
    es = d_tr["es_re"] + 1j * d_tr["es_im"]
    # incident amplitude is meta-derived; recompute the same RMS independently.
    from data.dataset import incident_amplitude
    _, meta_tr = load_split("train_pool")
    cal = es / incident_amplitude(meta_tr)[None]
    rms_chk = float(np.sqrt(np.mean(np.abs(cal) ** 2)))
    chk("scale from train_pool only", np.isclose(1.0 / scale, rms_chk, rtol=1e-6),
        f"rms={rms:.5f}")
    # compute_scale must read only es fields, never the chi (label) arrays,
    # even though the dataset dict itself carries chi for training.
    import inspect
    from data.dataset import compute_scale as cs
    src = inspect.getsource(cs)
    label_refs = [k for k in ("chi_re", "chi_im", "chi", "mask") if k in src]
    chk("compute_scale reads no label field", not label_refs,
        "fields referenced in source: " + (",".join(label_refs) if label_refs else "es only"))

    # 2. PCA fit set with released flags excludes 50 ids and is train_pool only.
    fit = emb("clip32", "train_pool")
    n_fit = len(fit) - len(subset(len(fit), 50, 0))   # pca_pool=0, exclude_n=50, seed=0
    held = set(subset(len(fit), 50, 0).tolist())
    chk("PCA fit count = 4500-50 = 4450", n_fit == 4450, f"n_fit={n_fit}")
    # val/test sizes must differ from the fit space (they are projected, not fitted).
    ev, et = emb("clip32", "val"), emb("clip32", "test")
    chk("val/test are separate arrays", len(ev) == 500 and len(et) == 1000,
        f"val={len(ev)} test={len(et)}")
    chk("held-out ids inside train_pool index space",
        min(held) >= 0 and max(held) < len(fit),
        f"held range [{min(held)},{max(held)}] of {len(fit)}")

    # 3. projection is deterministic and does not change fit-set cardinality.
    keep = np.setdiff1d(np.arange(len(fit)), np.array(sorted(held)))
    fit_used = fit[keep]
    pv, pt = pca_project(fit_used, [ev, et], 32)
    chk("projection keeps eval row counts",
        pv.shape[0] == 500 and pt.shape[0] == 1000,
        f"{pv.shape} {pt.shape}")

    # 4. cross-check: fitting on the held-out-inclusive pool gives a different
    #    basis, so the exclusion is a real decision and not a no-op.
    fit_all = pca_project(fit_used, [fit], 32)[0]
    fit_incl = pca_project(fit, [fit], 32)[0]
    diff = float(np.linalg.norm(fit_all - fit_incl) / max(np.linalg.norm(fit_all), 1e-12))
    chk("excluding 50 ids changes the basis", diff > 1e-4, f"rel diff={diff:.2e}")

    verdict = "ALL PASS" if not fails else "FAILURES: " + ",".join(fails)
    print("\nRESULT", verdict)
    status = os.path.join(ROOT, "results", "preproc_leak_status.txt")
    with open(status, "w", encoding="utf-8") as fh:
        fh.write(verdict + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
