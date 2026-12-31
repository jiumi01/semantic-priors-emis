"""R6 retraining on shape-repaired captions.

Trains the deployment arm (condition B) on captions whose shape slots are
repaired to the true shapes for every count-aligned scene, leaving count,
contrast band and location as predicted.  Compared against R6est (predicted
captions) and R6_s*_clip (ground-truth captions) on the same protocol.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
TR = os.path.join(ROOT, "code", "train", "train_run.py")

BASE = ["--cond", "B", "--n", "4500", "--steps", "4000", "--patience", "2000",
        "--eval_steps", "250", "--lr", "1e-3", "--bs", "32", "--beta", "1e-3",
        "--snr", "30", "--exclude_n", "50", "--exclude_seed", "0",
        "--subset_seed", "0", "--pca_fit_n", "50", "--pca_fit_seed", "0",
        "--emb_tag", "rep100"]

for seed in (0, 1, 2):
    print(f"[start] R6rep100 seed {seed}", flush=True)
    r = subprocess.run([PY, TR, "--tag", "R6rep100", "--seed", str(seed)] + BASE,
                       cwd=ROOT, capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if "test30" in l or "PCA fitted" in l]
    print(f"[done ] seed {seed} rc={r.returncode} | " + " / ".join(out[-2:]),
          flush=True)
    if r.returncode != 0:
        print("[err]", "\n".join(r.stdout.splitlines()[-8:]),
              "\n".join(r.stderr.splitlines()[-8:]), flush=True)
        break
