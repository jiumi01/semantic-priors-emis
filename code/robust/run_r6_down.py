"""R6 downstream reruns: estimated captions, slot ablation, occupancy ladder."""
import subprocess, sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
TR = os.path.join(ROOT, "code", "train", "train_run.py")

BASE = ["--n", "4500", "--seed", "0", "--steps", "4000", "--patience", "2000",
        "--eval_steps", "250", "--lr", "1e-3", "--bs", "32", "--beta", "1e-3",
        "--snr", "30", "--exclude_n", "50", "--exclude_seed", "0", "--subset_seed", "0",
        "--pca_fit_n", "50", "--pca_fit_seed", "0"]

jobs = []
jobs.append(("R6est", ["--cond", "B", "--emb_tag", "est"] + BASE))
for k in ("loc", "shape", "count", "contrast"):
    jobs.append((f"R6slot_{k}", ["--cond", "B", "--emb_tag", k] + BASE))
for s in ("2", "4", "8", "16", "32"):
    jobs.append((f"R6po{s}", ["--cond", "A", "--oracle", s] + BASE))

for tag, args in jobs:
    print("[start]", tag, flush=True)
    r = subprocess.run([PY, TR, "--tag", tag] + args, cwd=ROOT, capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if "test30" in l or "PCA fitted" in l]
    print("[done ]", tag, r.returncode, "|", " / ".join(out[-2:]), flush=True)
    if r.returncode != 0:
        print("[err]", "\n".join(r.stdout.splitlines()[-8:]), "\n".join(r.stderr.splitlines()[-8:]), flush=True)
