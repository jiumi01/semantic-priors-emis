"""R6 adaptation runs: start from the R6 seed-0 checkpoints, PCA fitted on the same 4450 captions."""
import subprocess, sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
TR = os.path.join(ROOT, "code", "train", "train_run.py")
RUNS = os.path.join("results", "robust_R6", "runs")

INIT = {"A": os.path.join(RUNS, "R6_s0_A", "checkpoint.pt"),
        "B": os.path.join(RUNS, "R6_s0_clip", "checkpoint.pt")}

jobs = []
for cond in ("A", "B"):
    for seed in (0, 1, 2):
        for mode, freezeflag in (("fc", ["--freeze_body"]), ("fs", [])):
            jobs.append((cond, seed, mode, freezeflag))

for cond, seed, mode, freezeflag in jobs:
    tag = f"R6{mode}_{cond}"
    cmd = [PY, TR, "--cond", cond, "--n", "50", "--seed", str(seed),
           "--subset_seed", "0", "--steps", "500", "--lr", "1e-4", "--bs", "32",
           "--beta", "1e-3", "--snr", "30", "--exclude_n", "0",
           "--pca_fit_n", "50", "--pca_fit_seed", "0",
           "--emb_tag", "clip32", "--init", os.path.join(ROOT, INIT[cond]),
           "--tag", tag] + freezeflag
    print("[start]", tag, seed, flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if "test30" in l or "PCA fitted" in l or "Error" in l]
    print("[done ]", tag, seed, r.returncode, "|", " / ".join(lines[-3:]), flush=True)
