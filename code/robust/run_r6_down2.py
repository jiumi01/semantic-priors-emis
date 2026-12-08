"""R6 downstream (part 2): slot ablation re-encoded under the new projection, label sweep."""
import subprocess, sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
TR = os.path.join(ROOT, "code", "train", "train_run.py")
CKPT = {"A": os.path.join(ROOT, "results", "robust_R6", "runs", "R6_s0_A", "checkpoint.pt"),
        "B": os.path.join(ROOT, "results", "robust_R6", "runs", "R6_s0_clip", "checkpoint.pt")}

BASE = ["--n", "4500", "--seed", "0", "--steps", "4000", "--patience", "2000",
        "--eval_steps", "250", "--lr", "1e-3", "--bs", "32", "--beta", "1e-3",
        "--snr", "30", "--exclude_n", "50", "--exclude_seed", "0", "--subset_seed", "0",
        "--pca_fit_n", "50", "--pca_fit_seed", "0"]

jobs = []
for k in ("loc", "shape", "count", "contrast"):
    jobs.append((f"R6slot_{k}", ["--cond", "B", "--emb_tag", "clip32_" + k] + BASE))
for n in ("100", "250", "500", "1000"):
    for cond in ("A", "B"):
        for seed in (0, 1, 2):
            jobs.append((f"R6sw{cond}_{n}_{seed}", ["--cond", cond, "--n", n, "--seed", str(seed),
                                                  "--subset_seed", "0", "--steps", "500", "--lr", "1e-4",
                                                  "--bs", "32", "--beta", "1e-3", "--snr", "30",
                                                  "--exclude_n", "0", "--pca_fit_n", "50", "--pca_fit_seed", "0",
                                                  "--emb_tag", "clip32", "--init", CKPT[cond], "--freeze_body"]))

for tag, args in jobs:
    print("[start]", tag, flush=True)
    r = subprocess.run([PY, TR, "--tag", tag] + args, cwd=ROOT, capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if "test30" in l or "PCA fitted" in l]
    print("[done ]", tag, r.returncode, "|", " / ".join(out[-1:]), flush=True)
    if r.returncode != 0:
        print("[err]", "\n".join(r.stderr.splitlines()[-6:]), flush=True)
