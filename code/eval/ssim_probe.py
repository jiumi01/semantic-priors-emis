"""Probe: recompute SSIM for the six paired runs and the deployment runs.

Two paths. When the archived predictions are present, SSIM is recomputed from
``pred.npz`` with the same function the evaluation used. When they are absent,
as in the published repository, the probe reads ``results/ssim_per_scene.npz``,
which stores the per-scene SSIM of every run, and rebuilds the same summary.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import nmse, ssim_re  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNS = os.path.join(ROOT, "results", "robust_R6", "runs")
RESULTS = os.path.join(ROOT, "results")

COND = {"A": "constant", "clip": "text", "struct": "handcoded", "rand": "random"}
DEPLOY = ["R6est_B_4500_0", "R6est_B_4500_1", "R6est_B_4500_2",
          "R6estS1_B_4500_1", "R6estS2_B_4500_2"]


def load(run_dir):
    d = np.load(os.path.join(run_dir, "pred.npz"))
    return d["pred"], d["true"]


def summarise(per_scene, nmse_by_run):
    summary = {}
    for name in COND.values():
        keys = [f"s{s}_{name}" for s in range(6) if f"s{s}_{name}" in per_scene]
        if not keys:
            continue
        vals = [float(np.mean(per_scene[k])) for k in keys]
        nms = [nmse_by_run[k] for k in keys if k in nmse_by_run]
        summary[name] = {
            "ssim_mean": float(np.mean(vals)),
            "ssim_sd": float(np.std(vals, ddof=1)),
            "nmse_mean": float(np.mean(nms)) if nms else None,
        }
    dep = [k for k in per_scene if k.startswith("dep_")]
    if dep:
        vals = [float(np.mean(per_scene[k])) for k in dep]
        summary["deployment"] = {
            "ssim_mean": float(np.mean(vals)),
            "ssim_sd": float(np.std(vals, ddof=1)),
            "nmse_mean": None,
            "runs": [{"run": k[4:], "ssim": float(np.mean(per_scene[k]))} for k in dep],
        }
    return summary


def from_predictions():
    per_scene, nmse_by_run = {}, {}
    for s in range(6):
        for key, name in COND.items():
            d = os.path.join(RUNS, f"R6_s{s}_{key}")
            if not os.path.isdir(d):
                continue
            pred, true = load(d)
            per_scene[f"s{s}_{name}"] = ssim_re(pred, true)
            nmse_by_run[f"s{s}_{name}"] = float(nmse(pred, true).mean())
    for f in DEPLOY:
        p = os.path.join(RESULTS, f + "_pred.npz")
        if os.path.exists(p):
            d = np.load(p)
            per_scene["dep_" + f] = ssim_re(d["pred"], d["true"])
    return per_scene, nmse_by_run


def from_archive():
    d = np.load(os.path.join(RESULTS, "ssim_per_scene.npz"))
    return {k: d[k].astype(np.float64) for k in d.files}, {}


def main():
    if os.path.exists(os.path.join(RUNS, "R6_s0_A", "pred.npz")):
        per_scene, nmse_by_run = from_predictions()
        source = "pred.npz"
    else:
        per_scene, nmse_by_run = from_archive()
        source = "ssim_per_scene.npz"

    table = {}
    for k, v in per_scene.items():
        if k.startswith("dep_"):
            continue
        table[k] = {"ssim": float(np.mean(v)),
                    "nmse": nmse_by_run.get(k)}
    summary = summarise(per_scene, nmse_by_run)
    if source == "pred.npz":
        np.savez_compressed(os.path.join(RESULTS, "ssim_per_scene.npz"),
                            **{k: np.asarray(v, dtype=np.float32)
                               for k, v in per_scene.items()})
    out = {"source": source, "per_run": table, "summary": summary}
    with open(os.path.join(RESULTS, "ssim_main.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({"source": source, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
