"""Collect every run that answers a reviewer point, print one table."""

import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(tag):
    p = os.path.join(RES, f"{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pick(d, keys):
    if d is None:
        return {}
    return {k: d[k] for k in keys if k in d}


def main():
    seed_runs = {
        "A fc (cond only)": ["fc_A_4500_0", "fc_A_4500_1", "fc_A_4500_2"],
        "B fc (cond only)": ["fc_B_4500_0", "fc_B_4500_1", "fc_B_4500_2"],
        "A full model": ["fs_A_4500_0", "fsx_A_4500_1", "fsx_A_4500_2"],
        "B full model": ["fs_B_4500_0", "fsx_B_4500_1", "fsx_B_4500_2"],
    }
    for name, tags in seed_runs.items():
        vals = []
        for t in tags:
            d = load(t)
            if d is not None and "test30" in d:
                vals.append(d["test30"])
        if vals:
            print(f"{name}: {np.round(vals, 5).tolist()} mean {np.mean(vals):.4f} sd {np.std(vals, ddof=1):.4f}")

    single = ["preX_A_4500_0", "preX_B_4500_0", "preX_C_4500_0",
              "ctrl_rand_B_4500_0", "ctrl_struct_B_4500_0", "est_B_4500_0"]
    for t in single:
        d = load(t)
        if d is not None:
            print(t, pick(d, ["test30", "test20", "test10", "val"]))


if __name__ == "__main__":
    main()
