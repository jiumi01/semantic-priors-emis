"""Run the paired pilot: four conditions at three sample budgets, one seed.

The point is not to produce publishable numbers, it is to answer one question
before spending compute on the full sweep: does the text prior actually pull
NMSE away from the no-prior branch at 50 samples, and does the gap close as
labels grow. If the answer is no, the letter has no story and the design has to
change, which is far cheaper to learn now than after sixty runs.
"""

import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
PY = sys.executable
RUN = os.path.join(CODE, "train", "train_run.py")

BUDGETS = [50, 250, 1000]
CONDS = ["A", "B", "C", "D"]


def main():
    todo = [(n, c) for n in BUDGETS for c in CONDS]
    for n, c in todo:
        out = os.path.join(ROOT, "results", f"pilot_{c}_{n}_0.json")
        if os.path.exists(out):
            print(f"skip {c}@{n} (exists)")
            continue
        print(f"\n=== {c} @ {n} ===", flush=True)
        r = subprocess.run([PY, RUN, "--cond", c, "--n", str(n), "--seed", "0",
                            "--tag", "pilot", "--epochs", "300"], cwd=CODE)
        if r.returncode != 0:
            print(f"FAILED {c}@{n}")

    rows = []
    for n in BUDGETS:
        for c in CONDS:
            p = os.path.join(ROOT, "results", f"pilot_{c}_{n}_0.json")
            if not os.path.exists(p):
                rows.append((c, n, None, None, None, None))
                continue
            d = json.load(open(p, encoding="utf-8"))
            rows.append((c, n, d["test30"]["nmse"], d["test30"]["ssim"],
                         d["test20"]["nmse"], d["best_ep"]))
    print("\ncond    n   NMSE30   SSIM30   NMSE20   best_ep")
    for c, n, a, b, cc, ep in rows:
        if a is None:
            print(f"{c:2s} {n:6d}   --")
        else:
            print(f"{c:2s} {n:6d}  {a:.4f}   {b:.4f}  {cc:.4f}   {ep}")
    print("\nA->B relative NMSE reduction:")
    for n in BUDGETS:
        da = [r for r in rows if r[0] == "A" and r[1] == n][0][2]
        db = [r for r in rows if r[0] == "B" and r[1] == n][0][2]
        if da and db:
            print(f"  n={n:4d}: {(da-db)/da*100:5.1f}%")


if __name__ == "__main__":
    main()
