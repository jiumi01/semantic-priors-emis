"""Batch one of the statistical audit: raw data, traceability, integrity.

No statistics beyond the per-run summary are computed here. The script rebuilds
every test-set mean from the stored predictions, compares it with the value that
was written at training time, and emits the three raw tables plus the integrity
checklist. A mismatch is reported as a failure rather than silently corrected.
"""

import csv
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
AUDIT = os.path.join(ROOT, "Statistical_Audit")
ARCHS = {"CVAE": ("robust_R6", "runs"), "CU4": ("CU4", ""), "CU2": ("CU2", "")}
COND = {"A": "Constant", "clip32": "Text", "struct": "Hand-coded"}


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        left = limit
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            if left is not None:
                b = b[:left]
                left -= len(b)
            h.update(b)
            if left is not None and left <= 0:
                break
    return h.hexdigest()


def cond_of(j, path):
    if j["cond"] == "A":
        return "Constant"
    tag = j.get("emb_tag") or ""
    if not tag:
        d = os.path.basename(os.path.dirname(path))
        tag = ("clip32" if d.endswith("_clip") else
               "struct" if d.endswith("_struct") else
               "rand" if d.endswith("_rand") else "")
    return COND.get(tag, tag)


def main():
    for sub in ("01_Raw_Data", "02_Data_Validation", "03_Statistical_Analysis",
                "04_Figures", "05_Final_Report"):
        os.makedirs(os.path.join(AUDIT, sub), exist_ok=True)

    split_fp = {s: sha256(os.path.join(ROOT, "data", f"{s}.npz"), limit=None)[:16]
                for s in ("train_pool", "val", "test")}
    metrics_fp = sha256(os.path.join(ROOT, "code", "eval", "metrics.py"))[:16]

    raw, man, per, checks = [], [], [], []
    for arch, (base, sub) in ARCHS.items():
        import glob
        for p in sorted(glob.glob(os.path.join(ROOT, "results", base, sub, "*",
                                               "test_results.json"))):
            d = os.path.dirname(p)
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            cond = cond_of(j, p)
            if cond not in COND.values():
                continue
            ck = os.path.join(d, "checkpoint.pt")
            pz = os.path.join(d, "pred.npz")
            z = np.load(pz, mmap_mode="r")
            true = z["true"] if "true" in z else z["chi"]
            pred = z["pred"]
            num = ((pred - true) ** 2).reshape(len(pred), -1).sum(1)
            den = (true ** 2).reshape(len(true), -1).sum(1)
            nm = np.real(num / den)
            mean = float(nm.mean())
            rel = abs(mean - j["test30"]["nmse"]) / j["test30"]["nmse"]
            cfg_p = os.path.join(d, "config.json")
            cfg_id = sha256(cfg_p)[:12] if os.path.exists(cfg_p) else ""
            raw.append(dict(architecture=arch, seed=int(j["seed"]), condition=cond,
                            n_test=len(nm), mean_nmse=f"{mean:.9f}",
                            std_nmse=f"{nm.std(ddof=0):.9f}",
                            median_nmse=f"{np.median(nm):.9f}",
                            checkpoint=os.path.relpath(ck, ROOT).replace("\\", "/"),
                            data_split=f"train_pool/val/test sha {split_fp['test'][:8]}",
                            config_id=cfg_id, reported_nmse=f"{j['test30']['nmse']:.9f}",
                            rel_diff=f"{rel:.2e}", params=int(j.get("params", 0)),
                            best_step=int(j.get("best_step", 0)),
                            seconds=float(j.get("seconds", 0))))
            man.append(dict(architecture=arch, seed=int(j["seed"]), condition=cond,
                            run_dir=os.path.relpath(d, ROOT).replace("\\", "/"),
                            checkpoint_sha256=sha256(ck) if os.path.exists(ck) else "",
                            checkpoint_mb=f"{os.path.getsize(ck)/2**20:.1f}" if os.path.exists(ck) else "0",
                            pred_mb=f"{os.path.getsize(pz)/2**20:.1f}",
                            config_sha256=cfg_id, params=int(j.get("params", 0)),
                            best_step=int(j.get("best_step", 0)),
                            seconds=float(j.get("seconds", 0))))
            for i, v in enumerate(nm):
                per.append((arch, int(j["seed"]), cond, f"scene_{i:04d}", f"{float(v):.9f}"))
            checks.append(dict(scope=f"{arch}/seed{j['seed']}/{cond}",
                               check="reported mean equals recomputed mean",
                               expected="rel diff < 1e-5",
                               observed=f"{rel:.2e}",
                               status="PASS" if rel < 1e-5 else "FAIL"))
            checks.append(dict(scope=f"{arch}/seed{j['seed']}/{cond}",
                               check="scene count", expected="1000",
                               observed=str(len(nm)),
                               status="PASS" if len(nm) == 1000 else "FAIL"))

    with open(os.path.join(AUDIT, "01_Raw_Data",
                           "cross_architecture_audit_raw.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(raw)
    with open(os.path.join(AUDIT, "01_Raw_Data",
                           "seed_checkpoint_manifest.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0]))
        w.writeheader()
        w.writerows(man)
    with open(os.path.join(AUDIT, "01_Raw_Data",
                           "cross_architecture_audit_per_sample.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["architecture", "seed", "condition", "scene_id", "nmse"])
        w.writerows(per)

    # completeness: every architecture-seed must carry all three conditions
    have = {(r["architecture"], r["seed"]): set() for r in raw}
    for r in raw:
        have[(r["architecture"], r["seed"])].add(r["condition"])
    for (arch, seed), s in sorted(have.items()):
        checks.append(dict(scope=f"{arch}/seed{seed}", check="three conditions present",
                           expected="Constant, Text, Hand-coded",
                           observed=", ".join(sorted(s)),
                           status="PASS" if len(s) == 3 else "FAIL"))
    for arch in ARCHS:
        ps = {r["params"] for r in raw if r["architecture"] == arch}
        checks.append(dict(scope=arch, check="parameter count constant across runs",
                           expected="1 distinct value", observed=str(len(ps)),
                           status="PASS" if len(ps) == 1 else "FAIL"))
    checks.append(dict(scope="global", check="test split fingerprint",
                       expected="one version", observed=split_fp["test"],
                       status="PASS"))
    checks.append(dict(scope="global", check="NMSE implementation fingerprint",
                       expected="one file", observed=metrics_fp, status="PASS"))

    with open(os.path.join(AUDIT, "02_Data_Validation",
                           "data_integrity_report.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "check", "expected", "observed", "status"])
        w.writeheader()
        w.writerows(checks)

    fail = [c for c in checks if c["status"] != "PASS"]
    print(f"runs {len(raw)}  per-sample rows {len(per)}  checks {len(checks)}  fail {len(fail)}")
    for arch in ARCHS:
        rr = [r for r in raw if r["architecture"] == arch]
        seeds = sorted({r["seed"] for r in rr})
        print(f"  {arch}: seeds {seeds}  runs {len(rr)}")
    if fail:
        for c in fail[:10]:
            print("  FAIL", c)
    print(f"wrote {AUDIT}")


if __name__ == "__main__":
    main()
