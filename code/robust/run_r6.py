"""Run the R6 robustness reassessment.

Wraps code/train/train_run.py so that every run lands in its own directory
with config, checkpoint, epoch metrics, test results and manifest, instead of
scattering files over results/.

Usage:
    python code/robust/run_r5.py --dry-run        # print the commands only
    python code/robust/run_r5.py                  # gate0 then main, serial
    python code/robust/run_r5.py --jobs 2         # two runs at a time
    python code/robust/run_r5.py --skip-gate0     # main only

The gate0 pair must reproduce the two numbers the letter currently reports,
0.0662 and 0.0616, to 1e-6. If it does not, stop: the pipeline has drifted
and the main sweep would be measuring something else.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
TRAIN = os.path.join(CODE, "train", "train_run.py")
RESULTS = os.path.join(ROOT, "results")

CODE_FILES = [
    "code/train/train_run.py",
    "code/models/condvae.py",
    "code/data/dataset.py",
    "code/data/bp.py",
    "code/eval/metrics.py",
]
DATA_FILES = [
    "data/train_pool.npz",
    "data/val.npz",
    "data/test.npz",
    "data/emb_clip32_train_pool.npy",
    "data/emb_clip32_val.npy",
    "data/emb_clip32_test.npy",
    "data/emb_struct_train_pool.npy",
    "data/emb_struct_val.npy",
    "data/emb_struct_test.npy",
    "data/emb_rand_train_pool.npy",
    "data/emb_rand_val.npy",
    "data/emb_rand_test.npy",
]
OUT_SUFFIX = ["_config.json", "_train_log.csv", ".json", ".pt", "_pred.npz"]


def sha256(path, blocks=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(blocks), b""):
            h.update(chunk)
    return h.hexdigest()


def global_manifest(cfg, args):
    m = dict(
        protocol=cfg["protocol"],
        version=cfg["version"],
        started=dt.datetime.now().isoformat(timespec="seconds"),
        python=sys.version.split()[0],
        argv=sys.argv,
    )
    try:
        import torch
        m["torch"] = torch.__version__
        m["cuda"] = torch.version.cuda
        m["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception as e:                                   # pragma: no cover
        m["torch"] = f"unavailable: {e}"
    m["code_sha256"] = {f: sha256(os.path.join(ROOT, f)) for f in CODE_FILES}
    m["data_sha256"] = {f: sha256(os.path.join(ROOT, f)) for f in DATA_FILES}
    return m


def build_cmd(cfg, seed, cname):
    cond = cfg["conditions"][cname]
    tr = cfg["train"]
    cmd = [
        sys.executable, TRAIN,
        "--cond", cond["cond"],
        "--n", str(tr["n"]),
        "--seed", str(seed),
        "--steps", str(tr["steps"]),
        "--patience", str(tr["patience"]),
        "--eval_steps", str(tr["eval_steps"]),
        "--lr", str(tr["lr"]),
        "--bs", str(tr["bs"]),
        "--beta", str(tr["beta"]),
        "--snr", str(tr["snr"]),
        "--exclude_n", str(tr["exclude_n"]),
        "--exclude_seed", str(tr["exclude_seed"]),
        "--pca_pool", str(tr.get("pca_pool", 0)),
        "--emb_tag", cond["emb_tag"],
        "--tag", f"R6_{cname}",
    ]
    return cmd


def run_one(cfg, seed, cname, manifest):
    outdir = os.path.join(ROOT, cfg["out_root"], "runs", f"R6_s{seed}_{cname}")
    if os.path.exists(os.path.join(outdir, "test_results.json")):
        print(f"[skip] {os.path.basename(outdir)} already has results")
        return 0
    os.makedirs(outdir, exist_ok=True)
    cmd = build_cmd(cfg, seed, cname)
    t0 = time.time()
    print(f"[start] R6_s{seed}_{cname}  {' '.join(cmd[2:])[:120]}", flush=True)
    with open(os.path.join(outdir, "stdout.log"), "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    dt_s = round(time.time() - t0, 1)
    if rc != 0:
        print(f"[fail] R6_s{seed}_{cname} rc={rc} after {dt_s}s", flush=True)
        return rc
    run_name = f"R6_{cname}_{cfg['conditions'][cname]['cond']}_{cfg['train']['n']}_{seed}"
    for suf in OUT_SUFFIX:
        src = os.path.join(RESULTS, run_name + suf)
        if not os.path.exists(src):
            print(f"[warn] missing {os.path.basename(src)}", flush=True)
            continue
        dst = os.path.join(outdir, {
            "_config.json": "config.json",
            "_train_log.csv": "metrics.csv",
            ".json": "test_results.json",
            ".pt": "checkpoint.pt",
            "_pred.npz": "pred.npz",
        }[suf])
        shutil.move(src, dst)
    rj = json.load(open(os.path.join(outdir, "test_results.json"), encoding="utf-8"))
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(
            run=f"R6_s{seed}_{cname}", seed=seed, condition=cname,
            command=cmd, seconds=dt_s, finished=dt.datetime.now().isoformat(timespec="seconds"),
            test30_nmse=rj["test30"]["nmse"], best_val_nmse=rj["best_val_nmse"],
            best_step=rj["best_step"], steps_run=rj["steps_run"], params=rj["params"],
            global_manifest_hash=hashlib.sha256(
                json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16],
        ), f, indent=1)
    print(f"[done ] R6_s{seed}_{cname} test30 {rj['test30']['nmse']:.4f} in {dt_s}s", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config_R6.yaml"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--skip-gate0", action="store_true")
    ap.add_argument("--allow-gate0-drift", action="store_true",
                    help="record a gate0 mismatch and continue instead of stopping; "
                         "use only when the reason for drift is documented")
    ap.add_argument("--seeds", default="", help="override the main seeds, comma list")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    out = os.path.join(ROOT, cfg["out_root"])
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    os.makedirs(os.path.join(out, "analysis"), exist_ok=True)

    jobs = []
    if not a.skip_gate0:
        for s in cfg["gate0"]["seeds"]:
            for c in cfg["gate0"]["conditions"]:
                jobs.append((s, c, "gate0"))
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else cfg["main"]["seeds"]
    for s in seeds:
        for c in cfg["main"]["conditions"]:
            jobs.append((s, c, "main"))

    if a.dry_run:
        for s, c, grp in jobs:
            print(f"[{grp}] R6_s{s}_{c}: " + " ".join(build_cmd(cfg, s, c)[1:]))
        print(f"{len(jobs)} runs, jobs={a.jobs}")
        return

    snap = os.path.join(out, "protocol_snapshot.md")
    src = os.path.join(ROOT, cfg["protocol"])
    if os.path.exists(src) and not os.path.exists(snap):
        shutil.copy2(src, snap)
    man = global_manifest(cfg, a)
    with open(os.path.join(out, "manifest_global.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)

    fails = []
    drift = []
    lock = threading.Semaphore(a.jobs)

    def worker(seed, cname):
        with lock:
            rc = run_one(cfg, seed, cname, man)
        if rc != 0:
            fails.append((seed, cname, rc))

    ths = []
    for s, c, grp in [j for j in jobs if j[2] == "gate0"]:
        rc = run_one(cfg, s, c, man)              # gate0 always serial, first
        if rc != 0:
            fails.append((s, c, rc))
            print("gate0 failed, main sweep not started")
            sys.exit(1)
        p = os.path.join(out, "runs", f"R6_s{s}_{c}", "test_results.json")
        got = json.load(open(p, encoding="utf-8"))["test30"]["nmse"]
        exp = cfg["gate0"]["expect"][c]
        if abs(got - exp) > cfg["gate0"]["tol"]:
            msg = (f"[gate0] DRIFT on {c}: got {got:.6f}, expected {exp:.4f} "
                   f"(tol {cfg['gate0']['tol']})")
            if a.allow_gate0_drift:
                print(msg + " ... recorded, continuing by explicit flag")
                drift.append(dict(cond=c, got=got, expected=exp))
            else:
                print(msg + "; main sweep not started")
                sys.exit(1)
        else:
            print(f"[gate0] ok {c}: {got:.6f} vs {exp:.4f}")

    for s, c, grp in jobs:
        if grp == "gate0":
            continue
        th = threading.Thread(target=worker, args=(s, c))
        th.start()
        ths.append(th)
        while len([t for t in ths if t.is_alive()]) >= a.jobs:
            time.sleep(0.5)
    for t in ths:
        t.join()

    gate0 = []
    if not a.skip_gate0:
        for s in cfg["gate0"]["seeds"]:
            for c in cfg["gate0"]["conditions"]:
                p = os.path.join(out, "runs", f"R6_s{s}_{c}", "test_results.json")
                if os.path.exists(p):
                    gate0.append((f"R6_s{s}_{c}", c,
                                  json.load(open(p, encoding="utf-8"))["test30"]["nmse"]))
        exp, tol = cfg["gate0"]["expect"], cfg["gate0"]["tol"]
        ok = all(abs(v - exp[c]) <= tol for _, c, v in gate0)
        print(f"[gate0] {'PASS' if ok else 'FAIL'} " +
              "  ".join(f"{n}={v:.6f}(exp {exp[c]:.4f})" for n, c, v in gate0))
        if not ok:
            print("[gate0] pipeline drift: do not interpret the main sweep")
    if drift:
        with open(os.path.join(out, "gate0_drift.json"), "w", encoding="utf-8") as f:
            json.dump(drift, f, indent=1)
        print(f"[gate0] {len(drift)} drift record(s) written to gate0_drift.json")
    print(f"[summary] {len(jobs)} jobs, {len(fails)} failed")
    for f in fails:
        print("  fail:", f)


if __name__ == "__main__":
    main()
