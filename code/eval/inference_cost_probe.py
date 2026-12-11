"""Measure per-scene inference cost for the three decoder architectures.

The manuscript reports parameter counts and training time per run for the
backbone, the four-stage decoder and the jump-free decoder, but no inference
cost. This probe loads one checkpoint of each architecture, runs a fixed number
of inference-only forward passes at the same batch size on the GPU, and reports
milliseconds per scene together with the parameter count. It reads only existing
checkpoints and the test split; it writes a single JSON file under results/.
"""
import glob
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from data.dataset import ScatteringSet, compute_scale
from models.condvae import CondVAE
from models.cu_vae import CuVAE
from train.train_run import BackProjector

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 64
N_BATCH = 20
N_WARM = 5
D_EMB = 32


def build(arch, ckpt):
    if arch == "CVAE":
        model = CondVAE(d_text=D_EMB, d_img=D_EMB)
    elif arch == "CU4":
        model = CuVAE(z=32, d=128, c=24, d_text=D_EMB, d_img=D_EMB, arch="unet4")
    elif arch == "CU2":
        model = CuVAE(z=32, d=128, c=48, d_text=D_EMB, d_img=D_EMB, arch="seq")
    else:
        raise ValueError(arch)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    return model.to(DEV).eval()


def bench(model, es, bp, emb):
    with torch.no_grad():
        for _ in range(N_WARM):
            model.infer(es, bp, emb, None)
        if DEV == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_BATCH):
            model.infer(es, bp, emb, None)
        if DEV == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (N_BATCH * BATCH) * 1000.0


def main():
    scale, _ = compute_scale("train_pool")
    ds = ScatteringSet("test", es_scale=scale)
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    bpk = BackProjector(ds.meta, ref, es_scale=scale)

    es = torch.stack([ds[j]["es"] for j in range(BATCH)]).to(DEV)
    bp = bpk(es)
    emb = torch.zeros(BATCH, D_EMB, device=DEV)

    specs = {
        "CVAE": "results/robust_R6/runs/R6_s0_clip/checkpoint.pt",
        "CU4": "results/CU4/CU4_B_clip_4500_0/checkpoint.pt",
        "CU2": "results/CU2/CU2_B_clip_4500_0/checkpoint.pt",
    }
    out = {"device": DEV, "batch": BATCH, "warmup": N_WARM, "timed_batches": N_BATCH,
           "ms_per_scene": {}, "params": {}}
    for arch, rel in specs.items():
        paths = [os.path.join(ROOT, rel)]
        if not os.path.exists(paths[0]):
            g = glob.glob(os.path.join(ROOT, "results", arch, "*clip*0", "checkpoint.pt"))
            paths = g[:1]
        if not paths or not os.path.exists(paths[0]):
            print("skip", arch, "no checkpoint", flush=True)
            continue
        model = build(arch, paths[0])
        n = sum(p.numel() for p in model.parameters())
        ms = bench(model, es, bp, emb)
        out["params"][arch] = n
        out["ms_per_scene"][arch] = round(ms, 4)
        print(f"{arch:5s} params {n:>9d}  {ms:.3f} ms/scene  ({paths[0]})", flush=True)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()

    with open(os.path.join(ROOT, "results", "inference_cost.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/inference_cost.json", flush=True)


if __name__ == "__main__":
    main()
