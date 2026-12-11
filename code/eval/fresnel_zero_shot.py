"""Zero-shot probe of the trained conditional VAE on measured Institut Fresnel data.

Normalisation follows the training pipeline exactly:

* one grid unit is one wavelength, so the domain is 2 lambda and the cell is
  lambda/32, as in training;
* the measurement encoder sees the calibrated scattered field, divided by the
  incident amplitude and scaled by the training RMS (`compute_scale`);
* the back-projection channel is built with the same operator as `bp.py`,
  `Gr = -0.25j H0(k0 d) k0^2 h^2`, normalised by the per-pixel denominator and
  by `bp_train_pool["ref"]`, and multiplied by `scale^2` because the trainer
  back-projects the field that the dataset has already scaled by `scale`.

The Fresnel files carry 8 or 18 views and 241 receivers on a 240-degree arc.
They are resampled onto the model grid by linear interpolation in the source
angle and in the receiver angle relative to the source; the 120-degree shadow
sector has no data and is filled from the nearest measured receiver.

This is a feasibility gate.  A null result can mean domain gap rather than a
failed prior, and the script says so in its output.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.special import hankel1

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

CAL = os.environ.get(
    "FRESNEL_CODE",
    r"D:\workbudd成果\全波电磁逆散射的置信度标定与不确定性量化研究\01_code")
sys.path.append(CAL)

import fresnel_io as FIO                      # noqa: E402
from models.condvae import CondVAE            # noqa: E402
from data.dataset import compute_scale        # noqa: E402

N = 64
L = 2.0
H = L / N
N_TX, N_RX = 16, 32
RX_PHASE = np.pi / N_RX
K0 = 2 * np.pi
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "fresnel")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- phantom
def _disc(XX, YY, r, val):
    return val * np.clip((r - np.hypot(XX, YY)) / H + 0.5, 0, 1)


def phantom(name, freq_ghz):
    """Ground-truth contrast of the published phantoms, chi in [0, 2].

    The measurement files index the receiver ring from an axis that is rotated
    by 90 degrees with respect to the model grid: the published offset along
    the database y axis lands on grid x.  The phantoms are therefore built with
    the centre separation on the first grid axis, which is the axis the model
    calls x.
    """
    mpu = 0.3 / freq_ghz
    x = (np.arange(N) - (N - 1) / 2.0) * H
    XX, YY = np.meshgrid(x, x, indexing="ij")
    r_foam, r_plas = 0.040 / mpu, 0.0155 / mpu
    if name == "FoamDielExt":
        dx = 0.0555 / mpu
    elif name == "FoamDielInt":
        dx = 0.020 / mpu
    elif name == "FoamTwinDiel":
        dx = 0.022 / mpu
        return np.maximum(_disc(XX - dx, YY, r_plas, 2.0),
                          _disc(XX + dx, YY, r_plas, 2.0))
    else:
        raise KeyError(name)
    return np.maximum(_disc(XX, YY, r_foam, 0.45),
                      _disc(XX - dx, YY, r_plas, 2.0))


CAPTION = {
    "FoamDielExt": "two circular targets located at the center and the right middle, high contrast.",
    "FoamDielInt": "two circular targets located at the center, high contrast.",
    "FoamTwinDiel": "two circular targets located at the center, high contrast.",
}


# ---------------------------------------------------------------- operators
def _grid_xy():
    x = (np.arange(N) - (N - 1) / 2.0) * H
    X, Y = np.meshgrid(x, x, indexing="ij")
    return X.ravel(), Y.ravel()


def bp_raw(es_views, rec_xy, src_xy, k0=K0, h=H):
    """bp.py back-projection for arbitrary per-view geometry.

    es_views (nV, nR) complex, rec_xy (nV, nR, 2), src_xy (nV, 2), all lengths
    in the same unit as h.  Returns (N, N) complex, the numerator over the
    per-pixel denominator.
    """
    X, Y = _grid_xy()
    num = np.zeros(N * N, complex)
    den = np.zeros(N * N)
    for v in range(es_views.shape[0]):
        gr = (-0.25j * hankel1(0, k0 * np.hypot(rec_xy[v][:, None, 0] - X[None, :],
                                                rec_xy[v][:, None, 1] - Y[None, :]))
              * k0 ** 2 * h ** 2)
        einc = -0.25j * hankel1(0, k0 * np.hypot(X - src_xy[v, 0], Y - src_xy[v, 1]))
        num += np.conj(einc) * (es_views[v] @ np.conj(gr))
        den += (np.abs(gr) ** 2).sum(0) * np.abs(einc) ** 2
    return (num / den).reshape(N, N)


# ---------------------------------------------------------------- resampling
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def source_angles(ridx):
    allr = np.arange(1, 361)
    out = []
    for v in range(ridx.shape[0]):
        exc = np.setdiff1d(allr, ridx[v])
        a = np.deg2rad(exc - 1)
        out.append(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))
    return np.unwrap(np.array(out))


def _interp_vec(x_src, y, x_tgt):
    return np.interp(x_tgt, x_src, y.real) + 1j * np.interp(x_tgt, x_src, y.imag)


def resample_fields(d, i):
    es = d["escat"][i]
    einc = d["einc"][i]
    ridx = d["ridx"][i]
    nV, _ = es.shape
    src = source_angles(ridx)
    ang = np.deg2rad(ridx.astype(float) - 1.0)

    at = 2 * np.pi * np.arange(N_TX) / N_TX
    ar = RX_PHASE + 2 * np.pi * np.arange(N_RX) / N_RX
    out = np.zeros((N_TX, N_RX), complex)
    out_i = np.zeros((N_TX, N_RX), complex)
    for k, a in enumerate(at):
        dist = np.abs(_wrap(src - a))
        order = np.argsort(dist)
        j0, j1 = order[0], (order[1] if nV > 1 else order[0])
        d0, d1 = dist[j0], dist[j1]
        w1 = 0.0 if (d0 + d1) < 1e-12 else d0 / (d0 + d1)
        for w, j in ((1.0 - w1, j0), (w1, j1)):
            if w == 0.0:
                continue
            rel_m = _wrap(ang[j] - src[j])
            o = np.argsort(rel_m)
            out[k] += w * _interp_vec(rel_m[o], es[j][o], _wrap(ar - a))
            out_i[k] += w * _interp_vec(rel_m[o], einc[j][o], _wrap(ar - a))
    return out, out_i


# ---------------------------------------------------------------- model
def load_model(ckpt):
    net = CondVAE(d_text=32, d_img=32)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    net.eval()
    if torch.cuda.is_available():
        net.cuda()
    return net


def pca_basis(exclude_n=50, exclude_seed=0, k=32):
    """The exact projection train_run.py fits before the conditioner."""
    emb = np.load(os.path.join(ROOT, "data", "emb_clip32_train_pool.npy")).astype(np.float32)
    rng = np.random.default_rng(exclude_seed)
    drop = np.sort(rng.permutation(len(emb))[:exclude_n])
    keep = np.setdiff1d(np.arange(len(emb)), drop)
    fit = emb[keep]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    return mu.astype(np.float32), vt[:k].T.astype(np.float32)


def encode_captions(texts, mu, w):
    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    model = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32", local_files_only=True).eval()
    b = tok(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        h = model(**b).last_hidden_state
    pos = b["input_ids"].argmax(dim=1)
    e = h[torch.arange(len(texts)), pos]
    e = torch.nn.functional.normalize(e, dim=-1).numpy()
    return ((e - mu) @ w).astype(np.float32)


def infer_case(net, x, bp, chi_gt, emb, ref, scale):
    b = bp * (scale ** 2) / ref
    bp_t = torch.from_numpy(np.stack([b.real, b.imag], 0)[None].astype(np.float32))
    es_t = torch.from_numpy(x[None].astype(np.float32))
    chi_t = torch.from_numpy(np.stack([chi_gt, np.zeros_like(chi_gt)], 0)[None].astype(np.float32))
    if torch.cuda.is_available():
        bp_t, es_t, chi_t, emb = bp_t.cuda(), es_t.cuda(), chi_t.cuda(), emb.cuda()
    with torch.no_grad():
        out_a = net.infer(es_t, bp_t, e_text=None)
        out_b = net.infer(es_t, bp_t, e_text=emb)
    res = {}
    for tag, out in (("A", out_a), ("B", out_b)):
        d2 = ((out - chi_t) ** 2).sum().item()
        e2 = (chi_t ** 2).sum().item() + 1e-9
        res[tag] = dict(nmse=d2 / e2, out=out[0].cpu().numpy())
    return res


def fresnel_geometry(freq_ghz):
    """Source and receiver positions of the model grid, in wavelengths.

    The measured 241 receivers on a 240-degree arc have been resampled onto the
    32 uniformly spaced ring positions of the training geometry, so the
    back-projection must use those same 32 positions.
    """
    r = 1.67 / (0.3 / freq_ghz)
    ar = RX_PHASE + 2 * np.pi * np.arange(N_RX) / N_RX
    rec = np.stack([np.cos(ar), np.sin(ar)], -1) * r
    at = 2 * np.pi * np.arange(N_TX) / N_TX
    src = np.stack([np.cos(at), np.sin(at)], -1) * r
    return rec, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, nargs="+", default=[3.0, 4.0])
    ap.add_argument("--targets", nargs="+",
                    default=["FoamDielExt", "FoamTwinDiel", "FoamDielInt"])
    ap.add_argument("--ckpt", default=os.path.join(
        RES, "robust_R6", "runs", "R6_s0_clip", "checkpoint.pt"))
    ap.add_argument("--shuffle-caption", action="store_true",
                    help="also run a caption from a different phantom as control")
    a = ap.parse_args()

    scale, rms = compute_scale("train_pool")
    ref = float(np.load(os.path.join(ROOT, "data", "bp_train_pool.npz"))["ref"])
    net = load_model(a.ckpt)
    mu, w = pca_basis()
    print(f"scale {scale:.3f}  ref {ref:.3f}")

    report = {"checkpoint": os.path.relpath(a.ckpt, ROOT), "ref": ref,
              "scale": scale, "cases": {}}

    for name in a.targets:
        d = FIO.load(name, "TM")
        caps = [CAPTION[name]] + ([CAPTION["FoamTwinDiel"]] if a.shuffle_caption else [])
        embs = encode_captions(caps, mu, w)
        for f in a.freq:
            i = int(np.argmin(np.abs(d["freq"] / 1e9 - f)))
            f_ghz = float(d["freq"][i] / 1e9)
            es32, ei32 = resample_fields(d, i)
            cal = es32 / (np.abs(ei32) + 1e-9)
            x = np.stack([cal.real, cal.imag], 0) * scale
            rec, src = fresnel_geometry(f_ghz)
            bp = bp_raw(cal, np.repeat(rec[None], N_TX, 0), src)
            gt = phantom(name, f_ghz)
            res = infer_case(net, x, bp, gt, torch.from_numpy(embs[:1]),
                             ref, scale)
            key = f"{name}_{f_ghz:g}GHz"
            case = {"caption": caps[0], "views": int(d["escat"][i].shape[0]),
                    "nmse_A": res["A"]["nmse"], "nmse_B": res["B"]["nmse"],
                    "gain_pct": 100 * (res["A"]["nmse"] - res["B"]["nmse"]) / res["A"]["nmse"]}
            if a.shuffle_caption and len(embs) > 1:
                rs = infer_case(net, x, bp, gt, torch.from_numpy(embs[1:2]), ref, scale)
                case["nmse_shuf"] = rs["B"]["nmse"]
            report["cases"][key] = case
            print(f"{key:26s} A {case['nmse_A']:.4f}  B {case['nmse_B']:.4f}  "
                  f"gain {case['gain_pct']:+.1f}%")
            np.savez(os.path.join(OUT, f"{key}.npz"),
                     out_A=res["A"]["out"], out_B=res["B"]["out"], gt=gt, bp=bp, es=x)

    with open(os.path.join(OUT, "fresnel_zero_shot.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("wrote", os.path.join(OUT, "fresnel_zero_shot.json"))


if __name__ == "__main__":
    main()
