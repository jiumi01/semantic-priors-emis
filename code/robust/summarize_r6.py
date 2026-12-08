"""Consolidate every R6 number the letter quotes into one markdown summary."""
import glob, json, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
ANA = os.path.join(RES, "robust_R6", "analysis", "summary.json")


def j(name):
    p = os.path.join(RES, name + ".json")
    if not os.path.exists(p):
        p = os.path.join(RES, "robust_R6", "runs", name.replace("R6_s", "R6_s"), "test_results.json")
    for cand in (os.path.join(RES, name + ".json"),
                 os.path.join(RES, "robust_R6", "runs", name, "test_results.json")):
        if os.path.exists(cand):
            p = cand
            break
    return json.load(open(p, encoding="utf-8"))


def nm(d, snr="test30"):
    return float(d[snr]["nmse"])


out = []
s = json.load(open(ANA, encoding="utf-8"))
rows = s["table"]

out.append("# R6 summary (PCA fitted on 4450 pretraining captions)\n")
out.append("## Six initialisations\n")
out.append("| seed | constant | text | hand-coded | random | text gain |")
out.append("|---|---|---|---|---|---|")
for r in rows:
    out.append("| %d | %.4f | %.4f | %.4f | %.4f | %+.2f%% |" % (
        r["seed"], r["A"], r["clip"], r["struct"], r["rand"], r["rel_clip"]))
A = np.array([r["A"] for r in rows]); C = np.array([r["clip"] for r in rows])
S = np.array([r["struct"] for r in rows]); R = np.array([r["rand"] for r in rows])
out.append("| 1-5 | %.4f | %.4f | %.4f | %.4f | |" % (A[1:].mean(), C[1:].mean(), S[1:].mean(), R[1:].mean()))
out.append("| 0-5 | %.4f | %.4f | %.4f | %.4f | |" % (A.mean(), C.mean(), S.mean(), R.mean()))

rel5 = np.array([r["rel_clip"] for r in rows if r["seed"] != 0])
rel6 = np.array([r["rel_clip"] for r in rows])
for tag, v in (("1-5", rel5), ("0-5", rel6)):
    n = len(v); m = v.mean(); sd = v.std(ddof=1); hw = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    t, p = stats.ttest_1samp(v, 0)
    out.append("\n%s: per-seed mean %+.3f%%, sd %.2f, 95%% CI [%+.2f, %+.2f], p=%.2e, Holm(3 cmp)=%.2e, positive %d/%d"
               % (tag, m, sd, m - hw, m + hw, p, min(1, 3 * p), int((v > 0).sum()), n))

# Table I
def trio(names):
    vals = [nm(j(n)) for n in names]
    return np.mean(vals), np.std(vals, ddof=1), vals

bb_a, bb_b = nm(j("R6_s0_A")), nm(j("R6_s0_clip"))
fcA = trio(["R6fc_A_A_50_%d" % k for k in range(3)])
fcB = trio(["R6fc_B_B_50_%d" % k for k in range(3)])
fsA = trio(["R6fs_A_A_50_%d" % k for k in range(3)])
fsB = trio(["R6fs_B_B_50_%d" % k for k in range(3)])

out.append("\n## Table I rows (three adaptation seeds on the R6 seed-0 checkpoint)\n")
out.append("| updated | constant | text | gap |")
out.append("|---|---|---|---|")
out.append("| none | %.4f | %.4f | %.1f%% |" % (bb_a, bb_b, (bb_a - bb_b) / bb_a * 100))
for lab, a, b in (("conditioner", fcA, fcB), ("full", fsA, fsB)):
    out.append("| %s | %.4f +- %.4f | %.4f +- %.4f | %.1f%% |" % (
        lab, a[0], a[1], b[0], b[1], (a[0] - b[0]) / a[0] * 100))
out.append("\nfull-model damage: constant %+.1f%%, text %+.1f%%" % (
    (fsA[0] / bb_a - 1) * 100, (fsB[0] / bb_b - 1) * 100))
for snr in ("test20", "test10"):
    a = np.mean([nm(j("R6fc_A_A_50_%d" % k), snr) for k in range(3)])
    b = np.mean([nm(j("R6fc_B_B_50_%d" % k), snr) for k in range(3)])
    out.append("%s: constant %.4f text %.4f gap %.1f%%" % (snr, a, b, (a - b) / a * 100))

# slot ablation, against the intact text run of the same seed
intact = nm(j("R6_s0_clip"))
out.append("\n## Slot ablation (seed 0, intact text = %.4f)\n" % intact)
out.append("| slot removed | test | val | change vs intact |")
out.append("|---|---|---|---|")
for k in ("loc", "shape", "count", "contrast"):
    d = j("R6slot_%s_B_4500_0" % k)
    out.append("| %s | %.4f | %.4f | %+.2f%% |" % (k, nm(d), nm(d, "val") if "val" in d else float("nan"),
                                                 (intact - nm(d)) / intact * 100))
out.append("\nintact validation: %.4f" % nm(j("R6_s0_clip"), "val"))

# label sweep
out.append("\n## Label sweep (conditioner only, three seeds)\n")
out.append("| labels | A | B | B-A |")
out.append("|---|---|---|---|")
for n in ("50", "100", "250", "500", "1000"):
    if n == "50":
        a, b = fcA[0], fcB[0]
    else:
        a = np.mean([nm(j("R6swA_%s_%d_A_%s_%d" % (n, k, n, k))) for k in range(3)])
        b = np.mean([nm(j("R6swB_%s_%d_B_%s_%d" % (n, k, n, k))) for k in range(3)])
    out.append("| %s | %.4f | %.4f | %.1f%% |" % (n, a, b, (a - b) / a * 100))

# occupancy ladder
out.append("\n## Occupancy ladder (one run per rung, no adaptation)\n")
out.append("| cells | NMSE | vs constant backbone %.4f |" % bb_a)
out.append("|---|---|---|")
for c in ("2", "4", "8", "16", "32"):
    v = nm(j("R6po%s_A_4500_0" % c))
    out.append("| %s | %.4f | %+.1f%% |" % (c, v, (bb_a - v) / bb_a * 100))

est = nm(j("R6est_B_4500_0"))
out.append("\n## Estimated captions\n")
out.append("test %.4f against constant %.4f, text %.4f: a %.1f%% reduction where ground-truth text gives %.1f%%"
           % (est, bb_a, bb_b, (bb_a - est) / bb_a * 100, (bb_a - bb_b) / bb_a * 100))

path = os.path.join(RES, "robust_R6", "SUMMARY-R6.md")
open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
