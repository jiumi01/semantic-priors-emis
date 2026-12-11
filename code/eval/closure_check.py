"""Closure check: every number written into the paper by the round-2/3/4/5 edits,
verified against the run jsons. PASS/FAIL per item; exit 1 on any FAIL.

Rounds covered: noise six-run re-scoring, slot ablation three seeds, sentence-level
intervention six/three checkpoints, contrast OOD six pairs, three mask formations,
withheld-shape paired repeats, from-scratch control, predictor-seed replication.
"""
import json, os, sys, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = lambda p: json.load(open(os.path.join(ROOT, "results", p), encoding="utf-8"))
T30 = lambda p: R(p)["test30"]["nmse"]
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  | " + detail if detail else ""))
    if not ok:
        fails.append(name)


def approx(x, target, tol):
    return abs(x - target) <= tol


# ---- 1. tab:attr (three seeds vs intact caption of same seed) -------------
b_test = {s: T30(f"robust_R6/runs/R6_s{s}_clip/test_results.json") for s in range(3)}
b_val = {s: R(f"robust_R6/runs/R6_s{s}_clip/test_results.json")["val"]["nmse"] for s in range(3)}
attr = {"count": (-1.9, -0.4), "loc": (-1.3, +0.5), "contrast": (+2.2, +2.9), "shape": (+2.5, +3.0)}
for slot, (want_test, want_val) in attr.items():
    td, vd = [], []
    for s in range(3):
        d = R(f"R6slot_{slot}_B_4500_{s}.json")
        td.append((d["test30"]["nmse"] / b_test[s] - 1) * 100)
        vd.append((d["val"]["nmse"] / b_val[s] - 1) * 100)
    check(f"tab:attr {slot} test {want_test:+.1f}%",
          approx(st.mean(td), want_test, 0.06), f"recomputed {st.mean(td):+.2f}%")
    check(f"tab:attr {slot} val {want_val:+.1f}%",
          approx(st.mean(vd), want_val, 0.06), f"recomputed {st.mean(vd):+.2f}%")

# ---- 2. sentence-level intervention --------------------------------------
recs = [R("N8_shape_swap_text.json")["recovery_estfix"]["point"]]
for s in range(1, 6):
    recs.append(R(f"N8_shape_swap_text_s{s}.json")["recovery_estfix"]["point"])
check("N8 text recovery mean 82.9%", approx(st.mean(recs) * 100, 82.9, 0.1),
      f"mean {st.mean(recs)*100:.1f}%")
check("N8 text recovery range 79.9-85.8",
      approx(min(recs) * 100, 79.9, 0.1) and approx(max(recs) * 100, 85.8, 0.1),
      f"{min(recs)*100:.1f}-{max(recs)*100:.1f}")
cells = [R("N8_shape_swap_text.json")["recovery_estcell"]["point"]]
for s in range(1, 6):
    cells.append(R(f"N8_shape_swap_text_s{s}.json")["recovery_estcell"]["point"])
check("N8 text location recovery ~2%", abs(st.mean(cells) * 100 - 2.0) <= 0.5,
      f"mean {st.mean(cells)*100:.1f}%")
ratios = []
for f in ["N8_shape_swap_text.json"] + [f"N8_shape_swap_text_s{s}.json" for s in range(1, 6)]:
    d = R(f)
    ratios.append(d["gtshp - gt"]["mean"] / d["est - gt"]["mean"] * 100)
check("N8 gtshp reproduction 77-86%",
      approx(min(ratios), 77.6, 0.2) and approx(max(ratios), 86.0, 0.2),
      f"{min(ratios):.1f}-{max(ratios):.1f}")
dep = [R("N8_shape_swap_deploy.json")["recovery_estfix"]["point"]]
for s in (1, 2):
    dep.append(R(f"N8_shape_swap_deploy_s{s}.json")["recovery_estfix"]["point"])
check("N8 deploy recovery 14-41%",
      approx(min(dep) * 100, 14.4, 0.2) and approx(max(dep) * 100, 41.4, 0.2),
      f"{min(dep)*100:.1f}-{max(dep)*100:.1f}")
bad = []
for s in (1, 2):
    d = R(f"N8_shape_swap_deploy_s{s}.json")["estcell - est"]
    bad.append(d["mean"] > 0 and d["p"] < 0.05)
d0 = R("N8_shape_swap_deploy.json")["estcell - est"]
bad.append(d0["mean"] > 0 and d0["p"] < 0.05)
check("N8 deploy location swap raises error 3/3 p<0.05", all(bad), str(bad))

# ---- 3. noise, six paired runs ------------------------------------------
runs = [R(f"robust_R6/runs/R6_s{s}_A/test_results.json") for s in range(6)]
runs_text = [R(f"robust_R6/runs/R6_s{s}_clip/test_results.json") for s in range(6)]
for db, w_const, w_text, w_gain in ((30, 0.0666, 0.0623, 6.4), (20, 0.0746, 0.0687, 7.8),
                                    (10, 0.1358, 0.1180, 13.0)):
    c = st.mean([r[f"test{db}"]["nmse"] for r in runs])
    t = st.mean([r[f"test{db}"]["nmse"] for r in runs_text])
    check(f"noise {db}dB const {w_const}", approx(c, w_const, 5e-5), f"{c:.4f}")
    check(f"noise {db}dB text {w_text}", approx(t, w_text, 5e-5), f"{t:.4f}")
    g = st.mean([(1 - runs_text[i][f"test{db}"]["nmse"] /
                  runs[i][f"test{db}"]["nmse"]) * 100 for i in range(6)])
    check(f"noise {db}dB paired gain {w_gain}%", approx(g, w_gain, 0.05), f"{g:.2f}%")

# ---- 4. contrast OOD, six pairs -----------------------------------------
s0 = R("N7_ood_contrast.json")
check("OOD seed0 30dB const 0.0757", approx(s0["ood_test"]["const_30"]["mean"], 0.0757, 5e-5))
check("OOD seed0 30dB text 0.0774", approx(s0["ood_test"]["text_30"]["mean"], 0.0774, 5e-5))
pairs_neg = {30: 0, 20: 0}
for s in range(6):
    f = "N7_ood_contrast.json" if s == 0 else f"N7_ood_contrast_s{s}.json"
    d = R(f)["ood_test"]
    g30 = (1 - d["text_30"]["mean"] / d["const_30"]["mean"]) * 100
    g20 = (1 - d["text_20"]["mean"] / d["const_20"]["mean"]) * 100
    pairs_neg[30] += g30 < 0
    pairs_neg[20] += g20 < 0
check("OOD sign negative 4/6 at both levels", pairs_neg[30] == 4 and pairs_neg[20] == 4,
      str(pairs_neg))
bin_means = []
drops = []
for s in range(6):
    f = "N7_ood_breakdown.json" if s == 0 else f"N7_ood_breakdown_s{s}.json"
    d = R(f)
    g = [b["gain"] for b in d["bins"]]
    bin_means.append(g)
    drops.append(g[0] - g[2])
m = [st.mean([b[i] for b in bin_means]) for i in range(3)]
check("OOD bin means +14.3/+3.5/-2.4",
      approx(m[0], 14.3, 0.1) and approx(m[1], 3.5, 0.1) and approx(m[2], -2.4, 0.1),
      f"{m[0]:+.1f}/{m[1]:+.1f}/{m[2]:+.1f}")
check("OOD drop 12-20 points within pair",
      approx(min(drops), 12, 0.6) and approx(max(drops), 20, 0.6) and all(x > 0 for x in drops),
      f"{min(drops):.1f}-{max(drops):.1f}")
check("OOD bins monotone in all six pairs",
      all(b[0] > b[1] > b[2] for b in bin_means), "")

# ---- 5. three mask formations -------------------------------------------
mask = {
    "16": {"CHK": (["CHK_A_4500_0", "CHK_A_4500_1", "CHK_A_4500_2"], 0.0631),
           "MB": (["MB16_A_4500_0", "MB_A_4500_1", "MB_A_4500_2"], 0.0658),
           "MR": (["MR16_A_4500_0", "MR_A_4500_1", "MR_A_4500_2"], 0.0672)},
    "32": {"CHK": (["CHK32_A_4500_0", "CHK32_A_4500_1", "CHK32_A_4500_2"], 0.0198),
           "MB": (["MB32_A_4500_0", "MB32_A_4500_1", "MB32_A_4500_2"], 0.0171),
           "MR": (["MR32_A_4500_0", "MR32_A_4500_1", "MR32_A_4500_2"], 0.0672)},
}
for k, d in mask.items():
    for t, (fs, want) in d.items():
        v = st.mean([T30(f + ".json") for f in fs])
        check(f"mask oracle{k} {t} {want}", approx(v, want, 5e-5), f"{v:.4f}")

# ---- 6. withheld-shape paired repeats ------------------------------------
base_a = [T30(f"bnbase_A_50_{s}.json") for s in range(3)]
base_b = [T30(f"bnbase_B_50_{s}.json") for s in range(3)]
fc_b = [T30("bnfc_B_50_0.json")] + [T30(f"bnfcP_B_50_{s}.json") for s in (1, 2)]
fs_a = [T30("bnfs_A_50_0.json")] + [T30(f"bnfsP_A_50_{s}.json") for s in (1, 2)]
fs_b = [T30("bnfs_B_50_0.json")] + [T30(f"bnfsP_B_50_{s}.json") for s in (1, 2)]
check("withheld const 0.1352", approx(st.mean(base_a), 0.1352, 5e-5), f"{st.mean(base_a):.4f}")
check("withheld text 0.1493", approx(st.mean(base_b), 0.1493, 5e-5), f"{st.mean(base_b):.4f}")
hand = [(base_b[i] / base_a[i] - 1) * 100 for i in range(3)]
check("withheld handicap 10.5% all positive",
      approx(st.mean(hand), 10.5, 0.05) and all(h > 0 for h in hand),
      f"{st.mean(hand):.1f}% {[round(h,1) for h in hand]}")
check("withheld conditioner 0.1423", approx(st.mean(fc_b), 0.1423, 5e-5), f"{st.mean(fc_b):.4f}")
rec = [(base_b[i] - fc_b[i]) / base_b[i] * 100 for i in range(3)]
check("withheld recovery 4.7% range 2.4-8.7",
      approx(st.mean(rec), 4.7, 0.05) and approx(min(rec), 2.4, 0.05)
      and approx(max(rec), 8.7, 0.05), f"{st.mean(rec):.1f}% {[round(r,1) for r in rec]}")
check("withheld full adapt 0.1802/0.1806",
      approx(st.mean(fs_a), 0.1802, 5e-5) and approx(st.mean(fs_b), 0.1806, 5e-5),
      f"{st.mean(fs_a):.4f}/{st.mean(fs_b):.4f}")

# ---- 7. from-scratch control --------------------------------------------
sa = st.mean([T30(f"scratch50_A_A_50_{s}.json") for s in range(3)])
sb = st.mean([T30(f"scratch50_B_B_50_{s}.json") for s in range(3)])
check("scratch50 0.3442/0.3502", approx(sa, 0.3442, 5e-5) and approx(sb, 0.3502, 5e-5),
      f"{sa:.4f}/{sb:.4f}")

# ---- 8. predictor-seed replication (round 5) -----------------------------
caps = [R(f)["acc"] for f in ("caption_est.json", "caption_estS1.json", "caption_estS2.json")]
for key, want in (("count", 91.4), ("level", 93.8), ("shape", 29.1), ("cell", 64.8)):
    v = st.mean([c[key] for c in caps]) * 100
    check(f"caption acc {key} {want}%", approx(v, want, 0.05), f"{v:.2f}%")
spread = max(max(c[k] for c in caps) - min(c[k] for c in caps) for k in ("count", "level", "shape", "cell")) * 100
check("caption acc spread <= 3.2 points", spread <= 3.2 + 1e-9, f"{spread:.1f} pt")

CONST = 0.0675
CONST6 = [0.0675, 0.0673, 0.0660, 0.0647, 0.0662, 0.0680]
ests = [T30(n) for n in ("R6est_B_4500_0.json", "R6est_B_4500_1.json", "R6est_B_4500_2.json",
                         "R6estS1_B_4500_1.json", "R6estS2_B_4500_2.json")]
m = st.mean(ests)
check("deployment est 0.0666 over five runs", approx(m, 0.0666, 5e-5), f"{m:.4f}")
check("deployment est sd 0.0004", approx(st.stdev(ests), 0.0004, 1e-4), f"{st.stdev(ests):.4f}")
check("deployment vs six-run constant, percent",
      approx((st.mean(CONST6) - m) / st.mean(CONST6) * 100, 0.0, 0.02),
      f"{(st.mean(CONST6) - m) / st.mean(CONST6) * 100:.3f}%")
check("deployment seed-0 read, percent (legacy)",
      approx((CONST - m) / CONST * 100, 1.31, 0.02),
      f"{(CONST - m) / CONST * 100:.2f}%")
check("deployment runs within 0.0660-0.0670",
      approx(min(ests), 0.0660, 5e-5) and approx(max(ests), 0.0670, 5e-5),
      f"{min(ests):.4f}-{max(ests):.4f}")

e2es = [T30(f"e2e20k_{s}.json") for s in range(3)]
check("e2e values 0.4501/0.4723/0.4714",
      approx(e2es[0], 0.4501, 5e-5) and approx(e2es[1], 0.4723, 5e-5)
      and approx(e2es[2], 0.4714, 5e-5), str([round(x, 4) for x in e2es]))
check("e2e mean 0.4646", approx(st.mean(e2es), 0.4646, 5e-5), f"{st.mean(e2es):.4f}")
check("e2e sd 0.0126", approx(st.stdev(e2es), 0.0126, 1e-4), f"{st.stdev(e2es):.4f}")

groups = [R(f) for f in ("N3_attr_groups.json", "attr_groups_estS1.json", "attr_groups_estS2.json")]
strict = st.mean([g["marginal"]["shape"]["acc"] for g in groups]) * 100
check("strict shape rate 10.8%", approx(strict, 10.8, 0.05), f"{strict:.2f}%")


def grp_check(label, key, n_lo, n_hi, v_lo, v_hi):
    ns = [g[key]["n"] for g in groups]
    vs = [g[key]["nmse"] for g in groups]
    check(f"group {label} n {n_lo}-{n_hi} at {v_lo}-{v_hi}",
          min(ns) >= n_lo and max(ns) <= n_hi
          and approx(min(vs), v_lo, 5e-4) and approx(max(vs), v_hi, 5e-4),
          f"{ns} {[round(v, 4) for v in vs]}")


grp_check("all-correct", "all_correct", 65, 79, 0.020, 0.031)
grp_check("only-shape-wrong", "only_shape_wrong", 283, 302, 0.040, 0.045)
grp_check("shape-ok-others-wrong", "shape_ok_others_wrong", 107, 110, 0.030, 0.042)
sb = [g["marginal"]["shape"]["nmse_bad"] for g in groups]
check("wrong shape 0.065-0.066",
      approx(min(sb), 0.065, 5e-4) and approx(max(sb), 0.066, 5e-4),
      f"{[round(v, 4) for v in sb]}")
lb = [g["marginal"]["cell"]["nmse_bad"] for g in groups]
check("wrong location 0.077-0.079",
      approx(min(lb), 0.077, 5e-4) and approx(max(lb), 0.079, 5e-4),
      f"{[round(v, 4) for v in lb]}")
worst = max(abs(g["marginal"][k]["delta"]) for g in groups for k in ("count", "level"))
check("count/level separation <= 0.022", worst <= 0.022 + 1e-9, f"{worst:.4f}")

print("\nFAILS: " + (", ".join(fails) if fails else "none"))
sys.exit(1 if fails else 0)
