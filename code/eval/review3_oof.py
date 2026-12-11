"""Run-level statistics for the cross-fitted deployment arm.

Arms
  A  constant condition, six pretraining runs
  B  in-sample predicted captions, five deployment runs
  C  out-of-fold predicted captions, the same five (predictor, seed) pairs
  D  ground-truth captions, six pretraining runs, the oracle ceiling

The unit of every interval is the training run, not the test scene. B and C are
paired by (predictor training, generator seed); C and A are paired by generator
seed, which leaves three distinct seeds because two of the five deployment runs
reuse seeds 1 and 2 under a different predictor.
"""

import json
import os
import statistics as st

import numpy as np
from scipy import stats as sps

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
RES = os.path.join(ROOT, "results")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def nmse(name):
    return load(name + ".json")["test30"]["nmse"]


def robust(seed, arm):
    return load(f"robust_R6/runs/R6_s{seed}_{arm}/test_results.json")["test30"]["nmse"]


A6 = [robust(s, "A") for s in range(6)]
D6 = [robust(s, "clip") for s in range(6)]

PAIRS = [("est", 0), ("est", 1), ("est", 2), ("estS1", 1), ("estS2", 2)]
B5 = [nmse(f"R6{p}_B_4500_{s}") for p, s in PAIRS]
C5 = [nmse(f"R6oof{p[3:]}_B_4500_{s}") for p, s in PAIRS]


def ci_t(x, conf=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    tc = sps.t.ppf(0.5 + conf / 2, n - 1)
    return m, m - tc * se, m + tc * se, n - 1


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tc = sps.t.ppf(0.975, df)
    return d, d - tc * se, d + tc * se, df


def pct(d, base):
    return d / base * 100


out = {}
mA, mB, mC, mD = (st.mean(A6), st.mean(B5), st.mean(C5), st.mean(D6))
out["means"] = dict(A=mA, B=mB, C=mC, D=mD,
                    A_sd=st.stdev(A6), B_sd=st.stdev(B5),
                    C_sd=st.stdev(C5), D_sd=st.stdev(D6),
                    n=dict(A=len(A6), B=len(B5), C=len(C5), D=len(D6)))

# C against the constant arm, unpaired on the run unit (the paper's convention)
d, lo, hi, df = welch(A6, C5)
out["C_vs_A_welch"] = dict(diff=d, lo=lo, hi=hi, df=df,
                           pct=pct(d, mA), pct_lo=pct(lo, mA), pct_hi=pct(hi, mA),
                           p_welch=float(sps.ttest_ind(A6, C5, equal_var=False).pvalue))

# B against A, same convention, so the two arms are read on one scale
d, lo, hi, df = welch(A6, B5)
out["B_vs_A_welch"] = dict(diff=d, lo=lo, hi=hi, df=df,
                           pct=pct(d, mA), pct_lo=pct(lo, mA), pct_hi=pct(hi, mA),
                           p_welch=float(sps.ttest_ind(A6, B5, equal_var=False).pvalue))

# C against B, paired on (predictor, seed)
pair = np.array(C5) - np.array(B5)
m, lo, hi, dof = ci_t(pair)
t, p = sps.ttest_rel(C5, B5)
out["C_vs_B_paired"] = dict(diffs=pair.tolist(), mean=m, lo=lo, hi=hi, df=dof,
                            pct=pct(m, mB), pct_lo=pct(lo, mB), pct_hi=pct(hi, mB),
                            t=float(t), p=float(p),
                            n_C_better=int((pair < 0).sum()))

# C against A, paired by generator seed
by_seed = {}
for (p, s), v in zip(PAIRS, C5):
    by_seed.setdefault(s, []).append(v)
seeds = sorted(by_seed)
Cp = [st.mean(by_seed[s]) for s in seeds]
Ap = [A6[s] for s in seeds]
pairA = np.array(Cp) - np.array(Ap)
m, lo, hi, dof = ci_t(pairA)
t, p = sps.ttest_rel(Cp, Ap)
out["C_vs_A_paired_by_seed"] = dict(seeds=seeds, C=Cp, A=Ap, diffs=pairA.tolist(),
                                    mean=m, lo=lo, hi=hi, df=dof,
                                    pct=pct(m, st.mean(Ap)),
                                    pct_lo=pct(lo, st.mean(Ap)), pct_hi=pct(hi, st.mean(Ap)),
                                    t=float(t), p=float(p),
                                    n_C_better=int((pairA < 0).sum()))

# retention of the oracle gain
gain_A_D = mA - mD
out["retention"] = dict(gain_oracle_pct=pct(gain_A_D, mA),
                        gain_B_pct=pct(mA - mB, mA),
                        gain_C_pct=pct(mA - mC, mA),
                        retention_B=pct(mA - mB, mA) / pct(gain_A_D, mA),
                        retention_C=pct(mA - mC, mA) / pct(gain_A_D, mA))

out["runs"] = dict(A=A6, B=B5, C=C5, D=D6, pairs=[f"{p}:{s}" for p, s in PAIRS])

with open(os.path.join(RES, "REVIEW3_oof.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)

f = lambda v: f"{v:.5f}"
print("arm   mean      sd      n")
for k, v in (("A", mA), ("B", mB), ("C", mC), ("D", mD)):
    n = out["means"]["n"][k]
    sd = out["means"][k + "_sd"]
    print(f"{k}   {f(v)}  {sd:.5f}  {n}")
print()
w = out["B_vs_A_welch"]
print(f"B vs A  {w['pct']:+.2f}%  95% CI [{w['pct_lo']:+.2f}, {w['pct_hi']:+.2f}]  p={w['p_welch']:.3f}")
w = out["C_vs_A_welch"]
print(f"C vs A  {w['pct']:+.2f}%  95% CI [{w['pct_lo']:+.2f}, {w['pct_hi']:+.2f}]  p={w['p_welch']:.3f}")
q = out["C_vs_B_paired"]
print(f"C vs B  {q['pct']:+.2f}%  95% CI [{q['pct_lo']:+.2f}, {q['pct_hi']:+.2f}]  "
      f"p={q['p']:.3f}  C lower in {q['n_C_better']}/5")
q = out["C_vs_A_paired_by_seed"]
print(f"C vs A paired (3 seeds) {q['pct']:+.2f}%  95% CI [{q['pct_lo']:+.2f}, {q['pct_hi']:+.2f}]  "
      f"p={q['p']:.3f}  C lower in {q['n_C_better']}/3")
r = out["retention"]
print(f"oracle gain {r['gain_oracle_pct']:.2f}%  B retains {r['retention_B']*100:.0f}%  "
      f"C retains {r['retention_C']*100:.0f}%")
