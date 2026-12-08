"""Analyse the R6 robustness sweep and emit the pre-registered verdict.

Reads results/robust_R6/runs/R6_s<seed>_<cond>/pred.npz, recomputes the per-
sample complex NMSE that eval/metrics.py defines, then reports paired
differences with a scene-level bootstrap, a seed-level t interval, a win count
and a Holm-corrected paired t test. The verdict follows Gate 1 to Gate 3 of
results/PROTOCOL-R6-结论稳健性复核.md and is written out, not chosen after
looking at the numbers.

Usage:
    python code/robust/analyze_r5.py
"""

import json
import os

import numpy as np
import yaml
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def per_sample_nmse(pred, true):
    p = pred[:, 0] + 1j * pred[:, 1]
    t = true[:, 0] + 1j * true[:, 1]
    num = np.sum(np.abs(p - t) ** 2, axis=(1, 2))
    den = np.maximum(np.sum(np.abs(t) ** 2, axis=(1, 2)), 1e-12)
    return num / den


def load_runs(out_root):
    runs = {}
    runs_dir = os.path.join(out_root, "runs")
    if not os.path.isdir(runs_dir):
        return runs
    for name in sorted(os.listdir(runs_dir)):
        if not name.startswith("R6_s"):
            continue
        try:
            stem = name[len("R6_s"):]
            seed_s, cond = stem.split("_", 1)
            seed = int(seed_s)
        except ValueError:
            continue
        pred_p = os.path.join(runs_dir, name, "pred.npz")
        res_p = os.path.join(runs_dir, name, "test_results.json")
        if not (os.path.exists(pred_p) and os.path.exists(res_p)):
            continue
        z = np.load(pred_p)
        runs[(seed, cond)] = dict(
            nmse=per_sample_nmse(z["pred"], z["true"]),
            mean=json.load(open(res_p, encoding="utf-8"))["test30"]["nmse"],
        )
    return runs


def paired(a, b, boots, seed_base):
    """a and b are per-sample NMSE arrays of the same test set, in the same order."""
    d = a - b
    r = 100.0 * d.mean() / a.mean()
    rng = np.random.default_rng(seed_base)
    n = len(a)
    rb = np.empty(boots)
    for k in range(boots):
        idx = rng.integers(0, n, n)
        a_b, b_b = a[idx], b[idx]
        rb[k] = 100.0 * (a_b.mean() - b_b.mean()) / a_b.mean()
    return dict(rel=r, d_mean=float(d.mean()), d_std=float(d.std(ddof=1)),
                boot_lo=float(np.percentile(rb, 2.5)), boot_hi=float(np.percentile(rb, 97.5)),
                boot=rb)


def holm(pvals, alpha):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * pvals[i]))
        adj[i] = prev
    return adj, [p <= alpha for p in adj]


def main():
    cfg = yaml.safe_load(open(os.path.join(HERE, "config_R6.yaml"), encoding="utf-8"))
    out = os.path.join(ROOT, cfg["out_root"])
    an = os.path.join(out, "analysis")
    os.makedirs(an, exist_ok=True)
    runs = load_runs(out)

    seeds = sorted({s for s, c in runs})
    conds = ["A", "clip", "struct", "rand"]
    missing = [(s, c) for s in cfg["main"]["seeds"] for c in conds if (s, c) not in runs]
    if missing:
        print(f"[warn] {len(missing)} runs missing: {missing}")
    seeds = [s for s in seeds if all((s, c) in runs for c in conds)]
    if not seeds:
        print("no complete seed yet, nothing to analyse")
        return

    st = cfg["stats"]
    base, boots = st["bootstrap_seed_base"], st["bootstrap_b"]
    table = []
    pairs = {"clip_vs_A": [], "struct_vs_clip": [], "rand_vs_A": []}
    for s in seeds:
        a, c = runs[(s, "A")]["nmse"], runs[(s, "clip")]["nmse"]
        sv, rv = runs[(s, "struct")]["nmse"], runs[(s, "rand")]["nmse"]
        pc = paired(a, c, boots, base + s)
        ps = paired(c, sv, boots, base + 100 + s)
        pr = paired(rv, a, boots, base + 200 + s)   # positive = random is worse than constant
        pairs["clip_vs_A"].append(pc["rel"])
        pairs["struct_vs_clip"].append(ps["rel"])
        pairs["rand_vs_A"].append(pr["rel"])
        a_m, c_m = runs[(s, "A")]["mean"], runs[(s, "clip")]["mean"]
        sv_m, rv_m = runs[(s, "struct")]["mean"], runs[(s, "rand")]["mean"]
        table.append(dict(seed=s, A=a_m, clip=c_m, struct=sv_m, rand=rv_m,
                          rel_clip=pc["rel"], ci_clip=[pc["boot_lo"], pc["boot_hi"]],
                          rel_struct=ps["rel"], rel_rand=pr["rel"],
                          ci_rand=[pr["boot_lo"], pr["boot_hi"]],
                          rel_clip_json=100.0 * (a_m - c_m) / a_m,
                          rel_struct_json=100.0 * (c_m - sv_m) / c_m,
                          rel_rand_json=100.0 * (rv_m - a_m) / a_m))
        print(f"  seed {s}: A {table[-1]['A']:.4f} clip {table[-1]['clip']:.4f} "
              f"struct {table[-1]['struct']:.4f} rand {table[-1]['rand']:.4f} "
              f"| clip gain {pc['rel']:+.2f}% [{pc['boot_lo']:+.2f}, {pc['boot_hi']:+.2f}]")

    # seed level
    def seed_level(vals):
        v = np.asarray(vals)
        n = len(v)
        mean = float(v.mean())
        sd = float(v.std(ddof=1)) if n > 1 else 0.0
        half = float(stats.t.ppf(0.975, n - 1)) * sd / np.sqrt(n) if n > 1 else 0.0
        return dict(mean=mean, sd=sd, ci=[mean - half, mean + half], n=n,
                    win=int((v > 0).sum()), t_crit=float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0)

    lvl = {"clip_vs_A": seed_level(pairs["clip_vs_A"]),
           "struct_vs_clip": seed_level(pairs["struct_vs_clip"]),
           "rand_vs_A": seed_level(pairs["rand_vs_A"])}

    pvals = []
    for key in ("clip_vs_A", "struct_vs_clip", "rand_vs_A"):
        a_arr = np.asarray(pairs[key])
        pvals.append(float(stats.ttest_1samp(a_arr, 0.0).pvalue))
    p_holm, sig = holm(pvals, st["alpha"])
    for key, p, ph, s_ in zip(lvl.keys(), pvals, p_holm, sig):
        lvl[key].update(p=p, p_holm=ph, sig_bool=bool(s_))

    g = lvl["clip_vs_A"]
    stable = (g["win"] == g["n"]) and all(t["ci_clip"][0] > 0 for t in table) and g["ci"][0] > 0
    firm = (g["win"] >= g["n"] - 1) and g["ci"][0] > 0
    dependent = g["win"] == 3 or (g["ci"][0] <= 0 <= g["ci"][1])
    gate1 = ("稳定" if stable else "成立但幅度下调" if firm else
             "条件依赖" if dependent else "不成立")

    d1 = lvl["struct_vs_clip"]
    d2 = lvl["rand_vs_A"]
    tol_pct = st["min_relative_d1"] * 100
    d2_ok = sum(1 for t in table if t["ci_rand"][0] > 0)
    gate2 = ("成立" if (abs(d1["mean"]) < tol_pct and d2_ok >= len(table) - 1)
             else "部分成立" if d1["ci"][0] > 0 else "不成立")

    same_order = 0
    for t in table:
        if (t["clip"] < t["A"] and t["rand"] > t["A"]
                and abs(t["rel_struct"]) < tol_pct):
            same_order += 1
    gate3 = "重现" if same_order >= max(1, len(table) - 1) else "未重现"

    summary = dict(version="R6-v1.0", seeds=seeds, table=table, seed_level=lvl,
                   note="table means come from test_results.json (30 dB, eval noise "
                        "seed+7777); rel_clip and its intervals are computed from pred.npz "
                        "per-sample NMSE (noise seed+999), so the two differ in the third "
                        "decimal. The paired difference is unaffected because both "
                        "conditions of a seed share one noise realisation.",
                   gate=dict(gate1=gate1, gate2=gate2, gate3=gate3, order_matches=same_order),
                   config=cfg)
    with open(os.path.join(an, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=float)

    with open(os.path.join(an, "paired_by_seed.csv"), "w", encoding="utf-8") as f:
        f.write("seed,A,clip,struct,rand,rel_clip,rel_clip_json,ci_lo,ci_hi,rel_struct,rel_rand,ci_rand_lo,ci_rand_hi\n")
        for t in table:
            f.write(f"{t['seed']},{t['A']:.6f},{t['clip']:.6f},{t['struct']:.6f},{t['rand']:.6f},"
                    f"{t['rel_clip']:.3f},{t['rel_clip_json']:.3f},"
                    f"{t['ci_clip'][0]:.3f},{t['ci_clip'][1]:.3f},"
                    f"{t['rel_struct']:.3f},{t['rel_rand']:.3f},{t['ci_rand'][0]:.3f},{t['ci_rand'][1]:.3f}\n")

    lines = [
        "# R6 判定", "",
        f"种子：{seeds}；Gate 1 主结论：**{gate1}**；Gate 2 归因：**{gate2}**；Gate 3 排序：**{gate3}**（{same_order}/{len(table)} 个种子满足 struct≈clip<A<rand）", "",
        "| 种子 | A 常数 | clip 文本 | struct 手工 | rand 随机 | 文本改善（逐样本） | 文本改善（论文口径） | 文本 95% 区间 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in table:
        lines.append(f"| {t['seed']} | {t['A']:.4f} | {t['clip']:.4f} | {t['struct']:.4f} | "
                     f"{t['rand']:.4f} | {t['rel_clip']:+.2f}% | {t['rel_clip_json']:+.2f}% | "
                     f"[{t['ci_clip'][0]:+.2f}, {t['ci_clip'][1]:+.2f}] |")
    lines += [
        "",
        f"文本改善的种子均值 {g['mean']:+.2f}%，sd {g['sd']:.2f}，"
        f"95% t 区间 [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}]，正向 {g['win']}/{g['n']}，"
        f"配对 t 检验 p={g['p']:.4f}，Holm 校正后 p={g['p_holm']:.4f}",
        f"手工槽相对文本 {d1['mean']:+.2f}% [{d1['ci'][0]:+.2f}, {d1['ci'][1]:+.2f}]；"
        f"随机向量相对常数 {d2['mean']:+.2f}% [{d2['ci'][0]:+.2f}, {d2['ci'][1]:+.2f}]，"
        f"随机更差 {d2['win']}/{d2['n']}，每种子 bootstrap 区间下界>0 的 {d2_ok}/{len(table)}",
        "",
        "口径说明：论文口径一列由 test_results.json 的 test30 均值直接算出，与论文报的 6.9% 同源；"
        "逐样本一列由 pred.npz 复算，两者共享同一噪声实现，差异只在评估噪声序列 seed+999 与 seed+7777 不同，"
        "故第三代小数可能相差。判定与区间一律用逐样本口径，因为它是 bootstrap 的同源量。",
        "",
        "## 论文动作",
        "",
    ]
    if gate1 == "稳定":
        lines.append("按协议第 11 节模板一改写摘要：报均值与范围，删去单点 6.9%。")
    elif gate1 == "成立但幅度下调":
        lines.append("保留主结论，全部数值改为均值与区间，措辞从 6.9% 改为均值。")
    elif gate1 == "条件依赖":
        lines.append("摘要与结论必须改写为初始化依赖，正文补逐种子表，协议第 11 节模板二。")
    else:
        lines.append("主线重定位，协议第 11 节模板三，不再以文本条件占优作为主结论。")
    with open(os.path.join(an, "verdict.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                             "font.family": "serif"})
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        x = np.arange(len(table))
        for i, t in enumerate(table):
            ax.errorbar(i - 0.12, t["rel_clip"], yerr=[[t["rel_clip"] - t["ci_clip"][0]],
                                                       [t["ci_clip"][1] - t["rel_clip"]]],
                        fmt="o", ms=3.2, color="C3", capsize=1.8, lw=0.8)
            ax.plot(i + 0.12, t["rel_rand"], "s", ms=3.2, color="C7")
        ax.axhline(0, color="0.4", lw=0.6)
        ax.axhline(g["mean"], color="C3", lw=0.8, ls="--")
        ax.set_xticks(x, [f"s{t['seed']}" for t in table])
        ax.set_ylabel("relative NMSE change (%)")
        ax.set_xlabel("pretraining seed")
        ax.set_title("text vs constant (red, 95% CI) and random vs constant (grey)", fontsize=6.5)
        fig.tight_layout(pad=0.3)
        fig.savefig(os.path.join(an, "fig_R6_gain.png"), dpi=300)
        fig.savefig(os.path.join(an, "fig_R6_gain.pdf"))
        plt.close(fig)
        print("  wrote fig_R6_gain.pdf/.png")
    except Exception as e:
        print(f"[warn] figure skipped: {e}")

    print(f"\nGate1 {gate1} | Gate2 {gate2} | Gate3 {gate3}")
    print(f"wrote {an}")


if __name__ == "__main__":
    main()
