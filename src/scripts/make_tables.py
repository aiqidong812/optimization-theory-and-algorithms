"""从 results/runs/*.json 生成 LaTeX 表格与正文宏（保证正文数字与实验一致）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mc.data import ROOT

RUNS = ROOT / "results" / "runs"
TAB = ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
TEX = ROOT / "report" / "tex"


def load_all():
    out = []
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "test_rmse" in d:
            d["_file"] = p.name
            out.append(d)
    return out


def complete_sets(runs, keyf):
    groups = {}
    for d in runs:
        groups.setdefault(keyf(d), []).append(d)
    out = []
    for k, v in groups.items():
        folds = {d["fold"] for d in v}
        if len(folds) == 5:
            v = sorted(v, key=lambda d: d["fold"])
            out.append((k, v, float(np.mean([d["test_rmse"] for d in v])),
                        float(np.std([d["test_rmse"] for d in v], ddof=1))))
    return sorted(out, key=lambda t: t[2])


def fmt(v, nd=4):
    return f"{v:.{nd}f}"


def best_or_none(runs, keyf):
    cs = complete_sets(runs, keyf)
    return cs[0] if cs else None


def tab_main(runs, out):
    bias = best_or_none([d for d in runs if d["method"] == "bias"], lambda d: "bias")
    conv = best_or_none([d for d in runs if d["method"] == "convex"],
                        lambda d: ("convex", round(d["alpha"], 6), d["rank"]))
    als = best_or_none([d for d in runs if d["method"] == "als"],
                       lambda d: ("als", d["rank"], round(d["alpha"], 6), d.get("init", "spectral")))
    scaled = best_or_none([d for d in runs if d["method"] == "scaledgd"],
                          lambda d: ("scaledgd", d["rank"], d.get("eta"),
                                     round(d.get("lam", 0), 4), d.get("init_scale"),
                                     d.get("proj_radius")))
    rows = []
    for name, item, hp in [
        ("偏置 $\\mu+b_u+b_i$", bias, "--"),
        ("凸 Soft-Impute", conv,
         rf"$\alpha={conv[0][1]:g}$, $r_{{\max}}={conv[0][2]}$" if conv else "--"),
        ("非凸 ALS", als,
         rf"$r={als[0][1]}$, $\alpha={als[0][2]:g}$" if als else "--"),
        ("非凸 ScaledGD", scaled,
         rf"$r={scaled[0][1]}$, $\eta={scaled[0][2]:g}$" if scaled else "--"),
    ]:
        if item is None:
            continue
        _, v, mean, std = item
        rm = [d["test_rmse"] for d in v]
        unm = float(np.mean([d["test_rmse_unclipped"] for d in v]))
        ts = [d["time_s"] / 60 for d in v]
        tm, t_lo, t_hi = np.mean(ts), min(ts), max(ts)
        rows.append(" & ".join([name, hp] + [fmt(x) for x in rm] +
                               [f"{fmt(mean)} $\\pm$ {fmt(std)}", fmt(unm),
                                f"{tm:.1f} ({t_lo:.1f}--{t_hi:.1f})"]))
    body = "\\\\\n".join(r.rstrip("\\") for r in rows)
    out.write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{5 折交叉验证 RMSE（预测截断到 $[0.5,5]$；"不截断"列为不截断预测的 5 折均值；
时间为单折训练时间的 5 折均值，括号内为单折范围，单位 min。第 1 折参与选参，第 2--5 折未参与选参）}}
\label{{tab:cv}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{llcccccccc}}
\toprule
方法 & 超参数 & 折1 & 折2 & 折3 & 折4 & 折5 & 均值$\pm$标准差 & 不截断 & 时间 (min) \\
\midrule
{body}\\
\bottomrule
\end{{tabular}}
\end{{table}}
""", encoding="utf-8")
    return bias, conv, als, scaled


def tab_scaledgd_grid(runs, out):
    """第 1 折上 ScaledGD 的超参数探查（含失败的原始理论尺度配置）。"""
    g = [d for d in runs if d["method"] == "scaledgd" and d["fold"] == 0]
    if not g:
        return
    g.sort(key=lambda d: (d.get("init_scale", 1), d["eta"], d.get("lam", 0)))
    lines = []
    for d in g:
        h = d["history"][-1]
        pr = d.get("proj_radius")
        pr_s = f"{pr:g}" if isinstance(pr, (int, float)) else "--"
        lines.append(
            f"{d['eta']:g} & {d.get('lam', 0):g} & {d.get('init_scale', 1):g} & "
            f"{pr_s} & {len(d['history'])} & "
            f"{fmt(h['train_rmse'])} & {fmt(d['test_rmse'])} & {d['time_s']:.0f}\\\\")
    out.write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{ScaledGD 在第 1 折上的超参数探查（$r=20$，谱初始化；$c$ 为初值缩放因子，
$B$ 为缩放投影半径因子，\texttt{{--}} 表示未加缩放投影）。最后两行是未按真实数据度数分布修正的理论尺度 $c=1$。}}
\label{{tab:sgdgrid}}
\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{cccccccc}}
\toprule
$\eta$ & $\lambda$ & $c$ & $B$因子 & 迭代 & 训练 RMSE & 测试 RMSE & 时间 (s)\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")


def tab_ablation(runs, out):
    """同一初始化/同一正则下，预条件与否的收敛对照（第 1 折）。"""
    sg = [d for d in runs if d["method"] == "scaledgd" and d["fold"] == 0
          and d["eta"] == 0.008 and d.get("proj_radius") == 1.05]
    gd = [d for d in runs if d["method"] == "gd" and d["fold"] == 0
          and d.get("proj_radius") == 1.05]
    if not sg or not gd:
        return
    s, g = max(sg, key=lambda d: len(d["history"])), max(gd, key=lambda d: len(d["history"]))

    def at(d, it):
        h = d["history"]
        return h[it - 1].get("test_rmse", float("nan")) if len(h) >= it else float("nan")

    lines = []
    for name, d in (("ScaledGD（预条件）", s), ("GD（无预条件）", g)):
        vals = [fmt(at(d, i)) for i in (10, 20, 40, 60)] + [fmt(d["test_rmse"])]
        lines.append(f"{name} & {len(d['history'])} & " + " & ".join(vals) +
                     f" & {d['time_s']:.0f}\\\\")
    out.write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{预条件化消融（第 1 折，$r=20$，$\lambda=3000$，同一谱初始化与同一投影半径）。
GD 步长按 $\hat\sigma_1$ 归一化（$\hat\sigma_1=\sigma_1(p^{{-1}}\Pom(A))$），取 $\eta_{{\rm GD}}=0.3$。}}
\label{{tab:ablation}}
\small
\begin{{tabular}}{{lccccccc}}
\toprule
方法 & 迭代数 & $t=10$ & $t=20$ & $t=40$ & $t=60$ & 最终 & 时间 (s)\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")


def tab_illcond(out):
    p = ROOT / "results" / "illcond.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    by = {(r["kappa"], r["method"]): r for r in d["runs"]}
    lines = []
    for k in d["kappas"]:
        s, g = by[(k, "scaledgd")], by[(k, "gd")]
        fmt_it = lambda v: str(v) if v is not None else f"$>{d['T']}$"
        lines.append(f"{k} & {fmt_it(s['iters_to_target'])} & "
                     f"{s['final_rel_err']:.2e} & {fmt_it(g['iters_to_target'])} & "
                     f"{g['final_rel_err']:.2e}\\\\")
    out.write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{合成数据上条件数 $\kappa$ 对收敛的影响
（$n={d['n']}$，$r={d['r']}$，$p={d['p']:g}$，$\eta={d['eta']:g}$，无噪声，
$\lambda=0$，无缩放投影，{d['T']} 次迭代全部跑满、不提前停机）。"迭代"为相对重构误差首次低于 {d['target']:g} 的次数。}}
\label{{tab:illcond}}
\small
\begin{{tabular}}{{ccccc}}
\toprule
$\kappa$ & \multicolumn{{2}}{{c}}{{ScaledGD}} & \multicolumn{{2}}{{c}}{{GD}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
 & 迭代 & {d['T']} 次迭代后误差 & 迭代 & {d['T']} 次迭代后误差\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")


def tab_hyper(runs, out):
    grid = [d for d in runs if d["method"] == "als" and d["fold"] == 0]
    if not grid:
        return
    grid = [d for d in grid if d.get("init", "spectral") == "spectral"]
    grid.sort(key=lambda d: (d["rank"], d["alpha"]))
    rows = []
    for d in grid:
        rows.append(f"{d['rank']} & {d['alpha']:g} & {fmt(d['lam'], 2)} & "
                    f"{len(d['history'])} & {fmt(d['history'][-1]['train_rmse'])} & "
                    f"{fmt(d['test_rmse'])} & {d['time_s']:.0f}\\\\")
    out.write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{非凸 ALS 的超参数网格（第 1 折测试 RMSE；$\lambda=\alpha\cdot\bar n_u$，$\bar n_u\approx115$）}}
\label{{tab:grid}}
\small
\begin{{tabular}}{{ccccccc}}
\toprule
秩 $r$ & $\alpha$ & $\lambda$ & 扫描次数 & 训练 RMSE & 测试 RMSE & 时间 (s)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")


def tab_init(runs, out):
    rows = []
    for init in ("spectral", "random"):
        sel = [d for d in runs if d["method"] == "als" and d["fold"] == 0
               and d.get("init", "spectral") == init and d["rank"] == 20
               and abs(d["alpha"] - 0.05) < 1e-9]
        if sel:
            d = sel[0]
            final = d["history"][-1]
            rows.append(f"{'谱初始化' if init == 'spectral' else '随机初始化'} & "
                        f"{d['n_sweeps']} & {fmt(final['train_rmse'])} & "
                        f"{fmt(final['test_rmse'])} & {d['time_s']:.0f}\\\\")
    if len(rows) < 2:
        return
    out.write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{初始化方式对 ALS 的影响（第 1 折，$r=20$，$\alpha=0.05$；每种初始化各为单次运行）}}
\label{{tab:init}}
\small
\begin{{tabular}}{{lcccc}}
\toprule
初始化 & 扫描次数 & 训练 RMSE & 测试 RMSE & 时间 (s)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")


def macros(runs, bias, conv, als, scaled=None):
    lines = ["% 由 scripts/make_tables.py 自动生成，请勿手工编辑"]
    if bias:
        lines.append(rf"\newcommand{{\TestRMSEBias}}{{{fmt(bias[2])}}}")
    if conv:
        lines.append(rf"\newcommand{{\TestRMSEConv}}{{{fmt(conv[2])}}}")
        lines.append(rf"\newcommand{{\TimeConv}}{{{np.mean([d['time_s'] for d in conv[1]])/60:.1f}\,min}}")
        lines.append(rf"\newcommand{{\RankConv}}{{{int(np.mean([d['eff_rank'] for d in conv[1]]))}}}")
    if als:
        lines.append(rf"\newcommand{{\TestRMSEAls}}{{{fmt(als[2])}}}")
        lines.append(rf"\newcommand{{\TimeAls}}{{{np.mean([d['time_s'] for d in als[1]])/60:.1f}\,min}}")
        lines.append(rf"\newcommand{{\RankAls}}{{{als[0][1]}}}")
    if conv and als:
        lines.append(rf"\newcommand{{\DeltaConvAls}}{{{conv[2] - als[2]:+.3f}}}")
        tc = np.mean([d["time_s"] for d in conv[1]])
        ta = np.mean([d["time_s"] for d in als[1]])
        lines.append(rf"\newcommand{{\TimeRatio}}{{{tc / ta:.1f}}}")
        lines.append(rf"\newcommand{{\TestRMSELower}}{{{fmt(conv[2] - als[2], 3)}}}")
    if bias and als:
        lines.append(rf"\newcommand{{\TestRMSELowerBias}}{{{fmt(bias[2] - als[2], 3)}}}")
    lmax = [d.get("lam", 0) / d.get("alpha", 1) for d in runs
            if d["method"] == "convex" and d.get("alpha")]
    if lmax:
        lines.append(rf"\newcommand{{\LamMax}}{{{np.median(lmax):.1f}}}")
    if scaled:
        lines.append(rf"\newcommand{{\TestRMSEScaled}}{{{fmt(scaled[2])}}}")
        lines.append(rf"\newcommand{{\TimeScaled}}{{{np.mean([d['time_s'] for d in scaled[1]])/60:.1f}\,min}}")
        lines.append(rf"\newcommand{{\EtaScaled}}{{{scaled[0][2]:g}}}")
        lines.append(rf"\newcommand{{\DeltaAlsScaled}}{{{scaled[2] - als[2]:+.4f}}}" if als else "")
    ip = ROOT / "results" / "illcond.json"
    if ip.exists():
        d = json.loads(ip.read_text(encoding="utf-8"))
        by = {(r["kappa"], r["method"]): r for r in d["runs"]}
        lines.append(rf"\newcommand{{\KappaMax}}{{{max(d['kappas'])}}}")
        lines.append(rf"\newcommand{{\ItersScaledKmax}}{{{by[(max(d['kappas']),'scaledgd')]['iters_to_target']}}}")
        lines.append(rf"\newcommand{{\ErrGDKmax}}{{{by[(max(d['kappas']),'gd')]['final_rel_err']:.2e}}}")
        lines.append(rf"\newcommand{{\ItersGDKone}}{{{by[(1,'gd')]['iters_to_target']}}}")
    # 不参与选参的第 2--5 折（fold != 0）均值，作为选择偏差的对照
    for name, item in [("CleanBias", bias), ("CleanConv", conv),
                       ("CleanAls", als), ("CleanScaled", scaled)]:
        if item:
            cm = np.mean([d["test_rmse"] for d in item[1] if d["fold"] != 0])
            lines.append(rf"\newcommand{{\{name}}}{{{fmt(cm)}}}")
    lines.append(rf"\newcommand{{\NAllRatings}}{{{20000263:,}}}".replace(",", "{,}"))
    (TEX / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    runs = load_all()
    bias, conv, als, scaled = tab_main(runs, TAB / "tab_main.tex")
    tab_hyper(runs, TAB / "tab_grid.tex")
    tab_init(runs, TAB / "tab_init.tex")
    tab_scaledgd_grid(runs, TAB / "tab_sgdgrid.tex")
    tab_ablation(runs, TAB / "tab_ablation.tex")
    tab_illcond(TAB / "tab_illcond.tex")
    macros(runs, bias, conv, als, scaled)
    for name, obj in [("bias", bias), ("convex", conv), ("als", als),
                      ("scaledgd", scaled)]:
        print(f"{name}: {None if obj is None else (obj[0], round(obj[2],4), round(obj[3],4))}")


if __name__ == "__main__":
    main()
