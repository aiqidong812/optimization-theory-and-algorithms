"""从 results/runs/*.json 生成论文用图（PDF + PNG）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mc.data import ROOT

RUNS = ROOT / "results" / "runs"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C = {"conv": "#0072B2", "als": "#D55E00", "bias": "#009E73",
     "grey": "#666666", "purple": "#CC79A7",
     "scaled": "#CC79A7", "gd": "#56B4E9"}


def load(pattern: str):
    out = []
    for p in sorted(RUNS.glob(pattern + ".json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "test_rmse" in d:
            out.append(d)
    return out


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("saved", name)


def fig_convergence():
    conv = [d for d in load("convex_f0*") if d.get("max_iter")]
    conv.sort(key=lambda d: -len(d["history"]))
    # 选定配置（与 5 折交叉验证一致：r=20, alpha=0.1, 谱初始化）
    als = [d for d in load("als_f0*") if d.get("rank") == 20 and
           d.get("init", "spectral") == "spectral" and
           abs(d.get("alpha", 0) - 0.1) < 1e-9]
    if not conv:
        print("skip convergence: no convex runs")
        return
    c = conv[0]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9))

    h = c["history"]
    it = [r["iter"] for r in h]
    axes[0].plot(it, [r["obj"] for r in h], color=C["conv"], lw=1.4)
    axes[0].set_xlabel("迭代次数 $t$")
    axes[0].set_ylabel("目标函数 $F(X_t)$")
    axes[0].set_title("(a) 凸方法：目标函数单调下降")

    if "test_rmse" in h[0]:
        axes[1].plot(it, [r.get("test_rmse", np.nan) for r in h],
                     color=C["conv"], lw=1.4, label="测试 RMSE")
        axes[1].plot(it, [r["train_rmse"] for r in h], color=C["grey"],
                     lw=1.0, ls="--", label="训练 RMSE")
        axes[1].set_xlabel("迭代次数 $t$")
        axes[1].set_ylabel("RMSE")
        axes[1].set_title("(b) 凸方法：RMSE 随迭代变化")
        axes[1].legend(frameon=False)

    if als:
        ha = als[0]["history"]
        sw = [r["sweep"] for r in ha]
        axes[2].plot(sw, [r.get("test_rmse", np.nan) for r in ha],
                     color=C["als"], lw=1.4, label="测试 RMSE")
        axes[2].plot(sw, [r["train_rmse"] for r in ha], color=C["grey"],
                     lw=1.0, ls="--", label="训练 RMSE")
        axes[2].set_xlabel("交替扫描次数")
        axes[2].set_ylabel("RMSE")
        axes[2].set_title("(c) 非凸 ALS：RMSE 随扫描变化")
        axes[2].legend(frameon=False)

    for ax in axes:
        ax.margins(x=0.02)
    fig.tight_layout()
    save(fig, "fig_convergence")


def fig_hyper():
    conv = load("convex_f0*")
    als = load("als_f0*")
    if not conv and not als:
        print("skip hyper: no runs")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))

    if conv:
        conv = sorted([d for d in conv if "history" in d],
                      key=lambda d: d.get("alpha", 0))
        cols = [C["conv"], C["purple"], "#56B4E9"]
        for i, d in enumerate(conv):
            h = d["history"]
            xs = [r["iter"] for r in h]
            ys = [r.get("test_rmse", np.nan) for r in h]
            axes[0].plot(xs, ys, lw=1.4, color=cols[i % 3],
                         label=rf"$\lambda/\lambda_{{\max}}={d['alpha']:g}$, "
                               rf"$r_{{\max}}={d['rank']}$")
        axes[0].set_xlabel("迭代次数")
        axes[0].set_ylabel("测试 RMSE")
        axes[0].set_title("(a) 凸方法：不同正则强度")
        axes[0].legend(frameon=False, fontsize=7)

    if als:
        als = [d for d in als if d.get("init", "spectral") == "spectral"]
        ranks = sorted({d["rank"] for d in als})
        alphas = sorted({d["alpha"] for d in als})
        for i, al in enumerate(alphas):
            sub = sorted([d for d in als if d["alpha"] == al], key=lambda d: d["rank"])
            col = [C["als"], "#E69F00", "#56B4E9", C["purple"]][i % 4]
            axes[1].plot([d["rank"] for d in sub], [d["test_rmse"] for d in sub],
                         "o-", color=col, lw=1.3, ms=4,
                         label=rf"$\alpha={al:g}$")
        axes[1].set_xlim(18, 42)
        axes[1].set_xticks([20, 30, 40])
        axes[1].set_xlabel("秩 $r$")
        axes[1].set_ylabel("测试 RMSE")
        axes[1].set_title("(b) 非凸 ALS：秩与正则")
        axes[1].legend(frameon=False, ncol=1)

    fig.tight_layout()
    save(fig, "fig_hyper")


def fig_cv():
    series = []
    bias = [d for d in load("bias*")]
    if bias:
        series.append(("偏置基线 $\\mu+b_u+b_i$", C["bias"]))
    conv = [d for d in load("convex_f*") if d["fold"] > 0 or True]
    # 只取 5 折齐全的配置
    def best_cv(runs, key):
        df = {}
        for d in runs:
            df.setdefault(key(d), []).append(d)
        full = {k: v for k, v in df.items() if len({x["fold"] for x in v}) == 5}
        if not full:
            return None
        return min(full.values(), key=lambda v: np.mean([x["test_rmse"] for x in v]))

    bs = best_cv([d for d in load("scaledgd_f*")],
                 lambda d: (d["rank"], d.get("eta"), d.get("lam", 0),
                            d.get("init_scale"), d.get("proj_radius"),
                            d.get("max_iter")))
    data = [("bias", bias)] if bias else []
    bc = best_cv([d for d in load("convex_f*")], lambda d: d["alpha"])
    ba = best_cv([d for d in load("als_f*")], lambda d: (d["rank"], d["alpha"]))
    if bc:
        data.append(("凸（核范数 Soft-Impute）", bc))
    if ba:
        data.append(("非凸（ALS）", ba))
    if bs:
        data.append(("非凸（ScaledGD）", bs))
    if not data:
        print("skip cv: no complete 5-fold set")
        return

    labels, means, stds = [], [], []
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    palette = {"bias": C["bias"], "凸（核范数 Soft-Impute）": C["conv"],
               "非凸（ALS）": C["als"], "非凸（ScaledGD）": C["scaled"]}
    colors = [palette.get(name, C["grey"]) for name, _ in data]
    for i, (name, runs) in enumerate(data):
        runs = sorted(runs, key=lambda d: d["fold"])
        rm = [d["test_rmse"] for d in runs]
        labels.append(name)
        means.append(np.mean(rm))
        stds.append(np.std(rm, ddof=1))
        xs = np.arange(len(rm)) + i * 0.0
        ax.plot(np.arange(len(rm)), rm, "o-", color=colors[i], ms=4, lw=1.3,
                label=f"{name}")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.axhline(m, color=colors[i], ls=":", lw=0.9, alpha=0.8)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels([f"折 {k+1}" for k in range(5)])
    ax.set_xlabel("交叉验证折")
    ax.set_ylabel("测试 RMSE")
    ax.set_title("5 折交叉验证 RMSE（虚线为均值）")
    ax.margins(y=0.12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, fontsize=7.5, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig_cv")

    import csv
    with open(ROOT / "results" / "cv_summary.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "fold1", "fold2", "fold3", "fold4", "fold5",
                    "mean", "std"])
        for (name, runs), m, s in zip(data, means, stds):
            rm = [d["test_rmse"] for d in sorted(runs, key=lambda d: d["fold"])]
            w.writerow([name] + [f"{v:.4f}" for v in rm] + [f"{m:.4f}", f"{s:.4f}"])


def fig_spectrum():
    conv = [d for d in load("convex_f0*")]
    als = [d for d in load("als_f0*")]
    if not conv:
        print("skip spectrum")
        return
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    c = sorted(conv, key=lambda d: d["alpha"])
    for d in c:
        ax.plot(np.arange(1, len(d["spectrum"]) + 1), d["spectrum"],
                lw=1.2, label=rf"凸 $\lambda/\lambda_{{\max}}={d['alpha']:g}$")
    if als:
        a = als[0]
        ax.plot(np.arange(1, len(a["spectrum"]) + 1), a["spectrum"],
                lw=1.2, ls="--", color=C["als"], label="非凸 ALS")
    ax.set_yscale("log")
    ax.set_xlabel("奇异值序号 $i$")
    ax.set_ylabel(r"$\sigma_i(\hat X)$")
    ax.set_title("解矩阵的奇异值谱")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_spectrum")


def fig_scaledgd():
    """第 1 折：预条件化消融（同初始化、同正则），按迭代与按时间比较。"""
    sg = [d for d in load("scaledgd_f0*") if d.get("eta") == 0.008
          and d.get("proj_radius") == 1.05]
    gd = [d for d in load("gd_f0*") if d.get("proj_radius") == 1.05]
    als = [d for d in load("als_f0*") if d.get("rank") == 20
           and abs(d.get("alpha", 0) - 0.1) < 1e-9
           and d.get("init", "spectral") == "spectral"]
    if not sg:
        print("skip scaledgd: no runs")
        return
    s = max(sg, key=lambda d: len(d["history"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))

    def curve(d, key_x, key_y):
        return ([h[key_x] for h in d["history"]],
                [h.get(key_y, np.nan) for h in d["history"]])

    x, y = curve(s, "iter", "test_rmse")
    axes[0].plot(x, y, color=C["scaled"], lw=1.5, label="ScaledGD（预条件）")
    if gd:
        g = max(gd, key=lambda d: len(d["history"]))
        x, y = curve(g, "iter", "test_rmse")
        axes[0].plot(x, y, color=C["gd"], lw=1.5, ls="--", label="GD（无预条件）")
    axes[0].set_xlabel("迭代次数 $t$")
    axes[0].set_ylabel("测试 RMSE")
    axes[0].set_title("(a) 同一谱初始化下的收敛轨迹")
    axes[0].legend(frameon=False)

    x, y = curve(s, "time_s", "test_rmse")
    axes[1].plot(x, y, color=C["scaled"], lw=1.5, label="ScaledGD")
    if gd:
        x, y = curve(g, "time_s", "test_rmse")
        axes[1].plot(x, y, color=C["gd"], lw=1.5, ls="--", label="GD")
    if als:
        a = als[0]
        axes[1].plot([h["time_s"] for h in a["history"]],
                     [h.get("test_rmse", np.nan) for h in a["history"]],
                     color=C["als"], lw=1.2, label="ALS（参照）")
    axes[1].set_xlabel("累计训练时间 (s)")
    axes[1].set_ylabel("测试 RMSE")
    axes[1].set_title("(b) 精度-时间轨迹")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.margins(x=0.02)
    fig.tight_layout()
    save(fig, "fig_scaledgd")


def fig_illcond():
    """合成实验：ScaledGD 的收敛率与条件数 κ 无关，GD 随 κ 显著变慢。"""
    p = ROOT / "results" / "illcond.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    by = {(r["kappa"], r["method"]): r for r in d["runs"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    kmax = max(d["kappas"])
    for k in (1, kmax):
        for method, col, ls in (("scaledgd", C["scaled"], "-" if k == 1 else "-."),
                                ("gd", C["gd"], "--" if k == 1 else ":")):
            axes[0].semilogy(np.arange(1, d["T"] + 1), by[(k, method)]["curve"],
                             color=col, ls=ls, lw=1.3,
                             label=f"{'ScaledGD' if method == 'scaledgd' else 'GD'}, $\\kappa={k}$")
    axes[0].axhline(d["target"], color=C["grey"], lw=0.8, ls=":")
    axes[0].set_xlabel("迭代次数 $t$")
    axes[0].set_ylabel(r"$\|X_t-X_\star\|_F/\|X_\star\|_F$")
    axes[0].set_title("(a) 相对重构误差随迭代变化")
    axes[0].legend(frameon=False, fontsize=7)

    ks = np.array(d["kappas"])
    es = np.array([by[(k, "scaledgd")]["final_rel_err"] for k in ks])
    eg = np.array([by[(k, "gd")]["final_rel_err"] for k in ks])
    axes[1].plot(ks, es, "o-", color=C["scaled"], lw=1.4, ms=5,
                label="ScaledGD")
    axes[1].plot(ks, eg, "s--", color=C["gd"], lw=1.4, ms=5, label="GD")
    axes[1].set_yscale("log")
    axes[1].set_xscale("log")
    axes[1].set_xticks(ks)
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].set_xlabel("条件数 $\\kappa$")
    axes[1].set_ylabel(f"$t={d['T']}$ 时的相对误差")
    axes[1].set_title("(b) 固定迭代预算下的最终误差")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_illcond")


def fig_time():
    conv = load("convex_f0*")
    als = load("als_f0*")
    items = [(d, C["conv"], "凸") for d in conv] + [(d, C["als"], "非凸") for d in als]
    sg = [d for d in load("scaledgd_f0*") if d["test_rmse"] < 1.0]
    gd = [d for d in load("gd_f0*") if d["test_rmse"] < 1.0]
    items += [(d, C["scaled"], "ScaledGD") for d in sg]
    items += [(d, C["gd"], "GD") for d in gd]
    if not items:
        print("skip time")
        return
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    seen = set()
    for d, col, lab in items:
        label = None if lab in seen else lab
        seen.add(lab)
        ax.scatter(d["time_s"] / 60, d["test_rmse"], s=22, color=col,
                   alpha=0.8, edgecolor="white", lw=0.6, label=label)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.legend(frameon=False, loc="lower right", title="方法", title_fontsize=7.5)
    ax.set_xlabel("单折训练时间（分钟）")
    ax.set_ylabel("测试 RMSE")
    ax.set_title("精度-时间权衡（折 0）")
    fig.tight_layout()
    save(fig, "fig_time")


if __name__ == "__main__":
    fig_convergence()
    fig_hyper()
    fig_cv()
    fig_time()
    fig_spectrum()
    fig_scaledgd()
    fig_illcond()
