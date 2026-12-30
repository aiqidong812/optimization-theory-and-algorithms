"""汇总偏置模型探索实验结果（results/exploratory/）为一份 Markdown 摘要。

只读 results/exploratory 与正式 results/runs（参考数值），写入
results/exploratory/SUMMARY.md。不修改任何正式产物。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mc.data import ROOT

RUNS = ROOT / "results" / "runs"
EXPL = ROOT / "results" / "exploratory"


def load(fp):
    return json.loads(Path(fp).read_text(encoding="utf-8"))


def main():
    lines = ["# 偏置模型探索实验摘要（fold 0）", ""]
    lines += ["本文件由 `src/scripts/bias_summary.py` 自动生成，数据全部来自",
              "`results/exploratory/*.json`；正式实验的数字只作参考对照，未改动。", ""]

    refs = {}
    for k, fn in [("偏置基线 (λ_b=10)", "bias_f0.json"),
                  ("ALS (r=20, α=0.1)", "als_f0_rank20_lam11.5_alpha0.1.json"),
                  ("凸 Soft-Impute (α=0.1, r_max=80, T=25)",
                   "convex_f0_rank80_lam81.5668_alpha0.1.json")]:
        p = RUNS / fn
        if p.exists():
            refs[k] = load(p)["test_rmse"]
    if refs:
        lines += ["## 正式记录（fold 0）", "", "| 方法 | 测试 RMSE |", "|---|---|"]
        for k, v in refs.items():
            lines.append(f"| {k} | {v:.4f} |")
        lines.append("")

    # 偏置基线网格
    bias_files = sorted(EXPL.glob("bias_f0_lamb*.json"),
                        key=lambda p: load(p)["lam_b"])
    if bias_files:
        lines += ["## 阶段 bias：偏置基线 λ_b 网格（n_iter=15）", "",
                  "| λ_b | 测试 RMSE（截断） | 不截断 | 训练 RMSE | 时间(s) |",
                  "|---|---|---|---|---|"]
        rows = [load(p) for p in bias_files]
        for d in sorted(rows, key=lambda d: d["lam_b"]):
            lines.append(f"| {d['lam_b']:g} | {d['test_rmse']:.4f} | "
                         f"{d['test_rmse_unclipped']:.4f} | {d['train_rmse']:.4f} | "
                         f"{d['time_s']:.0f} |")
        best = min(rows, key=lambda d: d["test_rmse"])
        lines += ["", f"网格最优：λ_b={best['lam_b']:g}，测试 RMSE="
                      f"{best['test_rmse']:.4f}（正式基线 λ_b=10 为 "
                      f"{[d for d in rows if d['lam_b']==10][0]['test_rmse']:.4f}）。", ""]

    # 偏置 + ALS
    als_files = sorted(EXPL.glob("biasals_f0_*.json"))
    if als_files:
        lines += ["## 阶段 biasals：偏置 + ALS（r=20，λ_r=α·115，≤20 轮 sweep）", "",
                  "| α | λ_r | λ_b | sweep 数 | 训练 RMSE | 测试 RMSE | 不截断 | 时间(s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in sorted(als_files, key=lambda p: (load(p)["lam_r"], load(p)["lam_b"])):
            d = load(p)
            lines.append(f"| {d['alpha']:g} | {d['lam_r']:g} | {d['lam_b']:g} | "
                         f"{d['n_sweeps']} | {d['train_rmse']:.4f} | "
                         f"{d['test_rmse']:.4f} | {d['test_rmse_unclipped']:.4f} | "
                         f"{d['time_s']:.0f} |")
        lines.append("")

    # Soft-Impute 收敛诊断
    diag = sorted(EXPL.glob("diag_softimpute_*.json"))
    if diag:
        for p in diag:
            d = load(p)
            h = d["history"]
            lines += [f"## Soft-Impute 收敛诊断（{p.name}）", "",
                      f"配置：α={d['alpha']:g}，λ={d['lam']:.4f}，r_max={d['rank']}，"
                      f"T={d['max_iter']}，tol={d['tol']}。", "",
                      "| 迭代 | 目标函数 | 相对降幅 | 有效秩 | 训练 RMSE | 测试 RMSE | 累计时间(s) |",
                      "|---|---|---|---|---|---|---|"]
            for r in h:
                i = r["iter"]
                rel = "" if i == 1 else f"{(h[i-2]['obj'] - r['obj']) / h[i-2]['obj']:.2e}"
                if i <= 25 or i % 5 == 0 or i == len(h):
                    lines.append(f"| {i} | {r['obj']:.6e} | {rel} | {r['rank']} | "
                                 f"{r['train_rmse']:.4f} | {r.get('test_rmse', float('nan')):.4f} | "
                                 f"{r['time_s']:.0f} |")
            lines += ["", f"最终（T={len(h)}）：训练 {d['train_rmse']:.4f}，"
                          f"测试 {d['test_rmse']:.5f}；参考正式 T=25 记录 "
                          f"{d['ref_iter25_test_rmse']:.5f}。", ""]

    out = EXPL / "SUMMARY.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)
    print("\n".join(lines[:80]))


if __name__ == "__main__":
    main()
