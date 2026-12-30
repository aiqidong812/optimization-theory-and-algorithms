"""Soft-Impute 收敛诊断（只读调用现有 mc.models.SoftImpute，不修改算法本身）。

问题：正式实验里凸方法固定 alpha=0.1、r_max=80、最多 25 次迭代，报告的是
0.8223（fold 0 为 0.8219），但目标函数在第 25 次迭代仍在下降、有效秩始终等于
上限 80。本脚本在 fold 0 上用完全相同的超参数从零重跑、把迭代预算延长到 50 次
（tol=0 禁止提前停机），记录逐迭代目标 / 秩 / 训练 RMSE / 测试 RMSE / 耗时，
用于回答：
  1) 前 25 次迭代是否复现已有的 0.8219（可复现性）；
  2) 继续迭代 25 -> 50 测试 RMSE 还能下降多少（迭代预算截断的代价）；
  3) 有效秩是否仍然顶格 80（秩上限截断是否仍在起作用）；
  4) 目标函数每步的相对降幅是否衰减到停机阈值 1e-4 附近。

输出: results/exploratory/diag_softimpute_f0_a0.1_rmax80_T50.json

用法: python -m scripts.diag_softimpute [--max-iter 50]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mc.data import ROOT, fold_split, load_ratings, make_folds, save_json
from mc.models import SoftImpute, mae, rmse

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "exploratory"


def existing_f0_convex() -> dict:
    """正式实验里 fold 0 凸方法的记录（用于取同一 lam / mu 并作对照）。"""
    cands = sorted(RUNS.glob("convex_f0_rank80_*alpha0.1.json"))
    if not cands:
        raise SystemExit("未找到正式凸方法 fold 0 记录")
    return json.loads(cands[0].read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-iter", type=int, default=50)
    ap.add_argument("--rank", type=int, default=80)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    ref = existing_f0_convex()
    lam = float(ref["lam"])
    print(f"参考正式记录: lam={lam:.6f} (alpha={ref['alpha']}), 迭代 {len(ref['history'])} 次, "
          f"test_rmse={ref['test_rmse']:.5f}", flush=True)

    data = load_ratings()
    folds = make_folds(len(data["vals"]), 5, 2026)
    A, (tr, tc, tv) = fold_split(data, folds, args.fold)
    mu = float(A.data.mean())
    A_fit = A.copy()
    A_fit.data = (A.data - mu).astype(np.float32)
    test_fit = (tr, tc, (tv - mu).astype(np.float32))
    clip = (0.5 - mu, 5.0 - mu)
    print(f"fold {args.fold}: train nnz={A.nnz}, test n={len(tv)}, mu={mu:.6f}", flush=True)

    model = SoftImpute(lam=lam, rank=args.rank, max_iter=args.max_iter,
                       tol=0.0, p=10, q=2, seed=0, test=test_fit, clip=clip,
                       log_every=1, verbose=True, accel=True)
    model.fit(A_fit)

    pred = model.predict(tr, tc) + mu
    pred_un = model.predict(tr, tc, clip=False) + mu
    h = model.history
    out = {
        "method": "convex_diag", "fold": args.fold, "alpha": float(ref["alpha"]),
        "rank": args.rank, "max_iter": args.max_iter, "lam": lam, "mu": mu,
        "tol": 0.0, "eff_rank": int(len(model.d)),
        "test_rmse": rmse(pred, tv), "test_mae": mae(pred, tv),
        "test_rmse_unclipped": rmse(pred_un, tv),
        "train_rmse": h[-1]["train_rmse"],
        "time_s": float(model.time), "history": h,
        "spectrum": np.asarray(model.d, dtype=float).tolist(),
        "ref_run": "convex_f0_rank80_lam81.5668_alpha0.1.json",
        "ref_iter25_test_rmse": float(ref["history"][24]["test_rmse"]),
        "ref_time_s": float(ref["time_s"]),
    }
    path = OUT / f"diag_softimpute_f0_a{ref['alpha']:g}_rmax{args.rank}_T{args.max_iter}.json"
    save_json(out, path)
    print(f"[done] {path} test_rmse={out['test_rmse']:.5f} time={out['time_s']:.0f}s", flush=True)
    print(f"iter25 reproduced: {h[24]['test_rmse']:.5f} vs ref {ref['history'][24]['test_rmse']:.5f}",
          flush=True)


if __name__ == "__main__":
    main()
