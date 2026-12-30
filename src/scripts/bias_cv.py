"""偏置 + ALS 跨折确认实验（fold 1–4 为确认折；fold 0 为探索折，沿用已有探索记录）。

比较（相同训练/测试划分、相同评价口径 RMSE 截断到 [0.5,5]）：
  1. 原始 ALS（r=20, α=0.1, λ_r=11.5, 20 sweeps）——只读复用 results/runs/ 正式记录；
  2. BiasRidge(λ_b=3, 15 次交替)；
  3. BiasALS(λ_b=3, r=20, λ_r=11.5, 20 sweeps)；
  4. BiasALS(λ_b=10)；
  5. BiasALS(λ_b=30)。

新结果只写 results/exploratory/，不覆盖正式结果、不改正式算法与论文。
fold 0 的 BiasRidge(λ_b=3) 与 BiasALS(λ_b=3/10/30) 已有探索 JSON，脚本只跑 fold 1–4；
正式 ALS 的 5 折记录直接读 results/runs/ 作参照。

用法: python -m scripts.bias_cv [--folds 1 2 3 4] [--lamb-grid 3 10 30]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mc.bias_lowrank import BiasALS, BiasRidge
from mc.data import (ROOT, fold_split, load_ratings, make_folds, pattern,
                     save_json)
from mc.linalg import csr_rows
from mc.models import mae, rmse

OUT = ROOT / "results" / "exploratory"
OUT.mkdir(parents=True, exist_ok=True)
CFG_PATH = OUT / "cfg_bias_cv.json"

RANK, ALPHA, LAM_R = 20, 0.1, 11.5
MAX_SWEEPS, TOL, SEED = 20, 1e-5, 0
BIAS_ITER = 15
CLIP = (0.5, 5.0)
FOLD_SEED, K = 2026, 5


def write_config(folds, lamb_grid):
    cfg = {
        "purpose": "bias + ALS cross-fold confirmation experiment (fold 1-4 confirm; fold 0 exploratory)",
        "confirm_folds": list(folds),
        "exploratory_fold": 0,
        "fold_split": {"seed": FOLD_SEED, "k": K, "source": "mc.data.make_folds / fold_split"},
        "als_reference": {
            "source": "results/runs/als_f{fold}_rank20_lam11.5_alpha0.1.json",
            "rank": RANK, "alpha": ALPHA, "lam_r": LAM_R, "max_sweeps": MAX_SWEEPS,
        },
        "bias_ridge": {"lam_b": 3.0, "n_iter": BIAS_ITER},
        "bias_als": {
            "rank": RANK, "alpha": ALPHA, "lam_r": LAM_R, "lam_b": list(lamb_grid),
            "max_sweeps": MAX_SWEEPS, "tol": TOL, "seed": SEED,
            "bias_warmup": 10, "init": "residual-spectral",
            "early_stop": "|obj_prev-obj| <= tol*|obj_prev|",
        },
        "evaluation": {"clip": list(CLIP), "metric": "RMSE", "test": "fold_split test fold"},
        "outputs": "results/exploratory/{bias,biasals}_f{fold}_*.json",
        "command": "python -m scripts.bias_cv --folds 1 2 3 4 --lamb-grid 3 10 30",
    }
    save_json(cfg, CFG_PATH)
    print(f"[cfg] wrote {CFG_PATH}", flush=True)


def run_bias_fold(A, test, fold, lam_b=3.0):
    path = OUT / f"bias_f{fold}_lamb{lam_b:g}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if "test_rmse" in old:
            print(f"[skip] {path.name} test={old['test_rmse']:.5f}", flush=True)
            return old
    tr, tc, tv = test
    model = BiasRidge(lam_b=lam_b, n_iter=BIAS_ITER, test=test, clip=CLIP)
    model.fit(A)
    pred = model.predict(tr, tc)
    pred_un = model.predict(tr, tc, clip=False)
    rows, cols = csr_rows(A), A.indices
    vals = A.data.astype(np.float64)
    resid = vals - (model.mu + model.bu[rows] + model.bi[cols])
    obj_final = float(np.sum(resid ** 2)) + lam_b * float(model.bu @ model.bu + model.bi @ model.bi)
    obj_init = float(np.sum((vals - model.mu) ** 2))
    out = {
        "method": "bias_ridge", "fold": fold, "lam_b": lam_b, "n_iter": BIAS_ITER,
        "early_stopped": False, "stop_rule": f"固定 {BIAS_ITER} 次交替，无提前停机",
        "obj_initial": obj_init, "obj_final": obj_final,
        "obj_rel_change": (obj_final - obj_init) / obj_init,
        "mu": model.mu, "test_rmse": rmse(pred, tv), "test_mae": mae(pred, tv),
        "test_rmse_unclipped": rmse(pred_un, tv),
        "train_rmse": model.history[-1]["train_rmse"], "time_s": model.time,
        "bias_norm": float(np.sqrt(model.bu @ model.bu + model.bi @ model.bi)),
        "history": model.history, "n_train": int(A.nnz), "n_test": int(len(tv)),
        "global_mean_test_rmse": rmse(np.full(len(tv), model.mu, np.float32), tv),
        "fold_seed": FOLD_SEED,
    }
    save_json(out, path)
    print(f"[bias] fold={fold} lam_b={lam_b:g}: test={out['test_rmse']:.5f} "
          f"(unclipped {out['test_rmse_unclipped']:.5f}) train={out['train_rmse']:.4f} "
          f"time={out['time_s']:.0f}s", flush=True)
    return out


def run_biasals_fold(A, test, P, fold, lam_b, max_sweeps=MAX_SWEEPS, tol=TOL):
    path = OUT / f"biasals_f{fold}_rank{RANK}_lamr{LAM_R:g}_lamb{lam_b:g}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if "test_rmse" in old:
            print(f"[skip] {path.name} test={old['test_rmse']:.5f}", flush=True)
            return old
    tr, tc, tv = test
    model = BiasALS(rank=RANK, lam_r=LAM_R, lam_b=lam_b, max_sweeps=max_sweeps,
                    tol=tol, seed=SEED, test=test, clip=CLIP, verbose=True)
    model.fit(A, P=P, PT=P.T.tocsr())
    pred = model.predict(tr, tc)
    pred_un = model.predict(tr, tc, clip=False)
    h = model.history
    out = {
        "method": "bias_als", "fold": fold, "rank": RANK, "alpha": ALPHA,
        "lam_r": LAM_R, "lam_b": lam_b, "max_sweeps": max_sweeps, "tol": tol,
        "seed": SEED, "n_sweeps": int(model.n_sweeps),
        "early_stopped": bool(model.n_sweeps < max_sweeps),
        "stop_rule": f"相对目标降幅 <= {tol} 提前停机，否则跑满 {max_sweeps} 轮",
        "obj_initial": h[0]["obj"], "obj_final": h[-1]["obj"],
        "obj_rel_change": (h[-1]["obj"] - h[0]["obj"]) / h[0]["obj"],
        "mu": model.mu, "test_rmse": rmse(pred, tv), "test_mae": mae(pred, tv),
        "test_rmse_unclipped": rmse(pred_un, tv),
        "train_rmse": h[-1]["train_rmse"], "time_s": model.time,
        "bias_norm": h[-1]["bias_norm"], "history": h,
        "n_train": int(A.nnz), "n_test": int(len(tv)),
        "global_mean_test_rmse": rmse(np.full(len(tv), model.mu, np.float32), tv),
        "fold_seed": FOLD_SEED,
    }
    save_json(out, path)
    print(f"[biasals] fold={fold} lam_b={lam_b:g}: test={out['test_rmse']:.5f} "
          f"(unclipped {out['test_rmse_unclipped']:.5f}) train={out['train_rmse']:.4f} "
          f"sweeps={out['n_sweeps']} early_stop={out['early_stopped']} "
          f"time={out['time_s']:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--lamb-grid", nargs="*", type=float, default=[3.0, 10.0, 30.0])
    args = ap.parse_args()

    write_config(args.folds, args.lamb_grid)
    data = load_ratings()
    folds = make_folds(len(data["vals"]), K, FOLD_SEED)
    for k in args.folds:
        A, (tr, tc, tv) = fold_split(data, folds, k)
        P = pattern(A)
        print(f"\n=== fold {k}: train nnz={A.nnz}, test n={len(tv)}, "
              f"mu={float(A.data.mean()):.6f} ===", flush=True)
        run_bias_fold(A, (tr, tc, tv), k, lam_b=3.0)
        for lam_b in args.lamb_grid:
            run_biasals_fold(A, (tr, tc, tv), P, k, lam_b)
    print("\n[done] all requested folds finished", flush=True)


if __name__ == "__main__":
    main()
