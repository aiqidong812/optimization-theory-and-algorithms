"""偏置模型小规模对照实验（只跑 fold 0；只写 results/exploratory/，不改正式结果与论文）。

阶段 bias（--stage bias）：
    μ + b_u + b_i 基线（BiasRidge），λ_b = λ_u = λ_i 在网格上扫描，
    其余设置与正式偏置基线一致（n_iter=15）。
阶段 biasals（--stage biasals）：
    偏置 + ALS（BiasALS），r=20、λ_r = α·115（与正式 ALS 相同口径），
    λ_b 取阶段 bias 的较优值并对照默认值；最多 20 轮 sweep。

参考（fold 0，正式记录）：
    bias_f0.json                              0.8573
    als_f0_rank20_lam11.5_alpha0.1.json       0.7914
    convex_f0_rank80_lam81.5668_alpha0.1.json 0.8219
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mc.bias_lowrank import BiasALS, BiasRidge
from mc.data import ROOT, fold_split, load_ratings, make_folds, pattern, save_json
from mc.models import mae, rmse

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "exploratory"
OUT.mkdir(parents=True, exist_ok=True)

REF_FILES = {
    "bias": "bias_f0.json",
    "als": "als_f0_rank20_lam11.5_alpha0.1.json",
    "convex": "convex_f0_rank80_lam81.5668_alpha0.1.json",
}


def ref_numbers():
    out = {}
    for k, fn in REF_FILES.items():
        p = RUNS / fn
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            out[k] = {"test_rmse": d["test_rmse"], "train_rmse": d.get("train_rmse")}
    return out


def get_fold0():
    data = load_ratings()
    folds = make_folds(len(data["vals"]), 5, 2026)
    A, (tr, tc, tv) = fold_split(data, folds, 0)
    return A, (tr, tc, tv), pattern(A)


def run_bias(A, test, lam_b):
    tr, tc, tv = test
    model = BiasRidge(lam_b=lam_b, n_iter=15, test=test, clip=(0.5, 5.0))
    model.fit(A)
    pred = model.predict(tr, tc)
    pred_un = model.predict(tr, tc, clip=False)
    out = {
        "method": "bias_ridge", "fold": 0, "lam_b": lam_b, "n_iter": model.history.__len__(),
        "mu": model.mu,
        "test_rmse": rmse(pred, tv), "test_mae": mae(pred, tv),
        "test_rmse_unclipped": rmse(pred_un, tv),
        "train_rmse": model.history[-1]["train_rmse"],
        "time_s": model.time,
        "history": model.history,
        "bias_norm": float(np.sqrt(model.bu @ model.bu + model.bi @ model.bi)),
    }
    save_json(out, OUT / f"bias_f0_lamb{lam_b:g}.json")
    print(f"[bias] lam_b={lam_b:g}: test={out['test_rmse']:.4f} "
          f"(unclipped {out['test_rmse_unclipped']:.4f}) train={out['train_rmse']:.4f} "
          f"time={out['time_s']:.0f}s", flush=True)
    return out


def run_biasals(A, test, P, rank, lam_r, lam_b, alpha, max_sweeps=20):
    tr, tc, tv = test
    PT = P.T.tocsr()
    model = BiasALS(rank=rank, lam_r=lam_r, lam_b=lam_b, max_sweeps=max_sweeps,
                    tol=1e-5, test=test, clip=(0.5, 5.0), verbose=True)
    model.fit(A, P=P, PT=PT)
    pred = model.predict(tr, tc)
    pred_un = model.predict(tr, tc, clip=False)
    out = {
        "method": "bias_als", "fold": 0, "rank": rank, "alpha": alpha,
        "lam_r": lam_r, "lam_b": lam_b, "max_sweeps": max_sweeps,
        "n_sweeps": int(model.n_sweeps), "mu": model.mu,
        "test_rmse": rmse(pred, tv), "test_mae": mae(pred, tv),
        "test_rmse_unclipped": rmse(pred_un, tv),
        "train_rmse": model.history[-1]["train_rmse"],
        "time_s": model.time, "history": model.history,
        "bias_norm": float(np.sqrt(model.bu @ model.bu + model.bi @ model.bi)),
    }
    tag = f"biasals_f0_rank{rank}_lamr{lam_r:g}_lamb{lam_b:g}"
    save_json(out, OUT / f"{tag}.json")
    print(f"[biasals] r={rank} lam_r={lam_r:g} (alpha={alpha:g}) lam_b={lam_b:g}: "
          f"test={out['test_rmse']:.4f} (unclipped {out['test_rmse_unclipped']:.4f}) "
          f"train={out['train_rmse']:.4f} sweeps={out['n_sweeps']} "
          f"time={out['time_s']:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["bias", "biasals", "all"], default="all")
    ap.add_argument("--lamb-grid", nargs="*", type=float,
                    default=[1.0, 3.0, 10.0, 30.0, 100.0])
    ap.add_argument("--biasals", nargs="*", default=None,
                    help="每项 alpha:lam_b，例如 0.1:10 0.05:10")
    ap.add_argument("--max-sweeps", type=int, default=20)
    args = ap.parse_args()

    A, test, P = get_fold0()
    ref = ref_numbers()
    print("参考 fold 0:", {k: round(v["test_rmse"], 4) for k, v in ref.items()}, flush=True)

    if args.stage in ("bias", "all"):
        print("== 阶段 bias：μ + b_u + b_i 基线 λ_b 网格 ==", flush=True)
        for lam_b in args.lamb_grid:
            run_bias(A, test, lam_b)

    if args.stage in ("biasals", "all"):
        print("== 阶段 biasals：偏置 + ALS 对照（r=20，λ_r = α·115）==", flush=True)
        specs = args.biasals
        if specs is None:
            # 默认对照：α=0.1（与正式 ALS 相同，λ_r=11.5），λ_b 取 10 与 30
            specs = ["0.1:10", "0.1:30"]
        for spec in specs:
            a_s, b_s = spec.split(":")
            alpha, lam_b = float(a_s), float(b_s)
            run_biasals(A, test, P, rank=20, lam_r=alpha * 115.0, lam_b=lam_b,
                        alpha=alpha, max_sweeps=args.max_sweeps)


if __name__ == "__main__":
    main()
