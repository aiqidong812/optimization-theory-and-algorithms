"""实验驱动：5 折交叉验证，每个 (方法, 折, 超参) 存一个 JSON（可断点续跑）。

统一建模约定（所有方法完全相同）：
    A ≈ μ + L,   L 低秩
即先把观测评分减去训练集全局均值 μ，再对残差矩阵做低秩填充，预测时加回 μ。
这样核范数不再被量级约 2×10^5 的均值项主导，凸问题的 λ 才有可解释的尺度。

用法：
    python -m scripts.study --plan tune_convex
    python -m scripts.study --cfg-file cfg_cv.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mc.data import ROOT, fold_split, load_ratings, make_folds, pattern
from mc.models import ALS, BiasBaseline, ScaledGD, SoftImpute, lambda_max, mae, rmse

RUNS = ROOT / "results" / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
_CACHE = {}


def get_data():
    if "data" not in _CACHE:
        _CACHE["data"] = load_ratings()
        _CACHE["folds"] = make_folds(len(_CACHE["data"]["vals"]), 5, 2026)
    return _CACHE["data"], _CACHE["folds"]


def get_fold(k):
    key = f"fold{k}"
    if key not in _CACHE:
        data, folds = get_data()
        A, test = fold_split(data, folds, k)
        _CACHE[key] = (A, test, pattern(A))
    return _CACHE[key]


def tag_of(d: dict) -> str:
    parts = [d["method"], f"f{d['fold']}"]
    for key in ("rank", "lam", "alpha", "eta", "init", "init_scale", "proj_radius"):
        if key in d:
            val = d[key]
            parts.append(f"{key}{val:g}" if isinstance(val, float) else f"{key}{val}")
    return "_".join(parts)


def spectrum_of(model, method, k=80):
    if method == "convex":
        return np.asarray(model.d[:k], dtype=float).tolist()
    # 因子分解类方法（ALS / ScaledGD / GD）：U V^T 的奇异值 = svd(Ru Rv^T)
    try:
        Qu, Ru = np.linalg.qr(model.U.astype(np.float64))
        Qv, Rv = np.linalg.qr(model.V.astype(np.float64))
        s = np.linalg.svd(Ru @ Rv.T, compute_uv=False)
        return s[:k].tolist()
    except np.linalg.LinAlgError:
        return []


def run_one(cfg: dict) -> dict:
    method, fold = cfg["method"], cfg["fold"]
    if cfg.get("lam") is None and "alpha" in cfg:
        if method == "convex":
            cfg["lam"] = cfg["alpha"] * lam_max_centered()
        elif method == "als":
            cfg["lam"] = cfg["alpha"] * 115.0
    path = RUNS / (tag_of(cfg) + ".json")
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if "test_rmse" in old:
                print(f"[skip] {path.name} RMSE={old['test_rmse']:.4f}", flush=True)
                return old
        except Exception:
            pass

    A, test, P = get_fold(fold)
    center = cfg.get("center", method in ("convex", "als", "scaledgd", "gd"))
    mu = float(A.data.mean()) if center else 0.0
    if center:
        A_fit = A.copy()
        A_fit.data = (A.data - mu).astype(np.float32)
        tr, tc, tv = test
        test_fit = (tr, tc, (tv - mu).astype(np.float32))
        clip = (0.5 - mu, 5.0 - mu)
    else:
        A_fit, test_fit, clip = A, test, (0.5, 5.0)

    print(f"[run ] {path.name}  mu={mu:.4f}", flush=True)
    t0 = time.time()

    if method == "convex":
        model = SoftImpute(lam=cfg["lam"], rank=cfg["rank"],
                           max_iter=cfg.get("max_iter", 60),
                           tol=cfg.get("tol", 1e-4), test=test_fit,
                           clip=clip, accel=cfg.get("accel", True),
                           verbose=True)
        model.fit(A_fit)
        extra = {"eff_rank": int(len(model.d)),
                 "nuclear_norm": float(model.d.sum())}
    elif method == "als":
        model = ALS(rank=cfg["rank"], lam=cfg["lam"],
                    max_sweeps=cfg.get("max_sweeps", 30),
                    init=cfg.get("init", "spectral"), seed=cfg.get("seed", 0),
                    test=test_fit, clip=clip, verbose=True)
        model.fit(A_fit, P=P, AT=A_fit.T.tocsr(), PT=P.T.tocsr())
        extra = {"n_sweeps": int(model.n_sweeps)}
    elif method in ("scaledgd", "gd"):
        model = ScaledGD(rank=cfg["rank"], eta=cfg["eta"],
                         lam=cfg.get("lam", 0.0),
                         max_iter=cfg.get("max_iter", 60),
                         tol=cfg.get("tol", 1e-6),
                         init=cfg.get("init", "spectral"),
                         init_scale=cfg.get("init_scale", 1.0),
                         precond=(method == "scaledgd"),
                         proj_radius=cfg.get("proj_radius"),
                         seed=cfg.get("seed", 0),
                         test=test_fit, clip=clip, verbose=True)
        model.fit(A_fit)
        extra = {"n_iter": int(model.n_iter), "p": model.p,
                 "s1_hat": model.s1_hat,
                 "init_train_rmse": float(model.init_train_rmse)}
    elif method == "bias":
        model = BiasBaseline(test=test)
        model.fit(A)
        extra = {}
    else:
        raise ValueError(method)

    tr, tc, tv = test
    pred = model.predict(tr, tc) + mu
    pred_un = model.predict(tr, tc, clip=False) + mu
    out = dict(cfg)
    out.update(extra)
    out.update({
        "mu": mu,
        "test_rmse": rmse(pred, tv),
        "test_mae": mae(pred, tv),
        "test_rmse_unclipped": rmse(pred_un, tv),
        "train_rmse": model.history[-1]["train_rmse"],
        "time_s": time.time() - t0,
        "history": model.history,
        "spectrum": spectrum_of(model, method) if method != "bias" else [],
        "n_test": int(len(tv)),
    })
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {path.name} RMSE={out['test_rmse']:.4f} "
          f"({out['time_s']:.0f}s)", flush=True)
    return out


def lam_max_centered():
    if "lmaxc" not in _CACHE:
        A, _, _ = get_fold(0)
        Ac = A.copy()
        Ac.data = (A.data - A.data.mean()).astype(np.float32)
        _CACHE["lmaxc"] = lambda_max(Ac)
    return _CACHE["lmaxc"]


def build_plan(name: str, folds):
    if name == "tune_convex":
        lm = lam_max_centered()
        print(f"centered lambda_max = {lm:.2f}", flush=True)
        return [dict(method="convex", fold=0, lam=a * lm, rank=120, max_iter=40,
                     alpha=a, tol=1e-4)
                for a in (0.005, 0.01, 0.02, 0.05)]
    if name == "tune_als":
        return [dict(method="als", fold=0, rank=r, lam=a * 115.0, alpha=a,
                     max_sweeps=20)
                for r in (10, 20, 40) for a in (0.02, 0.05, 0.1)]
    if name == "tune_scaledgd":
        return [dict(method="scaledgd", fold=0, rank=20, eta=e, lam=3000.0,
                     init_scale=0.066, proj_radius=1.05, max_iter=40)
                for e in (0.001, 0.003, 0.005, 0.008)]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--cfg", type=str, default=None, help="单条 JSON 配置")
    ap.add_argument("--cfg-file", type=str, default=None, help="JSON 配置文件")
    args = ap.parse_args()

    if args.cfg_file:
        payload = json.loads(Path(args.cfg_file).read_text(encoding="utf-8"))
        plan = payload if isinstance(payload, list) else [payload]
    elif args.cfg:
        plan = [json.loads(args.cfg)]
    elif args.plan:
        plan = build_plan(args.plan, args.folds if args.folds is not None else [0])
    else:
        raise SystemExit("需要 --plan / --cfg / --cfg-file")

    for cfg in plan:
        run_one(cfg)


if __name__ == "__main__":
    main()
