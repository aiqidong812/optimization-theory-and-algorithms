"""偏置模型（BiasRidge / BiasALS）的正确性校验。

检查项：
  [1] BiasRidge 单步偏置更新与稠密显式公式一致；
  [2] BiasALS 一轮 sweep（b_u → b_i → U → V）与稠密逐用户/逐物品最小二乘一致；
  [3] BiasALS 目标函数在 sweep 间单调不增；
  [4] 无噪声合成数据上，偏置 + 低秩模型的留出预测误差很小（能恢复）；
  [5] MovieLens fold 0、λ_b=10 时，BiasRidge 复现现有 BiasBaseline 的测试 RMSE；
  [6] MovieLens 上（若给了 --fold）BiasALS 单轮训练/测试评估接口与 predict 一致。

用法: python -m scripts.verify_bias [--skip-data]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import scipy.sparse as sp

from mc.bias_lowrank import BiasALS, BiasRidge
from mc.data import ROOT, fold_split, load_ratings, make_folds, pattern
from mc.linalg import csr_rows
from mc.models import BiasBaseline, rmse

PASS = True


def report(name, ok, detail=""):
    global PASS
    PASS = PASS and bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def make_synthetic(m=80, n=60, r=3, density=0.45, noise=0.0, seed=0,
                   mu=3.5, bscale=0.35):
    rng = np.random.default_rng(seed)
    bu = rng.normal(0, bscale, m)
    bi = rng.normal(0, bscale, n)
    U = rng.normal(0, 1.0 / np.sqrt(r), (m, r))
    V = rng.normal(0, 1.0 / np.sqrt(r), (n, r))
    full = mu + bu[:, None] + bi[None, :] + U @ V.T
    frac = 1.0 - density
    miss = rng.random((m, n)) < frac               # True = 留作测试
    vals = full + (noise * rng.normal(size=(m, n)) if noise > 0 else 0.0)
    rows, cols = np.nonzero(~miss)
    A = sp.csr_matrix((vals[rows, cols].astype(np.float32), (rows, cols)),
                      shape=(m, n))
    A.sum_duplicates()
    tr, tc = np.nonzero(miss)
    test = (tr.astype(np.int32), tc.astype(np.int32), vals[tr, tc].astype(np.float32))
    return A, test, dict(full=full, bu=bu, bi=bi, U=U, V=V, mu=mu)


def dense_sweep_reference(A, mu, bu, bi, U, V, lam_b, lam_r):
    """稠密显式参照：逐用户/逐物品最小二乘，不依赖任何稀疏技巧。"""
    m, n = A.shape
    Ad = np.zeros((m, n))
    M = np.zeros((m, n), bool)
    rows, cols = csr_rows(A), A.indices
    Ad[rows, cols] = A.data
    M[rows, cols] = True
    pred_lr = U @ V.T

    bu2 = np.array(bu, dtype=np.float64, copy=True)
    bi2 = np.array(bi, dtype=np.float64, copy=True)
    # b_u
    R = np.where(M, Ad - mu - bi2[None, :] - pred_lr, 0.0)
    bu2 = R.sum(axis=1) / (lam_b + M.sum(axis=1))
    # b_i
    R = np.where(M, Ad - mu - bu2[:, None] - pred_lr, 0.0)
    bi2 = R.sum(axis=0) / (lam_b + M.sum(axis=0))
    # U：逐用户显式最小二乘
    R = np.where(M, Ad - mu - bu2[:, None] - bi2[None, :], 0.0)
    U2 = np.zeros((m, U.shape[1]))
    for u in range(m):
        idx = M[u]
        Vu = V[idx]
        U2[u] = np.linalg.solve(Vu.T @ Vu + lam_r * np.eye(U.shape[1]),
                                Vu.T @ R[u, idx])
    # V：逐物品显式最小二乘
    V2 = np.zeros((n, V.shape[1]))
    for i in range(n):
        idx = M[:, i]
        Ui = U2[idx]
        V2[i] = np.linalg.solve(Ui.T @ Ui + lam_r * np.eye(V.shape[1]),
                                Ui.T @ R[idx, i])
    return bu2, bi2, U2, V2


def check_synthetic():
    A, test, truth = make_synthetic(m=80, n=60, r=3, density=0.45, noise=0.0, seed=1)
    m, n = A.shape
    rows, cols = csr_rows(A), A.indices
    vals = A.data.astype(np.float64)
    P = pattern(A)
    PT = P.T.tocsr()
    cnt_u = np.bincount(rows, minlength=m).astype(np.float64)
    cnt_i = np.bincount(cols, minlength=n).astype(np.float64)
    mu = float(vals.mean())

    # [1] BiasRidge 单步更新 vs 稠密显式
    rng = np.random.default_rng(3)
    bi_init = rng.normal(0, 0.2, n)
    lam_b = 7.0
    br = BiasRidge(lam_b=lam_b)
    bu1 = br._bias_block(vals - mu - bi_init[cols], rows, cnt_u, m)
    Ad = np.zeros((m, n)); M = np.zeros((m, n), bool)
    Ad[rows, cols] = vals; M[rows, cols] = True
    R = np.where(M, Ad - mu - bi_init[None, :], 0.0)
    bu_ref = R.sum(1) / (lam_b + M.sum(1))
    d1 = float(np.abs(bu1 - bu_ref).max())
    report("[1] BiasRidge 单步 b_u 更新 vs 稠密", d1 < 1e-10, f"max|Δ|={d1:.2e}")

    # [2] BiasALS 一轮 sweep vs 稠密参照（相同初值）
    rank, lam_r = 3, 5.0
    U0 = rng.normal(0, 0.4, (m, rank))
    V0 = rng.normal(0, 0.4, (n, rank))
    bu0 = rng.normal(0, 0.2, m)
    bi0 = rng.normal(0, 0.2, n)
    model = BiasALS(rank=rank, lam_r=lam_r, lam_b=lam_b)
    bu_f, bi_f, U_f, V_f = model._sweep(
        A, vals, rows, cols, P, PT, mu, bu0, bi0,
        U0.astype(np.float32), V0.astype(np.float32), cnt_u, cnt_i)
    bu_r, bi_r, U_r, V_r = dense_sweep_reference(A, mu, bu0, bi0,
                                                 U0.astype(np.float32).astype(np.float64),
                                                 V0.astype(np.float32).astype(np.float64),
                                                 lam_b, lam_r)
    d_bu = float(np.abs(bu_f - bu_r).max())
    d_bi = float(np.abs(bi_f - bi_r).max())
    d_U = float(np.abs(U_f.astype(np.float64) - U_r).max())
    d_V = float(np.abs(V_f.astype(np.float64) - V_r).max())
    ok = max(d_bu, d_bi, d_U, d_V) < 5e-5
    report("[2] BiasALS 一轮 sweep vs 稠密逐行最小二乘", ok,
           f"max|Δ|: bu={d_bu:.1e} bi={d_bi:.1e} U={d_U:.1e} V={d_V:.1e}")

    # [3] 目标函数随 sweep 单调不增（带噪声合成数据）
    A2, test2, _ = make_synthetic(m=120, n=90, r=4, density=0.4, noise=0.25, seed=5)
    P2 = pattern(A2)
    mdl = BiasALS(rank=4, lam_r=2.0, lam_b=3.0, max_sweeps=25, tol=0.0,
                  test=test2, clip=(0.5, 5.0))
    mdl.fit(A2, P=P2, PT=P2.T.tocsr())
    objs = [h["obj"] for h in mdl.history]
    diffs = np.diff(objs)
    ok = bool(np.all(diffs <= 1e-6 * np.abs(objs[0])))
    report("[3] 目标函数随 sweep 单调不增", ok,
           f"sweeps={len(objs)}, obj {objs[0]:.4f}→{objs[-1]:.4f}, "
           f"最大上升={float(diffs.max()):.2e}, test_rmse={mdl.history[-1].get('test_rmse'):.4f}")

    # [4] 无噪声数据上的留出恢复（rank=4, 密度 0.4, 留出 10%）
    A3, test3, truth3 = make_synthetic(m=120, n=90, r=4, density=0.4, noise=0.0, seed=7)
    P3 = pattern(A3)
    mdl3 = BiasALS(rank=4, lam_r=1e-3, lam_b=1e-3, max_sweeps=80, tol=0.0,
                   test=test3, clip=(0.5, 5.0))
    mdl3.fit(A3, P=P3, PT=P3.T.tocsr())
    held = rmse(mdl3.predict(test3[0], test3[1], clip=False), test3[2])
    train3 = mdl3.history[-1]["train_rmse"]
    ok = held < 1e-2 and train3 < 1e-2
    report("[4] 无噪声合成数据：留出 RMSE 恢复", ok,
           f"train={train3:.2e}, heldout={held:.2e}, "
           f"obj {mdl3.history[0]['obj']:.2f}→{mdl3.history[-1]['obj']:.2e}")

    # BiasRidge 在带噪声数据上的训练 RMSE 单调下降
    br2 = BiasRidge(lam_b=5.0, n_iter=12, test=test2)
    br2.fit(A2)
    tr_ = [h["train_rmse"] for h in br2.history]
    ok = bool(np.all(np.diff(tr_) <= 1e-9))
    report("[4b] BiasRidge 训练 RMSE 随迭代下降", ok,
           f"train {tr_[0]:.4f}→{tr_[-1]:.4f}, test={br2.history[-1]['test_rmse']:.4f}")


def check_movielens():
    data = load_ratings()
    folds = make_folds(len(data["vals"]), 5, 2026)
    A, (tr, tc, tv) = fold_split(data, folds, 0)
    P = pattern(A)

    ref_path = ROOT / "results" / "runs" / "bias_f0.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    old = BiasBaseline(test=(tr, tc, tv))
    old.fit(A)
    new = BiasRidge(lam_b=10.0, n_iter=15, test=(tr, tc, tv))
    new.fit(A)

    d_rmse = abs(old.history[-1]["test_rmse"] - new.history[-1]["test_rmse"])
    d_bu = float(np.abs(old.bu - new.bu).max())
    d_bi = float(np.abs(old.bi - new.bi).max())
    ok = d_rmse < 1e-12 and max(d_bu, d_bi) < 1e-12
    report("[5] BiasRidge 复现现有 BiasBaseline（fold 0, λ_b=10）", ok,
           f"old={old.history[-1]['test_rmse']:.6f}, new={new.history[-1]['test_rmse']:.6f}, "
           f"ref_json={ref['test_rmse']:.6f}, max|Δbu|={d_bu:.1e}, max|Δbi|={d_bi:.1e}")

    # [6] BiasALS 在 MovieLens fold 0 上单调性与评估接口一致性（2 轮，小秩仅为接口检查）
    mdl = BiasALS(rank=5, lam_r=11.5, lam_b=10.0, max_sweeps=2, tol=0.0,
                  test=(tr, tc, tv), clip=(0.5, 5.0))
    mdl.fit(A, P=P, PT=P.T.tocsr())
    pred = mdl.predict(tr, tc)
    rep = rmse(pred, tv)
    ok = abs(rep - mdl.history[-1]["test_rmse"]) < 1e-12 and \
        mdl.history[-1]["obj"] <= mdl.history[0]["obj"] * 1.000001
    report("[6] BiasALS MovieLens fold 0 评估接口/目标下降", ok,
           f"history test={mdl.history[-1]['test_rmse']:.6f}, predict rmse={rep:.6f}, "
           f"obj {mdl.history[0]['obj']:.4e}→{mdl.history[-1]['obj']:.4e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()
    check_synthetic()
    if not args.skip_data:
        check_movielens()
    print("\n整体:", "OK" if PASS else "FAIL")
    raise SystemExit(0 if PASS else 1)


if __name__ == "__main__":
    main()
