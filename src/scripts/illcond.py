"""合成实验：预条件化使收敛率与真值矩阵的条件数 κ 无关。

复现 Tong 等 (2021) 第 4.1 节 / 图 2(c) 的设定（缩小规模以便在课程算力下完成）：
  X* = U* Σ* V*ᵀ ∈ R^{n×n}, rank r，奇异值从 1 线性降到 1/κ；
  U*, V* 取自 i.i.d. 随机符号矩阵的 r 个左奇异向量；
  Ω 为独立 Bernoulli(p) 观测位置（均匀采样、无噪声），A = P_Ω(X*)；
  谱初始化取 (1/p)P_Ω(X*) 的 top-r SVD；
  ScaledGD 与 vanilla GD 使用同一 η、同一次初始化，各跑 T 次迭代。

输出 results/illcond.json：逐迭代相对重构误差曲线与达到目标精度所需迭代数。
"""
from __future__ import annotations

import json

import numpy as np
import scipy.sparse as sp

from mc.data import ROOT
from mc.models import ScaledGD

N, R, P = 200, 5, 0.2
T, ETA = 120, 0.5
KAPPAS = [1, 5, 10, 20]
TARGET = 1e-3
OUT = ROOT / "results" / "illcond.json"


def make_problem(kappa: int, seed: int = 2026):
    rng = np.random.default_rng(seed)
    # i.i.d. 随机符号矩阵 -> 左奇异向量（与 Tong 等实验一致）
    Ur, _ = np.linalg.qr(np.sign(rng.standard_normal((N, R))))
    Vr, _ = np.linalg.qr(np.sign(rng.standard_normal((N, R))))
    s = np.linspace(1.0, 1.0 / kappa, R)
    X = (Ur * s) @ Vr.T
    mask = rng.random((N, N)) < P
    A = sp.csr_matrix(np.where(mask, X, 0.0))
    return A, X, mask


def iters_to(curve, target=TARGET):
    for i, v in enumerate(curve, start=1):
        if v <= target:
            return i
    return None


def main():
    out = {"n": N, "r": R, "p": P, "eta": ETA, "T": T,
           "target": TARGET, "kappas": KAPPAS, "runs": []}
    for k in KAPPAS:
        A, X, _ = make_problem(k)
        for method, precond in (("scaledgd", True), ("gd", False)):
            model = ScaledGD(rank=R, eta=ETA, lam=0.0, max_iter=T, tol=0.0,
                             precond=precond, init="spectral", truth=X).fit(A)
            curve = [r["rel_err"] for r in model.history]
            n_it = iters_to(curve)
            out["runs"].append({"kappa": k, "method": method,
                               "curve": curve, "iters_to_target": n_it,
                               "final_rel_err": curve[-1],
                               "s1_hat": model.s1_hat,
                               "time_s": model.time})
            print(f"kappa={k:2d} {method:9s} final={curve[-1]:.3e} "
                  f"iters(≤{TARGET:g})={n_it} time={model.time:.1f}s", flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
