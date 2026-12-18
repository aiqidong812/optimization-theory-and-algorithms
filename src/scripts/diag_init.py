"""诊断 ScaledGD 的初始化：MovieLens 度数重尾对谱初始化的影响。

对照（均在第 1 折中心化训练矩阵上）：
  1) 原始谱初始化 (1/p)P_Ω(A) 的 top-r SVD；
  2) 截断高度数行/列后再做谱初始化（Keshavan et al. 2010 的 trimming）；
  3) 理论尺度下的随机初始化；
  4) ALS 用的未缩放谱初始化（作为尺度参照）。
输出初始奇异值、初始训练/测试 RMSE 与因子行范数分布。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from mc.linalg import csr_rows, obs_values, rand_svd, sparse_op
from mc.models import rmse
from scripts.study import get_fold


def trimmed(A: sp.csr_matrix, factor: float):
    rows, cols = csr_rows(A), A.indices
    m, n = A.shape
    p = A.nnz / (m * n)
    du = np.diff(A.indptr)
    di = np.bincount(cols, minlength=n)
    ku, ki = du <= factor * p * n, di <= factor * p * m
    T = A.copy()
    T.data[~ku[rows] | ~ki[cols]] = 0.0
    T.eliminate_zeros()
    return T, ku, ki, du, di


def report(name, W, H, rows, cols, Adata, test, mu, s0=None):
    pred = obs_values(W, np.ones(W.shape[1], np.float32), H, rows, cols)
    tr, tc, tv = test
    tp = np.clip(obs_values(W, np.ones(W.shape[1], np.float32), H, tr, tc)
                 + mu, 0.5, 5.0)
    nw = np.linalg.norm(W, axis=1)
    nh = np.linalg.norm(H, axis=1)
    print(f"{name:28s} s0={None if s0 is None else np.round(s0[:3], 1)} "
          f"train={rmse(pred, Adata):8.3f} test={rmse(tp, tv):7.4f} "
          f"|W|row p50/p99/max={np.percentile(nw,50):.2f}/"
          f"{np.percentile(nw,99):.2f}/{nw.max():.2f} "
          f"|H|row p50/p99/max={np.percentile(nh,50):.2f}/"
          f"{np.percentile(nh,99):.2f}/{nh.max():.2f}", flush=True)


def main():
    A, test, _ = get_fold(0)
    mu = float(A.data.mean())
    Ac = A.copy()
    Ac.data = (A.data - mu).astype(np.float32)
    rows, cols = csr_rows(Ac), Ac.indices
    m, n = Ac.shape
    p = Ac.nnz / (m * n)
    r, rng = 20, np.random.default_rng(0)
    print(f"m={m} n={n} nnz={Ac.nnz} p={p:.5f} mu={mu:.4f} "
          f"mean_user_deg={Ac.nnz/m:.1f} mean_item_deg={Ac.nnz/n:.1f}")

    U, s, V = rand_svd(sparse_op(Ac), k=r, p=10, q=2, rng=np.random.default_rng(0))
    s0 = s.astype(np.float64) / p
    report("raw spectral (1/p)", (U * np.sqrt(s0)).astype(np.float32),
           (V * np.sqrt(s0)).astype(np.float32), rows, cols, Ac.data, test, mu, s0)
    report("ALS-style spectral", (U * np.sqrt(s)).astype(np.float32),
           (V * np.sqrt(s)).astype(np.float32), rows, cols, Ac.data, test, mu, s)

    for f in (1.5, 2.0, 3.0):
        T, ku, ki, du, di = trimmed(Ac, f)
        Ut, st, Vt = rand_svd(sparse_op(T), k=r, p=10, q=2,
                              rng=np.random.default_rng(0))
        s0t = st.astype(np.float64) / p
        print(f"  trim={f}: keep users {ku.mean():.3f}, items {ki.mean():.3f}, "
              f"nnz {T.nnz/Ac.nnz:.3f}; user deg p50/p99/max="
              f"{np.percentile(du,50):.0f}/{np.percentile(du,99):.0f}/{du.max()} "
              f"item deg p50/p99/max={np.percentile(di,50):.0f}/"
              f"{np.percentile(di,99):.0f}/{di.max()}")
        report(f"trimmed spectral (1/p,{f})",
               (Ut * np.sqrt(s0t)).astype(np.float32),
               (Vt * np.sqrt(s0t)).astype(np.float32),
               rows, cols, Ac.data, test, mu, s0t)

    scale = np.sqrt(s0[0] / (2 * r))
    W = rng.standard_normal((m, r)) * scale
    H = rng.standard_normal((n, r)) * scale
    report("random theory-scale", W.astype(np.float32), H.astype(np.float32),
           rows, cols, Ac.data, test, mu)


if __name__ == "__main__":
    main()
