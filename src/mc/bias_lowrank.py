"""偏置模型基线（μ + b_u + b_i）与偏置 + 低秩 ALS（探索性对照实验）。

独立模块：不修改 ``mc.models`` 中的 SoftImpute / ALS / ScaledGD，只复用
``mc.linalg`` 的算子工具。

统一建模约定
------------
    a_ui ≈ μ + b_u + b_i + u_u^T v_i

只在观测位置 Ω 上计算拟合误差，并施加岭惩罚：

    L = Σ_{(u,i)∈Ω} (a_ui − μ − b_u − b_i − u_u^T v_i)^2
        + λ_b (‖b_u‖² + ‖b_i‖²) + λ_r (‖U‖_F² + ‖V‖_F²)

``BiasRidge`` 是只有偏置项（U V^T 置零）的特例：按用户/物品交替做闭式岭回归。
``BiasALS`` 在此基础上加入秩 r 的双线性项，按 (b_u, b_i, U, V) 做块坐标下降：
每个块固定其余变量后都是带岭正则的最小二乘问题，有闭式解，目标函数单调下降。
因子更新复用 ``mc.models.ALS`` 的 Gram 批量求解技巧（一次稀疏–稠密乘算出
所有用户的 Σ v_j v_j^T，再分块用 LAPACK 批量解 r×r 方程组）。
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .linalg import csr_rows, obs_values, rand_svd, sparse_op
from .models import rmse


class BiasRidge:
    """μ + b_u + b_i 的交替岭回归（λ_u = λ_i = λ_b）。

    迭代式（对观测评分序列做 bincount 求和，无 Python 逐用户循环）：
        b_u = Σ_{i∈Ω_u} (a_ui − μ − b_i) / (λ_b + n_u)
        b_i = Σ_{u∈Ω_i} (a_ui − μ − b_u) / (λ_b + n_i)
    """

    def __init__(self, lam_b: float = 10.0, n_iter: int = 15,
                 test=None, clip=(0.5, 5.0)):
        self.lam_b = float(lam_b)
        self.n_iter = int(n_iter)
        self.test, self.clip = test, clip

    def fit(self, A: sp.csr_matrix):
        rows, cols = csr_rows(A), A.indices
        vals = A.data.astype(np.float64)
        m, n = A.shape
        cnt_u = np.bincount(rows, minlength=m).astype(np.float64)
        cnt_i = np.bincount(cols, minlength=n).astype(np.float64)
        self.mu = float(vals.mean())
        bu = np.zeros(m)
        bi = np.zeros(n)
        hist, t0 = [], time.time()
        for it in range(1, self.n_iter + 1):
            bu = self._bias_block(vals - self.mu - bi[cols], rows, cnt_u, m)
            bi = self._bias_block(vals - self.mu - bu[rows], cols, cnt_i, n)
            pred = self.mu + bu[rows] + bi[cols]
            rec = {"iter": it, "train_rmse": rmse(pred, vals),
                   "time_s": time.time() - t0}
            if self.test is not None:
                tr, tc, tv = self.test
                tp = np.clip(self.mu + bu[tr] + bi[tc], *self.clip)
                rec["test_rmse"] = rmse(tp, tv)
            hist.append(rec)
        self.bu, self.bi, self.history = bu, bi, hist
        self.time = time.time() - t0
        return self

    def _bias_block(self, target, idx, cnt, size):
        """闭式岭回归：min_b Σ target² + λ_b ‖b‖² → b = Σ target / (λ_b + n)。"""
        num = np.bincount(idx, weights=target, minlength=size)
        return num / (self.lam_b + cnt)

    def predict(self, rows, cols, clip=True):
        p = self.mu + self.bu[rows] + self.bi[cols]
        return np.clip(p, *self.clip) if clip else p


class BiasALS:
    """μ + b_u + b_i + U V^T 的块坐标下降（偏置 + ALS）。

    每轮 sweep 依次精确最小化四个块（均带岭正则，闭式解）：
        1. b_u  (固定 b_i, U, V)
        2. b_i  (固定 b_u, U, V)
        3. U    (固定 b, V)      u_u = (Σ v_i v_i^T + λ_r I)^{-1} Σ r_ui v_i
        4. V    (固定 b, U)
    其中 r_ui = a_ui − μ − b_u − b_i。初始化：先做 ``bias_warmup`` 轮纯偏置
    交替岭回归，再在残差矩阵 P_Ω(A − μ − b_u − b_i) 上做秩 r 谱初始化。
    """

    def __init__(self, rank: int = 20, lam_r: float = 11.5, lam_b: float = 10.0,
                 max_sweeps: int = 30, tol: float = 1e-5, seed: int = 0,
                 test=None, clip=(0.5, 5.0), chunk: int = 20000,
                 dtype=np.float32, verbose: bool = False, bias_warmup: int = 10):
        self.rank, self.lam_r, self.lam_b = int(rank), float(lam_r), float(lam_b)
        self.max_sweeps, self.tol = int(max_sweeps), float(tol)
        self.seed, self.test, self.clip = seed, test, clip
        self.chunk, self.dtype = chunk, dtype
        self.verbose = verbose
        self.bias_warmup = int(bias_warmup)

    # ---- 块更新 -----------------------------------------------------------
    def _bias_block(self, target, idx, cnt, size):
        num = np.bincount(idx, weights=target, minlength=size)
        return num / (self.lam_b + cnt)

    def _solve_factors(self, R: sp.csr_matrix, P: sp.csr_matrix,
                       Other: np.ndarray) -> np.ndarray:
        """固定 Other 求 S：s_i = (Σ_j o_j o_j^T + λ_r I)^{-1} Σ_j R_ij o_j。

        R 为稀疏残差矩阵（只在观测位非零），P 为观测位置 0/1 指示矩阵。
        """
        m, r = R.shape[0], self.rank
        O = Other.astype(np.float32)
        iu = np.triu_indices(r)
        OO = O[:, iu[0]] * O[:, iu[1]]          # n x r(r+1)/2
        rhs = R @ O                              # m x r
        out = np.empty((m, r), np.float64)
        eye = np.arange(r)
        for s in range(0, m, self.chunk):
            e = min(s + self.chunk, m)
            Gh = np.asarray(P[s:e] @ OO, dtype=np.float64)
            G = np.empty((e - s, r, r), np.float64)
            G[:, iu[0], iu[1]] = Gh
            G[:, iu[1], iu[0]] = Gh
            G[:, eye, eye] += self.lam_r
            out[s:e] = np.linalg.solve(
                G, rhs[s:e].astype(np.float64)[..., None])[..., 0]
        return out.astype(self.dtype)

    def _sweep(self, A: sp.csr_matrix, vals, rows, cols, P, PT, mu, bu, bi,
               U, V, cnt_u, cnt_i):
        """一轮完整 sweep（b_u → b_i → U → V），返回更新后的 (bu, bi, U, V)。"""
        ones = np.ones(self.rank, self.dtype)
        pred_lr = obs_values(U, ones, V, rows, cols).astype(np.float64)
        bu = self._bias_block(vals - mu - bi[cols] - pred_lr, rows, cnt_u, len(bu))
        bi = self._bias_block(vals - mu - bu[rows] - pred_lr, cols, cnt_i, len(bi))
        # 残差矩阵 R = P_Ω(A − μ − b_u − b_i)，只在观测位非零
        R = A.copy()
        R.data = (vals - mu - bu[rows] - bi[cols]).astype(np.float32)
        RT = R.T.tocsr()
        U = self._solve_factors(R, P, V)
        V = self._solve_factors(RT, PT, U)
        return bu, bi, U, V

    # ---- 拟合 -------------------------------------------------------------
    def fit(self, A: sp.csr_matrix, P: sp.csr_matrix = None,
            AT=None, PT=None):
        m, n = A.shape
        rows, cols = csr_rows(A), A.indices
        vals = A.data.astype(np.float64)
        P = P if P is not None else A.copy()
        PT = PT.tocsr() if PT is not None else P.T.tocsr()
        cnt_u = np.bincount(rows, minlength=m).astype(np.float64)
        cnt_i = np.bincount(cols, minlength=n).astype(np.float64)
        mu = float(vals.mean())
        r = self.rank

        # 1) 偏置热身：纯偏置交替岭回归
        bu = np.zeros(m)
        bi = np.zeros(n)
        for _ in range(self.bias_warmup):
            bu = self._bias_block(vals - mu - bi[cols], rows, cnt_u, m)
            bi = self._bias_block(vals - mu - bu[rows], cols, cnt_i, n)

        # 2) 残差谱初始化：P_Ω(A − μ − b_u − b_i) 的前 r 个奇异三元组
        R0 = A.copy()
        R0.data = (vals - mu - bu[rows] - bi[cols]).astype(np.float32)
        rng = np.random.default_rng(self.seed)
        U0, s, V0 = rand_svd(sparse_op(R0), k=r, p=10, q=2, rng=rng)
        scale = np.sqrt(np.maximum(s.astype(np.float64), 0.0))
        U = (U0 * scale).astype(self.dtype)
        V = (V0 * scale).astype(self.dtype)

        hist, t0, prev = [], time.time(), np.inf
        ones = np.ones(r, self.dtype)

        for sweep in range(1, self.max_sweeps + 1):
            bu, bi, U, V = self._sweep(A, vals, rows, cols, P, PT, mu, bu,
                                       bi, U, V, cnt_u, cnt_i)
            lr = obs_values(U, ones, V, rows, cols).astype(np.float64)
            resid = vals - (mu + bu[rows] + bi[cols] + lr)
            obj = (float(np.sum(resid ** 2))
                   + self.lam_b * (float(bu @ bu) + float(bi @ bi))
                   + self.lam_r * (float((U.astype(np.float64) ** 2).sum())
                                   + float((V.astype(np.float64) ** 2).sum())))
            rec = {"sweep": sweep, "obj": obj,
                   "train_rmse": float(np.sqrt(np.mean(resid ** 2))),
                   "time_s": time.time() - t0,
                   "bias_norm": float(np.sqrt(bu @ bu + bi @ bi))}
            if self.test is not None:
                tr, tc, tv = self.test
                tp = np.clip(mu + bu[tr] + bi[tc] + obs_values(U, ones, V, tr, tc),
                             *self.clip)
                rec["test_rmse"] = rmse(tp, tv)
            hist.append(rec)
            if self.verbose:
                print(f"  sweep={sweep:2d} obj={obj:.6e} train={rec['train_rmse']:.4f} "
                      f"test={rec.get('test_rmse', float('nan')):.4f} "
                      f"t={rec['time_s']:.0f}s", flush=True)
            if prev < np.inf and abs(prev - obj) <= self.tol * abs(prev):
                break
            prev = obj

        self.mu, self.bu, self.bi = mu, bu, bi
        self.U, self.V, self.history = U, V, hist
        self.time = time.time() - t0
        self.n_sweeps = sweep
        return self

    def predict(self, rows, cols, clip=True):
        p = (self.mu + self.bu[rows] + self.bi[cols]
             + obs_values(self.U, np.ones(self.rank, self.dtype), self.V, rows, cols))
        return np.clip(p, *self.clip) if clip else p
