"""低秩矩阵填充求解器：凸的核范数软插补（Soft-Impute），
非凸的交替最小二乘（ALS）与（预条件）梯度下降（ScaledGD / GD）。"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .linalg import (csr_rows, lowrank_plus_sparse_op, obs_values, rand_svd,
                     sparse_op, sum_lowrank_sparse_op)


def rmse(pred, true) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred, true) -> float:
    return float(np.mean(np.abs(np.asarray(pred, np.float64) - np.asarray(true, np.float64))))


def lambda_max(A: sp.csr_matrix) -> float:
    """‖P_Ω(A)‖_2，核范数正则强度的自然上界（λ ≥ λmax 时解为 0）。"""
    _, s, _ = rand_svd(sparse_op(A), k=1, p=20, q=3, rng=np.random.default_rng(1))
    return float(s[0])


class SoftImpute:
    """核范数正则化矩阵填充

        min_X  0.5 ‖P_Ω(A − X)‖_F² + λ‖X‖_*

    用 Mazumder-Hastie-Tibshirani (2010) 的 Soft-Impute 迭代：
        X_{t+1} = S_λ( P_Ω(A) + P_Ω⊥(X_t) )
    其中 S_λ 为奇异值软阈值。由于填充矩阵 Z_t = X_t + P_Ω(A − X_t) 是
    "低秩 + 观测位置稀疏" 结构，随机化 SVD 只需稀疏 matvec，存储器为 O(nnz)。
    """

    def __init__(self, lam: float, rank: int = 40, max_iter: int = 120,
                 tol: float = 1e-4, p: int = 10, q: int = 2, seed: int = 0,
                 test=None, clip=(0.5, 5.0), log_every: int = 1,
                 verbose: bool = False, accel: bool = True):
        self.lam = float(lam)
        self.rank = int(rank)
        self.max_iter, self.tol, self.p, self.q = max_iter, tol, p, q
        self.seed, self.test, self.clip = seed, test, clip
        self.log_every = log_every
        self.verbose = verbose
        self.accel = accel

    def fit(self, A: sp.csr_matrix):
        m, n = A.shape
        rows, cols = csr_rows(A), A.indices
        rng = np.random.default_rng(self.seed)

        U = np.zeros((m, 0), np.float32)
        d = np.zeros(0, np.float32)
        V = np.zeros((n, 0), np.float32)
        Up, dp, Vp = U, d, V
        obs = np.zeros(len(A.data), np.float32)
        obs_prev = None
        hist = []
        t0 = time.time()
        obj_prev = np.inf
        tk, use_mom = 1.0, False

        for it in range(1, self.max_iter + 1):
            # FISTA 动量外推：Y = X_k + β(X_k − X_{k−1})
            beta = 0.0
            if self.accel and use_mom and obs_prev is not None:
                tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
                beta = (tk - 1.0) / tk_next
                tk = tk_next
            if beta > 0:
                terms = [(U, d, V, 1.0 + beta), (Up, dp, Vp, -beta)]
                y_obs = ((1.0 + beta) * obs - beta * obs_prev).astype(np.float32)
            else:
                terms = [(U, d, V, 1.0)]
                y_obs = obs

            # 填充矩阵 Z = Y + P_Ω(A − Y)
            R = A.copy()
            R.data = (A.data - y_obs).astype(np.float32)
            op = sum_lowrank_sparse_op(terms, R)
            # 秩上限：λ 越小解秩越高，rank 参数只是计算截断
            # 首轮冷启动用 q=2 保证子空间质量，之后用 V 热启动 + q=1 提速
            q_it = 2 if it == 1 else self.q
            U2, d2, V2 = rand_svd(op, k=self.rank, p=self.p, q=q_it,
                                  Vinit=V if it > 1 else None, rng=rng)
            d3 = np.maximum(d2 - self.lam, 0.0)
            keep = d3 > 1e-10
            Un, dn, Vn = U2[:, keep], d3[keep], V2[:, keep]
            obs_new = obs_values(Un, dn, Vn, rows, cols)

            resid = A.data - obs_new
            obj = 0.5 * float(np.sum(resid.astype(np.float64) ** 2)) \
                + self.lam * float(dn.sum())
            rec = {"iter": it, "obj": obj, "rank": int(keep.sum()),
                   "train_rmse": rmse(obs_new, A.data),
                   "beta": beta, "time_s": time.time() - t0}
            if self.test is not None and it % self.log_every == 0:
                tr, tc, tv = self.test
                pred = np.clip(obs_values(Un, dn, Vn, tr, tc), *self.clip)
                rec["test_rmse"] = rmse(pred, tv)
            hist.append(rec)
            if self.verbose:
                print(f"  it={it:3d} obj={obj:.6e} rank={int(keep.sum()):3d} "
                      f"train={rec['train_rmse']:.4f} "
                      f"test={rec.get('test_rmse', float('nan')):.4f} "
                      f"t={rec['time_s']:.0f}s", flush=True)

            # 函数值上升则重启动量（O'Donoghue–Candès 式重启）
            if obj > obj_prev:
                use_mom, tk = False, 1.0
            else:
                use_mom = True

            Up, dp, Vp, obs_prev = U, d, V, obs
            U, d, V, obs = Un, dn, Vn, obs_new

            if obj_prev < np.inf and abs(obj_prev - obj) <= self.tol * abs(obj_prev):
                break
            obj_prev = obj
            if keep.sum() == 0:
                break

        self.U, self.d, self.V, self.history = U, d, V, hist
        self.time = time.time() - t0
        self.n_iter = it
        return self

    def predict(self, rows, cols, clip=True):
        p = obs_values(self.U, self.d, self.V, rows, cols)
        return np.clip(p, *self.clip) if clip else p


class ALS:
    """非凸低秩分解

        min_{U,V}  ‖P_Ω(A − U V^T)‖_F² + λ(‖U‖_F² + ‖V‖_F²)

    交替最小二乘：固定 V 时每个用户 u_i 的子问题是 r×r 线性方程组
        (Σ_{j∈Ω_i} v_j v_j^T + λI) u_i = Σ_{j∈Ω_i} a_ij v_j
    用 Gram 技巧一次算出全部用户的 Σ v_j v_j^T（一次稀疏-稠密乘），
    再分块批量求解，避免 Python 逐用户循环。
    """

    def __init__(self, rank: int = 20, lam: float = 10.0, max_sweeps: int = 30,
                 tol: float = 1e-5, init: str = "spectral", seed: int = 0,
                 test=None, clip=(0.5, 5.0), chunk: int = 20000,
                 dtype=np.float32, verbose: bool = False):
        self.rank, self.lam = int(rank), float(lam)
        self.max_sweeps, self.tol = max_sweeps, tol
        self.init, self.seed, self.test, self.clip = init, seed, test, clip
        self.chunk, self.dtype = chunk, dtype
        self.verbose = verbose

    # ---- 单侧更新 -------------------------------------------------
    def _update(self, A, P, Other):
        m, r = A.shape[0], self.rank
        O = Other.astype(np.float32)
        # 只需算上三角的 Σ v_j v_j^T（r(r+1)/2 列），再对称展开
        iu = np.triu_indices(r)
        VV = (O[:, iu[0]] * O[:, iu[1]])                 # n x r(r+1)/2
        rhs = A @ O.astype(np.float32)                   # m x r
        out = np.empty((m, r), np.float64)
        eye = np.arange(r)
        for s in range(0, m, self.chunk):
            e = min(s + self.chunk, m)
            Gh = np.asarray(P[s:e] @ VV, dtype=np.float64)   # (e-s) x r(r+1)/2
            G = np.empty((e - s, r, r), np.float64)
            G[:, iu[0], iu[1]] = Gh
            G[:, iu[1], iu[0]] = Gh
            G[:, eye, eye] += self.lam
            out[s:e] = np.linalg.solve(G, rhs[s:e].astype(np.float64)[..., None])[..., 0]
        return out.astype(self.dtype)

    def _init_factors(self, A):
        r, rng = self.rank, np.random.default_rng(self.seed)
        m, n = A.shape
        if self.init == "spectral":
            # 谱初始化（Keshavan et al. 2010）：取 P_Ω(A) 的前 r 个奇异三元组
            U0, s, V0 = rand_svd(sparse_op(A), k=r, p=10, q=2, rng=rng)
            scale = np.sqrt(s)
            return (U0 * scale).astype(self.dtype), (V0 * scale).astype(self.dtype)
        if self.init == "random":
            scale = 5.0 / np.sqrt(r)
            return (rng.standard_normal((m, r)) * scale).astype(self.dtype), \
                   (rng.standard_normal((n, r)) * scale).astype(self.dtype)
        raise ValueError(self.init)

    def fit(self, A: sp.csr_matrix, P: sp.csr_matrix = None, AT=None, PT=None):
        m, n = A.shape
        P = P if P is not None else A.copy().astype(self.dtype)
        AT = AT.tocsr() if AT is not None else A.T.tocsr()
        PT = PT.tocsr() if PT is not None else P.T.tocsr()
        rows, cols = csr_rows(A), A.indices

        U, V = self._init_factors(A)
        hist, t0 = [], time.time()
        prev = np.inf
        for sweep in range(1, self.max_sweeps + 1):
            U = self._update(A, P, V)
            V = self._update(AT, PT, U)

            resid = A.data - obs_values(U, np.ones(self.rank, self.dtype), V, rows, cols)
            tr = float(np.sqrt(np.mean(resid.astype(np.float64) ** 2)))
            reg = self.lam * (float((U.astype(np.float64) ** 2).sum())
                              + float((V.astype(np.float64) ** 2).sum()))
            obj = float(np.sum(resid.astype(np.float64) ** 2)) + reg
            rec = {"sweep": sweep, "obj": obj, "train_rmse": tr,
                   "time_s": time.time() - t0}
            if self.test is not None:
                t_r, t_c, t_v = self.test
                pred = np.clip(obs_values(U, np.ones(self.rank, self.dtype), V,
                                          t_r, t_c), *self.clip)
                rec["test_rmse"] = rmse(pred, t_v)
            hist.append(rec)
            if self.verbose:
                print(f"  sweep={sweep:2d} obj={obj:.6e} train={tr:.4f} "
                      f"test={rec.get('test_rmse', float('nan')):.4f} "
                      f"t={rec['time_s']:.0f}s", flush=True)
            if prev < np.inf and abs(prev - obj) <= self.tol * abs(prev):
                break
            prev = obj

        self.U, self.V, self.history = U, V, hist
        self.time = time.time() - t0
        self.n_sweeps = sweep
        return self

    def predict(self, rows, cols, clip=True):
        p = obs_values(self.U, np.ones(self.rank, self.dtype), self.V, rows, cols)
        return np.clip(p, *self.clip) if clip else p


class ScaledGD:
    """（预条件）梯度下降求解非凸低秩矩阵填充：ScaledGD，以及普通 GD 消融。

        min_{W,H} L(W,H) = 1/(2p) ‖P_Ω(A − W Hᵀ)‖_F²
                           + (λ/2)(‖W‖_F² + ‖H‖_F²),    p = |Ω|/(mn)

    预条件（scaled）梯度下降~\cite{tong2021}，也是~\cite{wang2025} 式 (8) 在
    无图侧信息（L_W = I_m, L_H = I_n）时的退化形式：

        W_{t+1} = W_t − η ∇_W L (H_tᵀ H_t)^{-1},
        H_{t+1} = H_t − η ∇_H L (W_tᵀ W_t)^{-1},

    其中 ∇_W L = p^{-1} P_Ω(W Hᵀ − A) H + λW（H 侧对称）。
    预条件器由 r×r Gram 矩阵的逆给出，每步只需两次稀疏--稠密乘：
        S_t = P_Ω(W Hᵀ − A) 为"观测位残差"稀疏矩阵，
        ∇_W L 的骨架是 S_t @ H，∇_H L 的骨架是 S_tᵀ @ W。
    关闭 ``precond`` 即为普通梯度下降（GD），用于消融实验；此时步长按
    σ̂₁ = σ₁(p^{-1}P_Ω(A)) 归一化，使 η 在两种方法间具有可比的含义。

    谱初始化取 p^{-1}P_Ω(A) 的前 r 个奇异三元组 (Û, Σ̂, V̂)，
    W₀ = Û Σ̂^{1/2}, H₀ = V̂ Σ̂^{1/2}（Tong 等 Algorithm 3）。
    ``init_scale`` 是对真实数据非均匀采样的工程修正（同时缩放 W₀, H₀）。
    ``proj_radius`` 给定后启用 Tong 等 Proposition 1 的缩放投影（非相干约束），
    默认半径取初始迭代行范数的 1.02 倍。
    """

    def __init__(self, rank: int = 20, eta: float = 0.3, lam: float = 0.0,
                 max_iter: int = 100, tol: float = 1e-6, init: str = "spectral",
                 init_scale: float = 1.0, precond: bool = True,
                 proj_radius: float = None, seed: int = 0, test=None,
                 truth=None, clip=(0.5, 5.0), dtype=np.float32,
                 log_every: int = 1, verbose: bool = False):
        self.rank, self.eta, self.lam = int(rank), float(eta), float(lam)
        self.max_iter, self.tol = max_iter, tol
        self.init, self.init_scale, self.precond = init, float(init_scale), bool(precond)
        self.proj_radius, self.seed, self.test, self.clip = proj_radius, seed, test, clip
        self.truth = truth  # 仅合成实验：已知真值矩阵时记录相对重构误差
        self.dtype, self.log_every, self.verbose = dtype, log_every, verbose

    @staticmethod
    def _sqrtm_psd(G):
        """r×r 对称半正定矩阵的平方根（特征值截断到 0）。"""
        w, Q = np.linalg.eigh(G)
        return (Q * np.sqrt(np.maximum(w, 0.0))) @ Q.T

    def _init_factors(self, A: sp.csr_matrix, p: float):
        r, rng = self.rank, np.random.default_rng(self.seed)
        m, n = A.shape
        if self.init == "spectral":
            U0, s, V0 = rand_svd(sparse_op(A), k=r, p=10, q=2, rng=rng)
            s0 = np.maximum(s.astype(np.float64) / p, 1e-8)
            self.s1_hat = float(s0[0])
            W = (U0 * np.sqrt(s0)) * self.init_scale
            H = (V0 * np.sqrt(s0)) * self.init_scale
        elif self.init == "random":
            _, s1, _ = rand_svd(sparse_op(A), k=1, p=10, q=2, rng=rng)
            self.s1_hat = float(s1[0]) / p
            scale = np.sqrt(self.s1_hat / (2 * r))
            W = rng.standard_normal((m, r)) * scale * self.init_scale
            H = rng.standard_normal((n, r)) * scale * self.init_scale
        else:
            raise ValueError(self.init)
        return W.astype(self.dtype), H.astype(self.dtype)

    def _project(self, W, H, B):
        """缩放投影 PB（Tong 等 Prop. 1 的闭式行裁剪），保持非相干性。"""
        m, n = W.shape[0], H.shape[0]
        Sh = self._sqrtm_psd(H.T @ H)
        Sw = self._sqrtm_psd(W.T @ W)
        nw = np.linalg.norm(W @ Sh, axis=1)
        nh = np.linalg.norm(H @ Sw, axis=1)
        fw = np.minimum(1.0, B / (np.sqrt(m) * np.maximum(nw, 1e-12)))
        fh = np.minimum(1.0, B / (np.sqrt(n) * np.maximum(nh, 1e-12)))
        return W * fw[:, None].astype(self.dtype), H * fh[:, None].astype(self.dtype)

    def fit(self, A: sp.csr_matrix, P: sp.csr_matrix = None,
            AT=None, PT=None):
        m, n = A.shape
        r = self.rank
        p = A.nnz / (m * n)
        rows, cols = csr_rows(A), A.indices
        W, H = self._init_factors(A, p)

        # 观测位残差矩阵与 CSR 结构只分配一次；S.T 是与 S 共享 data 的 CSC 视图，
        # 因此每步对 S.data 做原位赋值，两侧梯度都能看到同一份最新残差
        S = A.copy()
        ST = S.T
        B = None
        if self.proj_radius is not None:
            Sh0 = self._sqrtm_psd(H.T @ H)
            Sw0 = self._sqrtm_psd(W.T @ W)
            B = self.proj_radius * max(
                np.sqrt(m) * np.linalg.norm(W @ Sh0, axis=1).max(),
                np.sqrt(n) * np.linalg.norm(H @ Sw0, axis=1).max())
            W, H = self._project(W, H, B)
        self.p, self.proj_B = p, B
        # GD 的步长按 σ̂₁ 归一化，使 η 与 ScaledGD 的 η 在同一量纲上
        step = self.eta if self.precond else self.eta / self.s1_hat

        ones = np.ones(r, self.dtype)
        # 初始模型（更新前）的训练 RMSE 单独记录；history 中只记录更新后的参数状态
        pred = obs_values(W, ones, H, rows, cols)
        self.init_train_rmse = float(rmse(pred, A.data))

        hist, t0, prev = [], time.time(), np.inf
        for it in range(1, self.max_iter + 1):
            # 1) 在当前（第 t 次更新前）参数处求残差与梯度
            resid = (pred - A.data).astype(self.dtype)
            S.data[:] = resid
            GW = np.asarray(S @ H, dtype=np.float64) / p
            GH = np.asarray(ST @ W, dtype=np.float64) / p
            GW += self.lam * W
            GH += self.lam * H
            if self.precond:
                GHtH = H.astype(np.float64).T @ H.astype(np.float64)
                GWtW = W.astype(np.float64).T @ W.astype(np.float64)
                eps = 1e-8 * max(np.trace(GHtH), np.trace(GWtW), 1.0)
                dW = np.linalg.solve(GHtH + eps * np.eye(r), GW.T).T
                dH = np.linalg.solve(GWtW + eps * np.eye(r), GH.T).T
            else:
                dW, dH = GW, GH
            # 2) 更新并（可选）缩放投影
            W = (W.astype(np.float64) - step * dW).astype(self.dtype)
            H = (H.astype(np.float64) - step * dH).astype(self.dtype)
            if B is not None:
                W, H = self._project(W, H, B)

            # 3) 目标值、训练 RMSE、相对误差、测试 RMSE 与停机判据全部对应更新后的
            #    (W, H)，与最终预测（self.W, self.H）处于同一参数状态
            pred = obs_values(W, ones, H, rows, cols)
            diff = (pred - A.data).astype(np.float64)
            obj = 0.5 / p * float(np.sum(diff ** 2)) \
                + 0.5 * self.lam * (float((W.astype(np.float64) ** 2).sum())
                                    + float((H.astype(np.float64) ** 2).sum()))
            rec = {"iter": it, "obj": obj,
                   "train_rmse": rmse(pred, A.data), "time_s": time.time() - t0}
            if self.truth is not None:
                rec["rel_err"] = float(np.linalg.norm(
                    W.astype(np.float64) @ H.astype(np.float64).T - self.truth)
                    / np.linalg.norm(self.truth))
            if self.test is not None and it % self.log_every == 0:
                t_r, t_c, t_v = self.test
                tp = np.clip(obs_values(W, np.ones(r, self.dtype), H, t_r, t_c),
                             *self.clip)
                rec["test_rmse"] = rmse(tp, t_v)
            hist.append(rec)
            if self.verbose:
                print(f"  it={it:3d} obj={obj:.6e} train={rec['train_rmse']:.4f} "
                      f"test={rec.get('test_rmse', float('nan')):.4f} "
                      f"t={rec['time_s']:.0f}s", flush=True)
            if prev < np.inf and abs(prev - obj) <= self.tol * abs(prev):
                break
            prev = obj

        # 与 ALS 保持同一接口，便于 spectrum_of / study.py 复用
        self.U, self.V, self.W, self.H = W, H, W, H
        self.history, self.time, self.n_iter = hist, time.time() - t0, it
        return self

    def predict(self, rows, cols, clip=True):
        p = obs_values(self.W, np.ones(self.rank, self.dtype), self.H, rows, cols)
        return np.clip(p, *self.clip) if clip else p


class BiasBaseline:
    """μ + b_u + b_i 的岭回归交替解（只作为参照基线）。"""

    def __init__(self, lam_u=10.0, lam_i=10.0, n_iter=15, test=None, clip=(0.5, 5.0)):
        self.lam_u, self.lam_i, self.n_iter = lam_u, lam_i, n_iter
        self.test, self.clip = test, clip

    def fit(self, A: sp.csr_matrix):
        rows, cols = csr_rows(A), A.indices
        r = A.data.astype(np.float64)
        m, n = A.shape
        self.mu = float(r.mean())
        bu = np.zeros(m)
        bi = np.zeros(n)
        hist, t0 = [], time.time()
        for it in range(1, self.n_iter + 1):
            res = r - self.mu - bi[cols]
            num = np.bincount(rows, weights=res, minlength=m)
            cnt = np.bincount(rows, minlength=m)
            bu = num / (self.lam_u + cnt)
            res = r - self.mu - bu[rows]
            num = np.bincount(cols, weights=res, minlength=n)
            cnt = np.bincount(cols, minlength=n)
            bi = num / (self.lam_i + cnt)
            pred = self.mu + bu[rows] + bi[cols]
            rec = {"iter": it, "train_rmse": rmse(pred, r), "time_s": time.time() - t0}
            if self.test is not None:
                tr, tc, tv = self.test
                tp = np.clip(self.mu + bu[tr] + bi[tc], *self.clip)
                rec["test_rmse"] = rmse(tp, tv)
            hist.append(rec)
        self.bu, self.bi, self.history = bu, bi, hist
        self.time = time.time() - t0
        return self

    def predict(self, rows, cols, clip=True):
        p = self.mu + self.bu[rows] + self.bi[cols]
        return np.clip(p, *self.clip) if clip else p
