"""稀疏 + 低秩线性算子、随机化 SVD、按观测位置的取值计算。

设计动机：MovieLens 20M 的评分矩阵为 138493 x 26744（约 3.7e9 元素），
无法构造稠密矩阵。核范数近端算子只需要"填充矩阵" Z = X + P_Ω(A - X)
的若干个前 r 个奇异三元组，因此把 Z 表示为
    Z = U diag(d) V^T + R,   R 只在观测位置 Ω 上有非零元（CSR，nnz = |Ω|）
只需 O(nnz + (m+n) r) 的矩阵-向量乘法即可做随机化 SVD。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class MatOp:
    """最小的矩阵算子接口（作用于矩阵的列向量块）。"""

    def __init__(self, mv, rmv, shape):
        self._mv, self._rmv, self.shape = mv, rmv, shape

    def matvec(self, X):
        return self._mv(X)

    def rmatvec(self, Y):
        return self._rmv(Y)


def sparse_op(A: sp.csr_matrix) -> MatOp:
    AT = A.T.tocsr()
    return MatOp(lambda X: A @ X, lambda Y: AT @ Y, A.shape)


def lowrank_plus_sparse_op(U, d, V, R: sp.csr_matrix) -> MatOp:
    """Z = U diag(d) V^T + R 的算子。"""
    RT = R.T.tocsr()

    def mv(X):
        return U @ (d[:, None] * (V.T @ X)) + R @ X

    def rmv(Y):
        return V @ (d[:, None] * (U.T @ Y)) + RT @ Y

    return MatOp(mv, rmv, R.shape)


def sum_lowrank_sparse_op(terms, R: sp.csr_matrix) -> MatOp:
    """Z = Σ_i c_i U_i diag(d_i) V_i^T + R 的算子。

    FISTA 的动量外推 Y = X_k + β(X_k − X_{k−1}) 是两个低秩矩阵的线性组合，
    用 c1 = 1+β, c2 = −β 表示即可，无需构造稠密矩阵。
    """
    RT = R.T.tocsr()

    def mv(X):
        out = R @ X
        for (U, d, V, c) in terms:
            out = out + c * (U @ (d[:, None] * (V.T @ X)))
        return out

    def rmv(Y):
        out = RT @ Y
        for (U, d, V, c) in terms:
            out = out + c * (V @ (d[:, None] * (U.T @ Y)))
        return out

    return MatOp(mv, rmv, R.shape)


def rand_svd(op: MatOp, k: int, p: int = 10, q: int = 2, Vinit=None,
             rng=None, dtype=np.float32):
    """随机化范围查找（Halko et al. 2011）+ 幂迭代，支持子空间热启动。

    返回 (U, s, V)，满足 op ≈ U diag(s) V^T，U: (m,k), V: (n,k)。
    Vinit 的前若干列作为初始子空间（软插补相邻两迭代的解高度相关，可显著提速）。
    """
    m, n = op.shape
    rng = rng or np.random.default_rng(0)
    l = min(k + p, n, m)
    Om = rng.standard_normal((n, l), dtype=dtype)
    if Vinit is not None and Vinit.shape[1] > 0:
        j = min(Vinit.shape[1], l)
        Om[:, :j] = Vinit[:, :j]
        rest = Om[:, j:]
        if rest.shape[1]:
            rest = rest - Vinit[:, :j] @ (Vinit[:, :j].T @ rest)
            Om[:, j:] = rest

    Y = op.matvec(Om)
    for _ in range(q):
        Qy, _ = np.linalg.qr(Y)
        Y = op.matvec(op.rmatvec(Qy))
    Q, _ = np.linalg.qr(Y)

    Bt = op.rmatvec(Q)              # n x l  == (Q^T Z)^T = B^T
    Vb, s, Wt = np.linalg.svd(Bt, full_matrices=False)      # Bt: n x l
    U = Q @ Wt.T                    # m x l,   因为 B = W s Vb^T
    V = Vb                          # n x l
    return U[:, :k], s[:k].astype(dtype), V[:, :k]


def obs_values(U, d, V, rows, cols, chunk: int = 2_000_000) -> np.ndarray:
    """计算低秩矩阵 U diag(d) V^T 在给定 (rows, cols) 位置上的取值。"""
    if U.shape[1] == 0:
        return np.zeros(len(rows), dtype=np.float32)
    Ud = U * d
    out = np.empty(len(rows), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        e = min(s + chunk, len(rows))
        out[s:e] = np.einsum("ij,ij->i", Ud[rows[s:e]], V[cols[s:e]])
    return out


def csr_rows(A: sp.csr_matrix) -> np.ndarray:
    """CSR 结构里每个非零元的行号。"""
    return np.repeat(np.arange(A.shape[0], dtype=np.int32), np.diff(A.indptr))
