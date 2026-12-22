"""正确性校验（合成数据，小规模）：

1) 随机化 SVD（含热启动）与精确 SVD 的一致程度；
2) 算子化 Soft-Impute 与稠密"截断 Soft-Impute"（相同秩上限 c）的目标函数/测试误差对比；
3) ALS 闭式解与逐行最小二乘一致；
4) 观测位置取值函数正确；
5) ScaledGD 单步与稠密显式梯度对照、可逆变换下的协变性、GD 消融单步；
6) ScaledGD/GD 的迭代记录与参数状态对齐：目标函数、训练 RMSE 与独立计算一致，
   停机判据与记录的目标值序列一致，最终预测与日志末行处于同一参数状态，
   初始模型训练 RMSE 可由初值因子复算。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from mc.data import pattern
from mc.linalg import csr_rows, lowrank_plus_sparse_op, obs_values, rand_svd, sparse_op
from mc.models import ALS, ScaledGD, SoftImpute, rmse


def make_synth(m=400, n=200, rank=4, dens=0.3, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((m, rank))
    V = rng.standard_normal((n, rank))
    M = U @ V.T / np.sqrt(rank) * 2.0 + 3.0
    mask = rng.random((m, n)) < dens
    A = sp.csr_matrix(np.where(mask, M + noise * rng.standard_normal((m, n)), 0.0))
    tm = (rng.random((m, n)) < 0.15) & ~mask
    tr, tc = np.nonzero(tm)
    return A, mask, M, (tr, tc, M[tr, tc])


def dense_trunc_soft_impute(A, mask, lam, cap, max_iter=300, tol=1e-8):
    """与算子实现同秩上限的稠密参考：每步取前 cap 个奇异三元组后软阈值。"""
    M0 = A.toarray()
    X = np.zeros_like(M0)
    hist = []
    for it in range(1, max_iter + 1):
        Z = np.where(mask, M0, X)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        s = s[:cap]
        s2 = np.maximum(s - lam, 0.0)
        X = (U[:, :cap] * s2) @ Vt[:cap]
        obj = 0.5 * np.sum((M0 - X)[mask] ** 2) + lam * s2.sum()
        hist.append(obj)
        if it > 1 and abs(hist[-2] - obj) <= tol * abs(hist[-2]):
            break
    return X, hist


def main():
    A, mask, M, test = make_synth()
    m, n = A.shape
    rows, cols = csr_rows(A), A.indices
    tr, tc, tv = test

    # 1) 随机化 SVD：冷启动 vs 热启动（模拟软插补相邻迭代）
    s_exact = np.linalg.svd(A.toarray(), compute_uv=False)
    Uc, sc, Vc = rand_svd(sparse_op(A), k=30, p=10, q=2)
    err_cold = np.abs(sc - s_exact[:30]).max()
    Uw, sw, Vw = rand_svd(sparse_op(A), k=30, p=10, q=1, Vinit=Vc)
    err_warm = np.abs(sw - s_exact[:30]).max()
    print(f"[1] rand-SVD 前30奇异值 max 绝对误差: 冷启动(q=2) {err_cold:.3e}, "
          f"热启动(q=1) {err_warm:.3e},  σ1={s_exact[0]:.1f}")

    # 2) 算子 Soft-Impute vs 稠密同秩截断实现
    lam, cap = 3.0, 40
    si = SoftImpute(lam=lam, rank=cap, max_iter=300, tol=1e-7, seed=0,
                    test=test).fit(A)
    X_ref, hist_ref = dense_trunc_soft_impute(A, mask, lam, cap)
    obj_op = si.history[-1]["obj"]
    obj_ref = hist_ref[-1]
    print(f"[2] 目标: 算子 {obj_op:.4f} / 稠密 {obj_ref:.4f} "
          f"(相对差 {abs(obj_op - obj_ref) / abs(obj_ref):.2e}); 迭代 {si.n_iter} vs {len(hist_ref)}")
    print(f"    测试 RMSE: 算子 {rmse(si.predict(tr, tc, clip=False), tv):.4f} / "
          f"稠密 {rmse(X_ref[tr, tc], tv):.4f}")

    # 3) ALS 单行闭式解（用同一次更新中的 V）
    al = ALS(rank=4, lam=0.5, init="spectral", max_sweeps=1)
    U0, V0 = al._init_factors(A)
    P = pattern(A)
    U1 = al._update(A, P, V0)
    V0 = V0.astype(np.float64)
    i = 7
    idx = A.indices[A.indptr[i]:A.indptr[i + 1]]
    vals = A.data[A.indptr[i]:A.indptr[i + 1]].astype(np.float64)
    G = V0[idx].T @ V0[idx] + 0.5 * np.eye(4)
    u_ls = np.linalg.solve(G, V0[idx].T @ vals)
    print(f"[3] ALS 闭式解 vs 显式最小二乘 max 差: "
          f"{np.max(np.abs(U1[i].astype(np.float64) - u_ls)):.2e}  "
          f"(‖u‖={np.linalg.norm(u_ls):.2f})")

    # 4) obs_values
    x = obs_values(U1, np.ones(4, np.float32), al._init_factors(A)[1], rows[:500], cols[:500])
    ref = np.einsum("ij,ij->i", U1[rows[:500]], al._init_factors(A)[1][cols[:500]].astype(np.float32))
    print(f"[4] obs_values max 差: {np.max(np.abs(x - ref)):.2e}")

    # 5) ScaledGD：与稠密显式梯度单步对照 + 可逆变换协变性 + GD 消融
    print("\n[5] ScaledGD 正确性")
    p_obs = A.nnz / (m * n)
    eta = 0.2
    Ad = A.toarray()

    def dense_step(W, H, scaled=True, s1_hat=None):
        S = np.where(mask, W @ H.T - Ad, 0.0)
        GW, GH = S @ H / p_obs, S.T @ W / p_obs
        if scaled:
            dW = np.linalg.solve(H.T @ H, GW.T).T
            dH = np.linalg.solve(W.T @ W, GH.T).T
            return W - eta * dW, H - eta * dH
        return W - eta / s1_hat * GW, H - eta / s1_hat * GH

    sg = ScaledGD(rank=4, eta=eta, max_iter=1, init_scale=0.3)
    W0, H0 = sg._init_factors(A, p_obs)
    (W1, H1) = dense_step(W0.astype(np.float64), H0.astype(np.float64), True)
    out = ScaledGD(rank=4, eta=eta, max_iter=1, init_scale=0.3).fit(A)
    X_op = out.W.astype(np.float64) @ out.H.astype(np.float64).T
    X_ref = W1 @ H1.T
    rel = np.linalg.norm(X_op - X_ref) / np.linalg.norm(X_ref)
    print(f"    单步 vs 稠密显式梯度: 相对差 {rel:.2e}  (p={p_obs:.3f}, η={eta})")

    # 协变性：W→WS, H→HS^{-T} 不改变 WHᵀ，且 ScaledGD 的一步也应几乎相同
    rng = np.random.default_rng(7)
    T = np.eye(4) + 0.3 * rng.standard_normal((4, 4))
    Ti = np.linalg.inv(T)
    # 在变换后的点上用稠密参考实现做对照（fit 无法注入初值）
    W1t, H1t = dense_step(W0.astype(np.float64) @ T,
                          H0.astype(np.float64) @ Ti.T, True)
    rel_cov = np.linalg.norm(W1t @ H1t.T - X_ref) / np.linalg.norm(X_ref)
    print(f"    可逆变换协变性 (W S, H S^-T): X₁ 相对差 {rel_cov:.2e}")

    gd = ScaledGD(rank=4, eta=eta, max_iter=1, init_scale=0.3,
                  precond=False).fit(A)
    W1g, H1g = dense_step(W0.astype(np.float64), H0.astype(np.float64),
                          False, s1_hat=gd.s1_hat)
    # 归一化步长使用 σ̂₁ = σ₁(p^{-1}P_Ω(A))，与类中 s1_hat 一致
    rel_gd = np.linalg.norm(gd.W.astype(np.float64) @ gd.H.astype(np.float64).T
                            - W1g @ H1g.T) / np.linalg.norm(W1g @ H1g.T)
    print(f"    GD 消融单步 vs 稠密显式梯度: 相对差 {rel_gd:.2e}")

    # 6) 记账对齐性：history 的 obj/train_rmse 与 test_rmse 必须对应同一（更新后）参数状态
    print("\n[6] ScaledGD/GD 迭代记录、停机判据与最终预测的一致性")
    rank6, lam6 = 4, 1.5
    ones4 = np.ones(rank6, np.float32)
    ok = True

    def check_final(model, tag):
        nonlocal ok
        pred_obs = obs_values(model.W, ones4, model.H, rows, cols)
        tr_ind = rmse(pred_obs, A.data)
        d = (pred_obs - A.data).astype(np.float64)
        obj_ind = (0.5 / p_obs * float(np.sum(d ** 2))
                   + 0.5 * model.lam * (float((model.W.astype(np.float64) ** 2).sum())
                                        + float((model.H.astype(np.float64) ** 2).sum())))
        rec = model.history[-1]
        d_tr = abs(rec["train_rmse"] - tr_ind)
        d_obj = abs(rec["obj"] - obj_ind) / abs(obj_ind)
        # 末次记录的 test_rmse 与用最终 (W,H) 重新预测的测试 RMSE 一致
        tp = model.predict(tr, tc)
        d_te = abs(rec["test_rmse"] - rmse(tp, tv))
        # predict(clip=False) 与 obs_values 独立计算逐位一致
        d_pr = float(np.max(np.abs(model.predict(rows[:2000], cols[:2000], clip=False)
                                   - obs_values(model.W, ones4, model.H,
                                                rows[:2000], cols[:2000]))))
        print(f"    [{tag}] 末次 train_rmse 记录/独立复算 = {rec['train_rmse']:.6f}/{tr_ind:.6f} "
              f"(差 {d_tr:.1e}); obj 相对差 {d_obj:.1e}; "
              f"test_rmse 记录/复算差 {d_te:.1e}; predict(clip=False) 与 obs_values 差 {d_pr:.1e}")
        ok = ok and d_tr < 1e-6 and d_obj < 1e-10 and d_te < 1e-9 and d_pr == 0.0

    # 6a) 固定迭代预算（含预条件 + 缩放投影）：初值 RMSE 与末次记录
    sg6 = ScaledGD(rank=rank6, eta=0.2, lam=lam6, max_iter=6, tol=0.0,
                   init_scale=0.066, proj_radius=1.05, test=test).fit(A)
    W0, H0 = sg6._init_factors(A, p_obs)
    Sh0 = sg6._sqrtm_psd(H0.T @ H0)
    Sw0 = sg6._sqrtm_psd(W0.T @ W0)
    B0 = 1.05 * max(np.sqrt(m) * np.linalg.norm(W0 @ Sh0, axis=1).max(),
                    np.sqrt(n) * np.linalg.norm(H0 @ Sw0, axis=1).max())
    W0, H0 = sg6._project(W0, H0, B0)
    init_ind = rmse(obs_values(W0, ones4, H0, rows, cols), A.data)
    d_init = abs(sg6.init_train_rmse - init_ind)
    print(f"    [6a] init_train_rmse 记录/初值因子复算 = {sg6.init_train_rmse:.6f}/{init_ind:.6f} "
          f"(差 {d_init:.1e}); history 长度 {len(sg6.history)}")
    ok = ok and d_init < 1e-6 and len(sg6.history) == 6
    check_final(sg6, "6a precond+proj")

    # 6b) 松阈值触发提前停机：n_iter 应等于记录的目标值序列首次满足判据的迭代号
    tol6, T6 = 0.01, 80
    sg6b = ScaledGD(rank=rank6, eta=0.2, lam=lam6, max_iter=T6, tol=tol6,
                    init_scale=0.066, test=test).fit(A)
    objs = [h["obj"] for h in sg6b.history]
    first = next((t for t in range(2, len(objs) + 1)
                  if abs(objs[t - 2] - objs[t - 1]) <= tol6 * abs(objs[t - 2])), None)
    print(f"    [6b] tol={tol6}: n_iter={sg6b.n_iter} (max_iter={T6}), "
          f"记录目标值序列首次满足判据的迭代号={first}")
    ok = ok and sg6b.n_iter < T6 and sg6b.n_iter == first and len(objs) == sg6b.n_iter
    check_final(sg6b, "6b early-stop")

    # 6c) GD 消融（无预条件，步长按 σ̂1 归一化）的同一组对齐性检查
    gd6 = ScaledGD(rank=rank6, eta=0.3, lam=lam6, max_iter=5, tol=0.0,
                   init_scale=0.066, proj_radius=1.05, precond=False,
                   test=test).fit(A)
    check_final(gd6, "6c GD")

    print(f"    => 对齐性校验: {'全部通过' if ok else '存在不一致'}")
    if not ok:
        raise AssertionError("ScaledGD 记账对齐性校验未通过")


if __name__ == "__main__":
    main()
