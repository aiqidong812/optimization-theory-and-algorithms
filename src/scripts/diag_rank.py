"""诊断：不同秩的截断 SVD（谱近似）在测试集上的 RMSE 与核范数。

用途：判断"RMSE 最优解"大致需要的秩与核范数量级，从而给 λ 网格定标。
"""
import time

import numpy as np

from mc.data import fold_split, load_ratings, make_folds
from mc.linalg import obs_values, rand_svd, sparse_op
from mc.models import rmse

data = load_ratings()
folds = make_folds(len(data["vals"]), 5, 2026)
A, test = fold_split(data, folds, 0)
tr, tc, tv = test

for k in (5, 10, 20, 40, 80, 160):
    t = time.time()
    U, s, V = rand_svd(sparse_op(A), k=k, p=15, q=3,
                       rng=np.random.default_rng(0))
    nuc = float(s.sum())
    pred = np.clip(obs_values(U, s, V, tr, tc), 0.5, 5.0)
    # 训练集 RMSE
    from mc.linalg import csr_rows
    rows, cols = csr_rows(A), A.indices
    ptr = obs_values(U, s, V, rows, cols)
    print(f"k={k:3d}  test_rmse={rmse(pred, tv):.4f}  "
          f"train_rmse={rmse(np.clip(ptr,0.5,5), A.data):.4f}  "
          f"nuclear={nuc:.0f}  sigma_k={s[-1]:.0f}  ({time.time()-t:.0f}s)",
          flush=True)
