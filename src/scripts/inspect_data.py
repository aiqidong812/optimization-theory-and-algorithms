"""数据体检：条数核对、重复对检查、矩阵密度、前若干奇异值、单次迭代耗时。"""
import time

import numpy as np
import scipy.sparse as sp

from mc.data import RAW, fold_split, load_ratings, make_folds, pattern
from mc.linalg import rand_svd, sparse_op
from mc.models import lambda_max

t0 = time.time()
data = load_ratings()
r, c, v = data["rows"], data["cols"], data["vals"]
m, n = data["n_users"], data["n_items"]
print(f"ratings={len(v)} users={m} items={n} density={len(v)/(m*n):.4%}")
print(f"rating min/max/mean = {v.min()}/{v.max()}/{v.mean():.4f}  (load {time.time()-t0:.1f}s)")

# 重复 (user,item) 对
key = r.astype(np.int64) * n + c
uniq = np.unique(key)
print(f"unique (user,item) pairs = {len(uniq)}  duplicates = {len(v)-len(uniq)}")
del key, uniq

folds = make_folds(len(v), 5, 2026)
print("fold sizes:", np.bincount(folds).tolist())

A, test = fold_split(data, folds, 0)
print(f"A_train nnz={A.nnz}  test nnz={len(test[2])}")

# 谱：前 60 个奇异值（q=3, p=30 相对精确）
t = time.time()
U, s, V = rand_svd(sparse_op(A), k=60, p=30, q=3)
print("top-60 sigma (first 20):", np.round(s[:20], 2))
print("sigma 20..60:", np.round(s[20:60], 2))
print(f"rand_svd(k=60,p=30,q=3) time {time.time()-t:.1f}s")
print(f"lambda_max = {lambda_max(A):.2f}")

# 单次矩阵乘耗时（16M nnz）
x = np.random.rand(n, 60).astype(np.float32)
t = time.time()
for _ in range(3):
    y = A @ x
print(f"CSR matvec (16M nnz x 60 cols): {(time.time()-t)/3:.2f}s")

# 非凸 ALS 单侧更新耗时
from mc.models import ALS
al = ALS(rank=20, lam=10.0)
Uf, Vf = al._init_factors(A)
P = pattern(A)
t = time.time()
Unew = al._update(A, P, Vf)
print(f"ALS one-side update r=20: {time.time()-t:.1f}s")
