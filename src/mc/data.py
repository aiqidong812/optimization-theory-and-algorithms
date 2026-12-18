"""MovieLens 数据读取、索引编码与 5 折划分。

所有脚本共用，保证折划分、矩阵形状完全一致（可复现）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "ml-20m"


def load_ratings(raw: Path = RAW) -> dict:
    """读取 ratings.csv，返回整型编码后的数组（缓存为 npz）。"""
    cache = DATA / "cache_ratings.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {
            "rows": z["rows"], "cols": z["cols"], "vals": z["vals"],
            "n_users": int(z["n_users"]), "n_items": int(z["n_items"]),
            "user_ids": z["user_ids"], "item_ids": z["item_ids"],
        }

    df = pd.read_csv(
        raw / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
    )
    ucat = pd.Categorical(df["userId"])
    icat = pd.Categorical(df["movieId"])
    rows = np.asarray(ucat.codes, dtype=np.int32)
    cols = np.asarray(icat.codes, dtype=np.int32)
    vals = df["rating"].to_numpy(np.float32)
    out = {
        "rows": rows, "cols": cols, "vals": vals,
        "n_users": len(ucat.categories), "n_items": len(icat.categories),
        "user_ids": np.asarray(ucat.categories, dtype=np.int64),
        "item_ids": np.asarray(icat.categories, dtype=np.int64),
    }
    DATA.mkdir(exist_ok=True)
    np.savez(cache, **out)
    return out


def make_folds(n: int, k: int = 5, seed: int = 2026) -> np.ndarray:
    """随机把 n 条评分等分为 k 折（返回每条评分的折号）。"""
    cache = DATA / f"folds_{k}_{seed}.npy"
    if cache.exists():
        f = np.load(cache)
        if f.shape[0] == n:
            return f
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    f = np.empty(n, dtype=np.int8)
    f[perm] = (np.arange(n) % k).astype(np.int8)
    np.save(cache, f)
    return f


def fold_split(data: dict, folds: np.ndarray, k: int):
    """返回 (训练集稀疏矩阵, 测试集 (rows, cols, vals))。"""
    m, n = data["n_users"], data["n_items"]
    tr = folds != k
    A = sp.csr_matrix(
        (data["vals"][tr], (data["rows"][tr], data["cols"][tr])), shape=(m, n)
    )
    A.sum_duplicates()
    te = ~tr
    return A, (data["rows"][te], data["cols"][te], data["vals"][te])


def pattern(A: sp.csr_matrix) -> sp.csr_matrix:
    """观测位置指示矩阵（1 表示已观测），float32 便于快速 matmul。"""
    P = A.copy()
    P.data = np.ones_like(P.data)
    return P


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
