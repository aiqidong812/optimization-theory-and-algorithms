"""汇总 results/runs/*.json 为 CSV 表格（CV 结果、超参网格）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mc.data import ROOT

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results"


def load_all() -> pd.DataFrame:
    rows = []
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "test_rmse" not in d:
            continue
        rows.append({
            "file": p.name, "method": d["method"], "fold": d["fold"],
            "rank": d.get("rank"), "lam": d.get("lam"), "alpha": d.get("alpha"),
            "init": d.get("init", "-"), "eta": d.get("eta"),
            "init_scale": d.get("init_scale"), "proj_radius": d.get("proj_radius"),
            "max_iter": d.get("max_iter"), "max_sweeps": d.get("max_sweeps"),
            "test_rmse": d["test_rmse"], "test_mae": d["test_mae"],
            "train_rmse": d["train_rmse"],
            "n_iter_sweep": d.get("eff_rank", d.get("n_sweeps", d.get("n_iter"))),
            "time_s": d["time_s"],
        })
    return pd.DataFrame(rows)


def main():
    df = load_all()
    if df.empty:
        print("no runs")
        return
    df = df.sort_values(["method", "fold", "test_rmse"])
    df.to_csv(OUT / "summary_all.csv", index=False, encoding="utf-8-sig")
    print(df[["method", "fold", "rank", "lam", "alpha", "init",
              "test_rmse", "test_mae", "train_rmse", "time_s"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    cv = df[df["rank"].notna() | (df["method"] == "bias")].copy()
    if not cv.empty:
        for col in ("eta", "init_scale", "proj_radius", "lam", "alpha", "rank"):
            cv[col] = cv[col].fillna("-")
        piv = cv.pivot_table(index=["method", "rank", "lam", "alpha", "init",
                                    "eta", "init_scale", "proj_radius"],
                             columns="fold", values="test_rmse")
        piv["mean"] = piv.mean(axis=1)
        piv["std"] = piv.std(axis=1)
        piv.to_csv(OUT / "cv_table.csv", encoding="utf-8-sig")
        print("\n== CV 汇总 ==")
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
