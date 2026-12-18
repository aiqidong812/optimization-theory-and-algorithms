"""交付前核对：折覆盖、均值/标准差、表格与宏是否与结果 JSON 一致。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from mc.data import ROOT

RUNS = ROOT / "results" / "runs"
TAB = ROOT / "results" / "tables"
TEX = ROOT / "report" / "tex"


def load():
    out = []
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "test_rmse" in d:
            out.append(d)
    return out


def main():
    runs = load()
    print(f"结果文件数: {len(runs)}")
    groups = {}
    for d in runs:
        key = (d["method"], d.get("rank"), round(d.get("alpha", -1), 4),
               d.get("init", "spectral"), d.get("eta"), d.get("lam"),
               d.get("init_scale"), d.get("proj_radius"))
        groups.setdefault(key, []).append(d)
    ok = True
    for key, v in sorted(groups.items(), key=lambda t: str(t[0])):
        folds = sorted(d["fold"] for d in v)
        rms = [d["test_rmse"] for d in v]
        print(f"  {key}: folds={folds} mean={np.mean(rms):.4f} "
              f"std={np.std(rms, ddof=1) if len(rms) > 1 else float('nan'):.4f} "
              f"n={len(v)}")
        if len(v) not in (1, 5):
            ok = False
            print("    [warn] 折数既不是 1 也不是 5")

    macros = (TEX / "macros.tex").read_text(encoding="utf-8")
    vals = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", macros))
    print("\nmacros:", {k: v for k, v in vals.items() if k.startswith("Test") or k.startswith("Time")})

    tab = (TAB / "tab_main.tex").read_text(encoding="utf-8")
    nums = re.findall(r"0\.\d{4}", tab)
    print("tab_main 中出现的四位小数:", sorted(set(nums)))
    for name in ("tab_grid", "tab_init", "tab_sgdgrid", "tab_ablation",
                 "tab_illcond"):
        p = TAB / f"{name}.tex"
        print(f"{name}.tex: {'OK' if p.exists() else '缺失'} "
              f"{p.stat().st_size if p.exists() else 0} bytes")
        if not p.exists():
            ok = False

    for name in ("fig_convergence", "fig_hyper", "fig_cv", "fig_time",
                 "fig_spectrum", "fig_scaledgd", "fig_illcond"):
        p = ROOT / "figures" / f"{name}.pdf"
        print(f"{name}.pdf: {'OK' if p.exists() else '缺失'} "
              f"{p.stat().st_size if p.exists() else 0} bytes")
    print("\n整体:", "OK" if ok else "需要检查")
    return ok


if __name__ == "__main__":
    main()
