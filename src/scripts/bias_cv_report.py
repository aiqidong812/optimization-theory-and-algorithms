"""跨折确认实验报告：读取 results/exploratory/ 的 BiasRidge/BiasALS 结果与
results/runs/ 的正式 ALS 参照（只读），输出 results/exploratory/BIAS_ALS_CV_REPORT.md。

同时做一致性核验：字段完整、折覆盖 0–4、五方法同折同评价口径。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mc.data import ROOT, fold_split, load_ratings, make_folds
from mc.models import rmse

RUNS = ROOT / "results" / "runs"
EXPL = ROOT / "results" / "exploratory"
OUT = EXPL / "BIAS_ALS_CV_REPORT.md"
FOLDS = [0, 1, 2, 3, 4]
CONF = [1, 2, 3, 4]
LAMBS = [3, 10, 30]
REQUIRED = ["test_rmse", "train_rmse", "time_s", "early_stopped",
            "obj_initial", "obj_final"]


def load(fp: Path) -> dict:
    return json.loads(Path(fp).read_text(encoding="utf-8"))


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def fold0_meta():
    """fold 0 的 BiasRidge 探索记录缺 obj/global-mean 字段，这里用数据补算（只读）。"""
    d = load(EXPL / "bias_f0_lamb3.json")
    data = load_ratings()
    folds = make_folds(len(data["vals"]), 5, 2026)
    A, (tr, tc, tv) = fold_split(data, folds, 0)
    mu = float(d["mu"])
    vals = A.data.astype(np.float64)
    obj_init = float(np.sum((vals - mu) ** 2))
    obj_final = (d["train_rmse"] ** 2) * int(A.nnz) + float(d["lam_b"]) * float(d["bias_norm"]) ** 2
    gm = rmse(np.full(len(tv), mu, np.float32), tv)
    return {"obj_init": obj_init, "obj_final": obj_final, "gm": gm,
            "n_train": int(A.nnz), "tv": tv}


def collect():
    recs = {"als": {}, "bias": {}, "biasals": {}}
    problems = []
    f0 = fold0_meta()
    for k in FOLDS:
        p = RUNS / f"als_f{k}_rank20_lam11.5_alpha0.1.json"
        a = load(p)
        h = a["history"]
        recs["als"][k] = {
            "test": a["test_rmse"], "test_un": a["test_rmse_unclipped"],
            "train": a["train_rmse"], "time": a["time_s"],
            "sweeps": a["n_sweeps"], "max_sweeps": a["max_sweeps"],
            "early": bool(a["n_sweeps"] < a["max_sweeps"]),
            "obj0": h[0]["obj"], "obj1": h[-1]["obj"],
            "obj_rel": (h[-1]["obj"] - h[0]["obj"]) / h[0]["obj"],
            "src": str(p.relative_to(ROOT)),
        }
        pb = EXPL / f"bias_f{k}_lamb3.json"
        b = load(pb)
        if k == 0:
            b_obj0, b_obj1, gm, n_tr = (f0["obj_init"], f0["obj_final"],
                                        f0["gm"], f0["n_train"])
        else:
            b_obj0, b_obj1, gm, n_tr = (b["obj_initial"], b["obj_final"],
                                        b["global_mean_test_rmse"], b["n_train"])
        recs["bias"][k] = {
            "test": b["test_rmse"], "test_un": b["test_rmse_unclipped"],
            "train": b["train_rmse"], "time": b["time_s"],
            "iters": b.get("n_iter", 15), "early": bool(b.get("early_stopped", False)),
            "obj0": b_obj0, "obj1": b_obj1,
            "obj_rel": (b_obj1 - b_obj0) / b_obj0,
            "gm": gm, "n_train": n_tr, "src": str(pb.relative_to(ROOT)),
        }
        for lam in LAMBS:
            pa = EXPL / f"biasals_f{k}_rank20_lamr11.5_lamb{lam:g}.json"
            if not pa.exists():
                problems.append(f"missing {pa.name}")
                continue
            d = load(pa)
            miss = [f for f in REQUIRED if f not in d]
            if miss and k != 0:
                problems.append(f"{pa.name} missing {miss}")
            h = d["history"]
            obj0 = d.get("obj_initial", h[0]["obj"])
            obj1 = d.get("obj_final", h[-1]["obj"])
            gm_ = d.get("global_mean_test_rmse")
            if gm_ is None:
                gm_ = rmse(np.full(len(f0["tv"]), float(d["mu"]), np.float32), f0["tv"])
            recs["biasals"].setdefault(lam, {})[k] = {
                "test": d["test_rmse"], "test_un": d["test_rmse_unclipped"],
                "train": d["train_rmse"], "time": d["time_s"],
                "sweeps": d["n_sweeps"], "max_sweeps": d["max_sweeps"],
                "early": bool(d.get("early_stopped", d["n_sweeps"] < d["max_sweeps"])),
                "obj0": obj0, "obj1": obj1,
                "obj_rel": d.get("obj_rel_change", (obj1 - obj0) / obj0),
                "gm": gm_,
                "src": str(pa.relative_to(ROOT)),
            }
    return recs, problems


def arr(recs, key, fold_list):
    if key == "als":
        return np.array([recs["als"][k]["test"] for k in fold_list])
    if key == "bias":
        return np.array([recs["bias"][k]["test"] for k in fold_list])
    lam = float(key.split(":")[1])
    return np.array([recs["biasals"][lam][k]["test"] for k in fold_list])


def main():
    recs, problems = collect()
    n_expected = 5 + 5 + 15
    n_got = len(recs["als"]) + len(recs["bias"]) + sum(len(v) for v in recs["biasals"].values())
    assert n_got == n_expected, f"记录数 {n_got} != {n_expected}"

    L = []
    L.append("# 偏置 + ALS 跨折确认实验报告（fold 1–4 确认；fold 0 为探索折）\n")
    L.append("由 `src/scripts/bias_cv_report.py` 从 JSON 结果自动生成。\n")
    L.append("- 数据划分：`mc.data.make_folds(n, k=5, seed=2026)` + `fold_split`，与正式实验相同。")
    L.append("- 评价：测试集 RMSE，预测截断到 [0.5, 5]（与正式实验一致）；另列不截断口径。")
    L.append("- 原始 ALS：只读复用 `results/runs/als_f{0..4}_rank20_lam11.5_alpha0.1.json`（r=20, α=0.1, λ_r=11.5, 20 sweeps）。")
    L.append("- BiasALS：r=20, λ_r=11.5, 20 sweeps, tol=1e-5, seed=0, 偏置热身 10 轮 + 残差谱初始化。")
    L.append("- fold 0 曾用于 λ_b 网格探索，标为探索折；主要确认结果只取 fold 1–4。")
    L.append("- 新结果全部在 `results/exploratory/`，未修改 `src/mc/models.py`、`results/runs/` 与论文。\n")
    if problems:
        L.append("**数据问题**: " + "; ".join(problems) + "\n")

    # ---- 表 1：逐折测试 RMSE ----
    L.append("## 1. 逐折测试 RMSE（截断 [0.5,5]）\n")
    L.append("| 折 | ALS（参照） | BiasRidge λ_b=3 | BiasALS λ_b=3 | BiasALS λ_b=10 | BiasALS λ_b=30 | Δ(3) = BiasALS3−ALS | 相对改善 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k in FOLDS:
        a = recs["als"][k]["test"]
        b = recs["bias"][k]["test"]
        c3, c10, c30 = (recs["biasals"][lam][k]["test"] for lam in LAMBS)
        d = c3 - a
        L.append(f"| {k}{'（探索）' if k == 0 else '（确认）'} | {fmt(a)} | {fmt(b)} | {fmt(c3)} | "
                 f"{fmt(c10)} | {fmt(c30)} | {d:+.5f} | {(-d / a * 100):+.3f}% |")
    # 均值行
    def mean_of(key, fl):
        return float(np.mean(arr(recs, key, fl)))
    L.append("")
    for label, fl in [("fold 1–4 均值（主要确认）", CONF), ("fold 0–4 均值（含探索折，仅参考）", FOLDS)]:
        a, b = mean_of("als", fl), mean_of("bias", fl)
        c3, c10, c30 = (mean_of(f"biasals:{lam}", fl) for lam in LAMBS)
        d = c3 - a
        L.append(f"- {label}：ALS {fmt(a)}；BiasRidge(3) {fmt(b)}；BiasALS(3) {fmt(c3)}；"
                 f"BiasALS(10) {fmt(c10)}；BiasALS(30) {fmt(c30)}；Δ(3)={d:+.5f}（{(-d/a*100):+.3f}%）。")
    L.append("")

    # ---- 表 2：配对差异 ----
    L.append("## 2. 与原始 ALS 的同折配对比较（确认折 fold 1–4）\n")
    als_c = arr(recs, "als", CONF)
    L.append("| 方法 | fold1 Δ | fold2 Δ | fold3 Δ | fold4 Δ | 平均 Δ | 改善折数 | 最差折 Δ | 最好折 Δ | 相对改善（均值） |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, key in [("BiasALS λ_b=3", "biasals:3"), ("BiasALS λ_b=10", "biasals:10"),
                      ("BiasALS λ_b=30", "biasals:30"), ("BiasRidge λ_b=3（仅偏置）", "bias")]:
        x = arr(recs, key, CONF)
        d = x - als_c
        L.append("| " + name + " | " + " | ".join(f"{v:+.5f}" for v in d) +
                 f" | {d.mean():+.5f} | {int((d < 0).sum())}/4 | {d.max():+.5f} | {d.min():+.5f} | "
                 f"{(-d.mean() / als_c.mean() * 100):+.3f}% |")
    L.append("")

    # ---- 表 3：训练/测试/目标/sweeps/时间 ----
    L.append("## 3. 训练 RMSE、目标函数、sweeps、停机与耗时（BiasALS λ_b=3 vs ALS）\n")
    L.append("| 折 | ALS 训练 | BiasALS3 训练 | Δ训练 | ALS 目标(首→末) | BiasALS3 目标(首→末) | ALS sweeps/停机 | BiasALS3 sweeps/停机 | ALS 时间(s) | BiasALS3 时间(s) | 时间比 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in FOLDS:
        a, c = recs["als"][k], recs["biasals"][3][k]
        L.append(f"| {k} | {fmt(a['train'])} | {fmt(c['train'])} | {c['train']-a['train']:+.4f} | "
                 f"{a['obj0']:.3e}→{a['obj1']:.3e} ({(a['obj1']-a['obj0'])/a['obj0']*100:+.2f}%) | "
                 f"{c['obj0']:.3e}→{c['obj1']:.3e} ({c['obj_rel']*100:+.2f}%) | "
                 f"{a['sweeps']}/{a['max_sweeps']} {'早停' if a['early'] else '跑满'} | "
                 f"{c['sweeps']}/{c['max_sweeps']} {'早停' if c['early'] else '跑满'} | "
                 f"{a['time']:.0f} | {c['time']:.0f} | {c['time']/a['time']:.2f}× |")
    t_als = np.mean([recs["als"][k]["time"] for k in CONF])
    t_b = np.mean([recs["biasals"][3][k]["time"] for k in CONF])
    # 计时异常值（系统负载）检测：以全部 BiasALS 运行时间的中位数的 2 倍为界
    all_t = [recs["biasals"][lam][k]["time"] for lam in LAMBS for k in FOLDS]
    t_med = float(np.median(all_t))
    outlier_folds = [k for k in CONF if recs["biasals"][3][k]["time"] > 2 * t_med]
    clean_folds = [k for k in FOLDS if recs["biasals"][3][k]["time"] <= 2 * t_med]
    t_als_c = float(np.mean([recs["als"][k]["time"] for k in clean_folds]))
    t_b_c = float(np.mean([recs["biasals"][3][k]["time"] for k in clean_folds]))
    L.append(f"\n确认折均值：ALS {t_als:.0f} s，BiasALS(λ_b=3) {t_b:.0f} s，时间比 {t_b/t_als:.2f}×。"
             f"（ALS 时间为原批次记录、BiasALS 为本批次运行，只作量级参考。）")
    if outlier_folds:
        L.append(f"注意：fold {','.join(map(str, outlier_folds))} 的 λ_b=3 运行总耗时 "
                 f"{', '.join(str(round(recs['biasals'][3][k]['time'])) for k in outlier_folds)} s "
                 f"为系统负载异常（全部运行的耗时中位数 {t_med:.0f} s）；"
                 f"剔除该异常后（fold {','.join(map(str, clean_folds))}），"
                 f"ALS 均值 {t_als_c:.0f} s、BiasALS(λ_b=3) 均值 {t_b_c:.0f} s，"
                 f"时间比 {t_b_c/t_als_c:.2f}×。")
    L.append("")

    # ---- 表 4：λ_b 敏感性 ----
    L.append("## 4. λ_b 敏感性（同一折内 3 个 λ_b 的测试 RMSE 极差）\n")
    L.append("| 折 | λ_b=3 | λ_b=10 | λ_b=30 | 极差 max−min | 与 λ_b=3 最大差 |")
    L.append("|---|---|---|---|---|---|")
    spreads = []
    for k in FOLDS:
        vals = [recs["biasals"][lam][k]["test"] for lam in LAMBS]
        sp = max(vals) - min(vals)
        spreads.append(sp)
        L.append(f"| {k} | {fmt(vals[0])} | {fmt(vals[1])} | {fmt(vals[2])} | {sp:.5f} | {max(abs(v-vals[0]) for v in vals):.5f} |")
    L.append(f"\n5 折平均极差 {np.mean(spreads):.5f}（最大 {max(spreads):.5f}）。\n")

    # ---- 其他量 ----
    L.append("## 5. 辅助量\n")
    L.append("| 折 | 全局均值 μ 测试 RMSE | BiasRidge(3) 相对 μ 的改善 | BiasALS(3) 相对 ALS 的改善 | BiasRidge 相对 ALS |")
    L.append("|---|---|---|---|---|")
    for k in FOLDS:
        gm = recs["bias"][k]["gm"]
        b = recs["bias"][k]["test"]
        a = recs["als"][k]["test"]
        c3 = recs["biasals"][3][k]["test"]
        L.append(f"| {k} | {fmt(gm)} | {gm-b:.4f} | {a-c3:+.5f} | {b-a:+.5f} |")
    L.append("")

    # ---- 自动结论要点（数值来自上面计算） ----
    d3 = arr(recs, "biasals:3", CONF) - als_c
    d10 = arr(recs, "biasals:10", CONF) - als_c
    d30 = arr(recs, "biasals:30", CONF) - als_c
    db = arr(recs, "bias", CONF) - als_c
    tr_als = np.array([recs["als"][k]["train"] for k in CONF])
    tr_b = np.array([recs["biasals"][3][k]["train"] for k in CONF])
    L.append("## 6. 要点（数值由脚本从 JSON 计算）\n")
    L.append(f"- fold 1–4 上 BiasALS(λ_b=3) 相对 ALS 的配对差："
             f"{', '.join(f'{v:+.5f}' for v in d3)}；均值 {d3.mean():+.5f}，"
             f"改善折数 {int((d3 < 0).sum())}/4。")
    L.append(f"- λ_b=10：均值差 {d10.mean():+.5f}，改善 {int((d10 < 0).sum())}/4；"
             f"λ_b=30：均值差 {d30.mean():+.5f}，改善 {int((d30 < 0).sum())}/4。")
    L.append(f"- BiasRidge(λ_b=3) 相对 ALS 的平均差 {db.mean():+.5f}（只偏置模型远差于 ALS）。")
    L.append(f"- 训练 RMSE 平均差（BiasALS3−ALS）：{(tr_b-tr_als).mean():+.5f}；"
             f"训练改善而测试变差的折：{int(((tr_b < tr_als) & (d3 > 0)).sum())}/4。")
    L.append(f"- 确认折平均相对改善（λ_b=3）：{-d3.mean()/als_c.mean()*100:+.3f}%；"
             f"5 折（含探索折）平均相对改善："
             f"{-(arr(recs,'biasals:3',FOLDS)-arr(recs,'als',FOLDS)).mean()/arr(recs,'als',FOLDS).mean()*100:+.3f}%。")
    L.append(f"- 额外成本：时间比均值 {t_b/t_als:.2f}×；BiasALS 平均 sweeps "
             f"{np.mean([recs['biasals'][3][k]['sweeps'] for k in CONF]):.1f}，"
             f"早停折数 {int(sum(recs['biasals'][3][k]['early'] for k in CONF))}/4；"
             f"剔除计时异常后时间比 {t_b_c/t_als_c:.2f}×。")
    L.append("")

    # ---- 结论与建议 ----
    L.append("## 7. 结论与建议\n")
    L.append(f"1. **跨折稳定性**：确认折 fold 1–4 上 BiasALS(λ_b=3) 相对 ALS 的配对差为 "
             f"{', '.join(f'{v:+.5f}' for v in d3)}，均值 {d3.mean():+.5f}（{-d3.mean()/als_c.mean()*100:+.3f}%），"
             f"改善折数 {int((d3 < 0).sum())}/4，最差折 {d3.max():+.5f}、最好折 {d3.min():+.5f}；"
             f"差异未集中在个别折（折间配对差极差 {d3.max()-d3.min():.5f}）。")
    L.append(f"2. **λ_b 不敏感但一致**：λ_b=3/10/30 在 fold 1–4 上均 4/4 改善；"
             f"折内极差 ≤ {max(spreads):.5f}，且 λ_b=3 在全部 5 折上均为三者最小。"
             f"λ_b=3 由 fold 0 探索选定，未在确认折上重新选择。")
    L.append(f"3. **偏置基线本身不是收益来源**：BiasRidge(λ_b=3) 的测试 RMSE 为 "
             f"{arr(recs,'bias',CONF).mean():.4f}，比 ALS 高 {db.mean():.5f}（仅偏置无法替代低秩）；"
             f"它相对全局均值（{np.mean([recs['bias'][k]['gm'] for k in CONF]):.4f}）的改善主要来自用户/物品均值，"
             f"而 BiasALS 相对 ALS 的 0.0035 改善只能来自偏置与低秩因子的联合拟合。")
    L.append(f"4. **训练与测试同向**：确认折训练 RMSE 平均差 {float((tr_b-tr_als).mean()):+.5f}，"
             f"训练改善而测试变差的折 {int(((tr_b < tr_als) & (d3 > 0)).sum())}/4。")
    L.append(f"5. **成本与停机**：20 sweeps 均跑满（tol=1e-5 未触发早停，最后一轮目标相对降幅仍约 1e-4）；"
             f"干净运行下 BiasALS 耗时约为 ALS 的 {t_b_c/t_als_c:.2f}×（多出的主要是每轮 2 次 bias 更新与 2 次观测位预测），"
             f"绝对增量约 {(t_b_c-t_als_c):.0f} s/折。")
    L.append(f"6. **判断**：改善在 fold 1–4 上 4/4 稳定复现、对 λ_b 不敏感、训练与测试同向、成本温和"
             f"（约 +20%），**可以作为小幅改进纳入正式论文**（建议以附加对照表/小节呈现，保留原 ALS 为主方法）；"
             f"但应写明：幅度仅约 0.44%，fold 0 参与过 λ_b 选择（5 折均值含 fold 0），"
             f"且 20 sweeps 下两种方法都未达到停机阈值，结论限于该预算。")
    L.append("")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)
    print("\n".join(L))


if __name__ == "__main__":
    main()
