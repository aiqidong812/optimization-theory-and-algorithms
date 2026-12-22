# 修订前的 ScaledGD / GD 结果归档（pre-fix）

本目录 `runs/` 保存 18 个 ScaledGD / GD 运行的原始 JSON（2026-12 修订前生成），
仅作溯源与前后对照，**不参与** `scripts/summarize.py`、`scripts/verify_results.py`、
`scripts/make_tables.py`、`scripts/make_figures.py` 的汇总（这些脚本只读取 `results/runs/*.json`）。

归档原因：修订前 `src/mc/models.py` 的 `ScaledGD.fit` 存在记账错位——
每次迭代的 `pred/resid` 取更新前的参数，而 `rel_err`、`test_rmse` 取更新后的参数，
导致 `history[*]["obj"]`（更新前残差 + 更新后正则项）、`history[*]["train_rmse"]`
（更新前模型）与同一行的 `test_rmse`（更新后模型）不对齐，顶层 `train_rmse`
滞后一次迭代。

对结果的影响（已在修订时逐一核对）：

- 18 个运行全部 `n_iter == max_iter`，停机判据从未触发；梯度与更新只依赖更新前的
  `pred/resid`，因此更新轨迹、`test_rmse`、`test_mae` 以及 `results/illcond.json`
  使用的 `rel_err` 曲线均不受影响；
- 受影响的是 `obj` 与 `train_rmse` 字段。`history[0]["train_rmse"]` 是初始模型的
  训练 RMSE（c=1 时 64.07，c=0.066 时 0.94）。

刷新后的 JSON 位于 `results/runs/`，由修复后的代码分别用
`src/cfg_cv_scaledgd.json`（5 折最终配置 + GD 投影消融）与
`src/cfg_probe_scaledgd.json`（第 1 折探查 11 个 + GD 无投影 1 个）重跑生成。
