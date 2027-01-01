# 定向审查与修订报告（AUDIT_REPORT）

- **审查对象**：`aiqidong812/optimization-theory-and-algorithms`（MovieLens 20M 低秩矩阵填充课程项目：凸 Soft-Impute + 非凸 ALS + ScaledGD）
- **审查基线**：提交 `6c1e75b`（修订前仓库的唯一提交）；修订后的提交见第 8 节
- **审查日期**：2026-12-17 至 2026-12-22
- **执行顺序**：阶段 1 完整审查并列出问题清单（不改文件）→ 阶段 2 与用户逐项确认修订方案 → 阶段 3 仅实施已确认项（保留原始记录，不删除既有算法/实验/结果）→ 阶段 4 验证（单元测试、归档对照、重算指标、重新生成表图、xelatex 编译）→ 阶段 5 本报告
- **用户确认的四项决策**：
  1. 交叉验证协议 → **方案 A：保留原始 5 折结果并披露**（披露第 1 折选参带来的选择偏差，补充不参与选参的第 2–5 折均值作对照，不重跑）；
  2. ScaledGD/GD 的 18 条运行记录 → **全部刷新**（原记录归档到 `results/archive_pre_fix/runs/`，用修复后的代码重跑全部 18 个配置）；
  3. 第 2、6 节中无存档的"早期实验 RMSE 1.43" → **删除数字，保留可解析验证的尺度论证**；
  4. Git → 本地分阶段提交并推送 `origin`。

**一句话结论**：修订只触及一处真实计算缺陷（ScaledGD/GD 的迭代记账错位，已归档原始记录并用修复代码全部重跑，精度指标与归档值一致）；其余修订均为论文表述、定理/文献引用、图表与代码/记录的一致性修正以及协议披露。**最终 5 折 RMSE 结论没有变化**（ALS 0.7917 < ScaledGD 0.7959 < 凸 0.8223 < 偏置基线 0.8576）；没有为了让结果好看而修改数据、删改结果或选择性报告。

---

## 1. 问题清单与修订记录

严重度：**高** = 影响结果可信度、算法正确性或结论是否越出证据；**中** = 图文/表文/代码与记录不一致、可复现性缺口；**低** = 表述与细节。

| 问题 | 原始情况 | 修改内容 | 验证方式 | 验证结果 |
|---|---|---|---|---|
| **高-1** ScaledGD/GD 迭代记账错位（`mc/models.py` 的 `ScaledGD.fit`） | 每步在循环开头用**更新前**参数算 `pred/resid`；参数更新后写入历史的 `train_rmse` 实为更新前训练误差，`obj` 是"旧残差 + 新惩罚"的混合值，只有 `test_rmse`/`rel_err` 对应更新后参数；`history[0].train_rmse` 是初始模型误差；停机判据也用混合 `obj`。涉及 `results/runs/` 中 18 个 ScaledGD/GD 记录（5 折 ScaledGD、GD 消融 1 条、第 1 折探查 12 条） | 改为**更新后**计算 `pred`，以 float64 残差计算 `obj = 1/(2p)‖pred−A‖² + λ/2(‖W‖²+‖H‖²)` 与 `train_rmse`；新增 `self.init_train_rmse` 单独记录初始模型训练 RMSE；`scripts/study.py` 把它写入 JSON 的 `init_train_rmse` 字段；`scripts/verify_small.py` 新增记账对齐断言（末条记录与独立复算一致、`init_train_rmse` 与初值因子复算一致、松阈值停机首次满足判据位置一致）。原始 18 个 JSON 原样移入 `results/archive_pre_fix/runs/`（附 `README.md`），用修复代码重跑全部 18 个配置写入 `results/runs/` | ① `verify_small.py` 冒烟测试；② 逐文件对比脚本（归档 vs 重跑：顶层精度、逐迭代 `test_rmse`、`重跑.init_train_rmse = 归档.history[0].train_rmse`、`重跑.history[k].train_rmse = 归档.history[k+1].train_rmse`、末条自洽）；③ `scripts/verify_results.py` | `verify_small.py`：`=> 对齐性校验: 全部通过`（[6a] init 3.615614/3.615614 差 0.0；[6a precond+proj] 末次 train_rmse 3.631725/3.631725 差 0.0、obj 相对差 0.0、test 差 0.0、predict(clip=False) 与 obs_values 差 0.0；[6b] n_iter=14 与判据首次满足位置 14 一致；[6b early-stop] 0.863814 差 0.0；[6c GD] 3.608382 差 0.0）。归档 vs 重跑（18/18 文件）：顶层 `test_rmse`、`test_rmse_unclipped`、`test_mae`、逐迭代 `test_rmse`、`spectrum` 最大差均为 0.00e+00；记账对齐 `重跑.init_train_rmse=归档.history[0].train_rmse`、`重跑.history[k].train_rmse=归档.history[k+1].train_rmse`、`归档.train_rmse=重跑.history[末−1].train_rmse` 最大差均为 0.00e+00；重跑 `n_iter` 均等于 `max_iter`。`verify_results.py`：整体 OK。明细见 6.1 |
| **高-2** "无伪局部极小"过度推断、两个定理陈述失实 | 第 4 节把 Ge–Lee–Ma (2016) 与 Ge–Jin–Zheng (2017) 写成适用于"矩阵填充平方损失、`\|Ω\|≳Cμ²nr²log n`"的统一结论；正文称"若两者最终 RMSE 在统计上无差别，则说明本文规模下确实不存在有害的伪局部极小"；第 6 节称"无伪局部极小的理论得到了实验支持"；摘要/引言称"检验无伪局部极小现象"；结论称"确实不存在" | 按原文重写两个定理的模型、正则与采样假设（2016：对称半正定 $M=ZZ^\top$、完整目标 $f(X)=\tfrac12\sum_{(i,j)\in\Omega}[M_{ij}-(XX^\top)_{ij}]^2+\lambda R(X)$、$R(X)=\sum_i r(\|X_i\|)$、$r(t)=(|t|-\alpha)^4\mathbf 1\{t\ge\alpha\}$、假设 1（非相干 + 条件数 $\kappa(Z)$ 有界）、$p\ge C\max\{\mu^6\kappa^{16}r^4,\mu^4\kappa^4r^6\}d^{-1}\log^{2}d$、$\alpha=32\mu\kappa r/\sqrt d$、$\lambda\ge\mu^2rp/\alpha^2$ ⇒ 任意局部极小满足 $f(X)=0$、$XX^\top=ZZ^\top$（按 arXiv:1605.07272v4 定理 5.3；NIPS 2016 正式版正文的精确版本为秩 1 定理 4.2，$p\ge c\mu^6\log^{1.5}d/d$），且原文只处理对称半正定情形（注记非对称情形 $M=ZW^\top$ 更难）；2017：非对称模型式 (4) 含平衡正则与两个四次幂正则、定义 4 非相干、$p\ge\Omega(\mu^4r^6(\kappa^\star)^6\log d/\min\{d_1,d_2\})$、定理 4）；补充它们与 (P$_3$)（岭正则、无平衡正则、含均值分离与截断、评分非均匀采样）的差异；实验改称"初始化敏感性对照"并注明单次运行、无统计检验；删去"相近 ⇒ 不存在伪局部极小"的推论，改为"方向上一致、定性参照、不构成证明"。涉及 `sec1_intro / sec4_nonconvex / sec6_results / sec7_conclusion / main.tex` 及 `tab_init` 标题 | 对照 arXiv:1605.07272、arXiv:1704.00708 原文核对定理/定义/假设；全文检索删除过度推断措辞；xelatex 编译 | 对照 arXiv:1605.07272v4（完整目标、假设 1、定理 5.3）与 NIPS 2016 正式版 9 页正文 PDF（定理 4.2）逐字核对；对照 arXiv:1704.00708（式 (4)、定义 4、定理 4）核对；`grep` 全文无"无伪局部极小""不存在有害的伪局部极小""理论得到了实验支持"等措辞；xelatex 25 页编译无警告 |
| **高-3** 参考文献与定理引用错误（多处） | (a) Candès–Recht 条件写作 `\|Ω\|≳Cμ²nr log²n`，原文为 `\|Ω\|≥Cn^{1.2}r\log n`（指数换 1.25 时对任意秩成立）；(b) Fazel 引作"[Thm. 1]"，编号未核实；(c) Mazumder 等写作"定理 3：单调下降并收敛，任一极限点全局极小"，原文为 Lemma 2（每步下降）、Theorem 1（收敛）、Lemma 5 与不动点方程 (16)（极限点平稳）；(d) O'Donoghue–Candès 写作"保证单调性并改善实际收敛速度"，原文是不知道目标函数参数时恢复最优收敛率的启发式技巧，不保证单调；(e) Gillis–Glineur 泛称"低秩逼近 NP 难"，原文是加权（0/1 即缺失数据）低秩逼近即使秩 1 也难在任意给定精度内近似；(f) Jain 等 (2013) 被写成 ALS 的出处（原文为谱初始化 + 交替最小化）；(g) Wang 等标为 2025，实际 2026-03-05 在线发表于 INFORMS Journal on Computing（DOI 10.1287/ijoc.2025.1169，arXiv:2502.08536；bib 键保留 `wang2025`）；(h) 多条 `\bibitem` 缺卷期/页码/DOI | 逐条按原文改写（`sec1_intro / sec2_problem / sec3_convex / sec4_nonconvex / sec5_scaledgd / refs.tex`），补卷期页码与 DOI/arXiv；Fazel 去掉具体定理编号；Wang 等年份与出处改正（正文、refs、README）；ill-posed 的"全局最优"措辞删除 | 以原始论文/出版方页面/arXiv 核对 16 条文献的题名、作者、出处、卷期页码、DOI；`check_tex.py` 检查 `\cite`↔`\bibitem` 与 `\ref`↔`\label` | 16 条 bibitem 逐条核对（第 4 节）；`check_tex.py`：cites 16 = bibs 16，cited-not-defined 0，defined-not-cited 0；`\ref` 的 6 个表格标签（tab:cv、tab:grid、tab:init、tab:ablation、tab:illcond、tab:sgdgrid）对应 `\label` 均在生成的表格文件中；Fazel 定理编号已删（见第 7 节未验证项） |
| **高-4** 数据集统计量错误及派生数字 | 表 `tab:data` 写"均值 3.5256，标准差 1.0424"；第 2.3 节写常数预测 RMSE 1.04、"约 1.5"、"残差平方和 ≈8.7×10⁶"、"λ≳…≈930" | 以官方 `ml-20m.zip`（198,702,078 字节）重算：全量均值 3.5255286→**3.5255**，全量标准差 1.051989→**1.0520**（3.5256 实为第 1 折训练均值 μ=3.5255556 的四舍五入，1.0424 与任何口径都不符且来源不可考）；第 1 折常数预测（Â≡μ）测试 RMSE 实测 **1.0518**→"1.05"；改正为 "约 1.55"、`½‖P_Ω(A−μ11ᵀ)‖²=8.8545×10⁶`→"8.9×10⁶"、`pμ√(mn)=926.9`→"≈927"；第 1 折 `p√(mn)=262.9`。涉及 `sec2_problem.tex`、`sec5_exp.tex` | 解压官方 zip 后用脚本（float64）重算；与 5 折 JSON 记录的 `mu` 对齐；逐项重算派生常数 | 官方 zip 解压后 float64 重算：全量 μ=3.5255286、σ=1.051989；第 1 折训练 μ=3.5255556（=JSON `mu`）；p=0.00432004；p√(mn)=262.9；折 1 常数预测 RMSE 实测 1.0518；√(1.0518²+1.141²)=1.5518；½‖P_Ω(A−μ11ᵀ)‖²=8.8545×10⁶；λ‖μ11ᵀ‖*=6.4369×10⁷（7.27 倍）；pμ√(mn)=926.9。论文取 3.5255 / 1.0520 / 1.05 / 约 1.55 / 8.9×10⁶ / ≈927，一致 |
| **高-5** 不可追溯的"早期实验 RMSE 1.43"与失实的凸方法调参描述 | `sec2` 称"本文早期未分离均值时…测试 RMSE 达 1.43"，仓库无对应记录；`sec6` 再次引用；`sec5_exp` 称凸方法第 1 折搜索 `α∈{0.005,0.01,0.02,0.05}`、`r_max=120`、最多 40 次迭代、`ε=1e-4`，与留存记录（仅 α=0.05 的 12 次迭代与 α=0.1 的 25 次迭代，均 `r_max=80`）不符；`cfg_probe2.json` 中 convex r=60 一条无结果文件 | 按确认方案删去 1.43（及 `sec6` 引用），改为**可解析复核的尺度论证**：沿 `11ᵀ/√(mn)` 投影 (P₂) 平稳条件得 `\|Ω\|/√(mn)·(μ−c)=λ`，即均值被拉低 `λ/(p√(mn))`（λ=300 时 1.141，RMSE 由 1.05 恶化到约 1.55；`λ≳pμ√(mn)≈927` 时均值被整体收缩）；`sec2` 另给"均值分量惩罚 `λ‖μ11ᵀ‖*=6.44×10⁷` 为中心化残差平方和 8.85×10⁶ 的 7.3 倍"。`sec5_exp/sec6` 如实列出两条留存记录及预算差异（同 t=12：0.8217 vs 0.8326；末次 0.8217 vs 0.8219；核范数 40291 vs 21746；训练–测试间隔 0.151 vs 0.069），明确"凸方法调参缺少同预算的充分比较"；新增"只引用有完整 JSON 记录的探查结果"；`README/appendix` 标注 cfg_probe2.json 中该条无结果 | 枚举 `results/runs` 与 `cfg_probe2.json`/`cfg_cv.json` 的对应关系（逐条列出是否有 JSON）；由 JSON 历史复算列出的每个数字；重算 sec2 全部派生常数 | `grep` 全文无 1.43；sec2 派生常数复算一致；凸探查两条 JSON 复算：α=0.05（12 次）末次 0.8217、核范数 40290.7、训练–测试间隔 0.1514；α=0.1（25 次）末次 0.8219、核范数 21746.2、间隔 0.0690；同 t=12 时 0.8217 对 0.8326；与正文一致。配置覆盖缺口另见中-13 |
| **高-6** 超参数选择偏差未披露；截断前后 RMSE 未按协议报告 | `sec2` 协议写"预测值截断到 [0.5,5]（截断前后差别在结果表中一并报告）"，但 `tab_main` 无截断前列；超参只在第 1 折上选定、第 1 折又参与 5 折评估，未披露选择偏差、无未参与选参的对照 | 采**方案 A**（保留原始 5 折结果并披露，不重跑）：`sec2` 协议第 4 条、`sec5_exp` 增加选择偏差披露；`make_tables.py` 在 `tab_main` 增加"不截断"列（不截断预测的 5 折均值）并改写标题；`macros()` 新增 `\CleanBias/\CleanConv/\CleanAls/\CleanScaled`（`fold≠0` 的第 2–5 折均值）；`sec6` 给出 Clean 均值对照；README 局限 #3 | 由 `runs/*.json` 重算 5 折均值、不截断均值、Clean 均值并与表/宏/正文对照；`verify_results.py`；逐折相对次序核验 | 由 39 个 JSON 重算：5 折均值/标准差/第 2–5 折均值/不截断均值见 6.3；第 2–5 折均值与 5 折均值差 +0.00009（bias）、+0.00011（conv）、+0.00009（als）、+0.00011（scaled），均 < 0.0002；`tab_main` 10 列含"不截断"列；`Clean*` 宏存在且一致；截断与不截断的逐折次序均为 als < scaledgd < conv < bias；`verify_results.py` 整体 OK |
| **高-7** 凸方法解秩/截断解的表述不准确 | `sec3` 写"当收敛解的秩小于 r_max 时，所得即为 (P₂) 的精确解"（漏掉达到 r_max 的情形）；`sec6` 写"整个过程中解的有效秩始终等于秩上限 80，**说明**在 λ=0.1λ_max 处 (P₂) 的精确解秩远高于 80"（25 次迭代、目标仍在下降，不能下此结论）；`sec7` 写"说明精确的核范数解秩远高于算力所能承受的范围"；`sec4` 措辞"解的秩往往远大于…" | 改为"提示精确解（或截断意义下的极限）的秩**可能**不低于 80，但仅凭 25 次迭代无法确定；本文报告的是秩不超过 80 的**截断解**，是算力约束下 (P₂) 的近似而非精确最优"；`sec3` 补全两种情形（收敛解秩 < r_max 时为精确解；有效秩达到 r_max 时只是截断近似）；`sec4` 改为"可能超过算力所能承受的上限（本文实验中即触及上限 80）" | 核对 JSON：convex f0 α=0.1 的 25 次迭代与 α=0.05 的 12 次迭代中非零奇异值个数恒为 80，`obj` 严格下降；检查措辞 | 两条凸探查 JSON 的 `history[*].rank` 恒为 80（`eff_rank=80`），`obj` 严格下降；措辞已核对（无"说明…精确解秩远高于"类断言） |
| **中-8** 图 `fig:conv` 的 ALS 曲线取错配置 | `make_figures.py` 的 `fig_convergence` 过滤 `alpha=0.05` 的 ALS 记录，而正文与 `tab_main` 的 ALS 配置是 `α=0.1`（5 折），图文不一致 | 过滤条件改为 `α=0.1`（与 5 折交叉验证一致：r=20、谱初始化）；重新生成 `figures/fig_convergence.*` | 检查过滤条件与 `tab_main` ALS 行一致；重新生成后查看图 | 过滤条件与 `tab_main` ALS 行（r=20、α=0.1、谱初始化）一致；重新生成并查看 `figures/fig_convergence.pdf/.png` |
| **中-9** 表标题与正文数字与记录不一致（多项） | (a) `tab_ablation` 标题称 η_GD=0.3 为"其稳定上限附近"（无记录支持）且未定义 σ̂₁；(b) `tab_illcond` 标题未说明 λ=0、无投影、跑满 120 次；(c) `tab_init` 标题未注明单次运行；(d) `tab_sgdgrid` 标题未说明 "--" 含义；(e) `sec6` "r=40 训练 RMSE 0.592 对 0.664" 实际为 0.5888；(f) `sec5_scaledgd`："λ=3000≈0.1n̄_u/p"（实际 0.1n̄_u/p≈2674）、"c=√p≈0.066"（√p≈0.0657，实现取 0.066，c²/p≈1.008）、"η_GD=1 会发散"（无记录，删）、"η=0.1 跑 12 次迭代后训练 RMSE 仍为 8.1"（记账修复后无可对照记录，删；保留测试 RMSE 2.18）；(g) `sec3` 称每次迭代"约 18 s（10–21 s）"，与 f0 记录（13.4–68.9 s，后 10 次均值 19.3 s，25 次均值 31.6 s）不符；(h) `sec5_scaledgd` 一处全角括号后多余空格；(i) `sec6` "三种方法在各折上的相对次序完全一致" 应为四种 | 逐项修正；表标题统一由 `make_tables.py` 生成；正文数字由 JSON 复算 | 由 JSON 复算并 grep 核对；重新生成表、编译 | 表标题由 `make_tables.py` 重新生成；`post_checks.py` 核验（tab_ablation 无"稳定上限"、tab_illcond 含"无缩放投影"、tab_init 含"单次运行"、tab_sgdgrid 含"未加缩放投影"）；正文数字由 JSON 复算（0.5888、2674、0.0657/0.066、13.4–68.9 s 等）；xelatex 无警告 |
| **中-10** 探查配置 `cfg_probe_scaledgd.json` 缺失、复现步骤不全 | 仓库仅有 `cfg_cv_scaledgd.json`（6 条：5 折 + GD 投影 f0），第 1 折 12 条探查记录（11 个 ScaledGD 配置 + GD 无投影）没有对应配置文件，无法复现；appendix/README 未列全配置文件、依赖与 `study.py` 的跳过行为 | 新增 `src/cfg_probe_scaledgd.json`（12 条，与归档/重跑 JSON 文件名一一对应）；`README/appendix` 补全复现命令、依赖（numpy/scipy/pandas/matplotlib、`PYTHONUTF8=1`）、`study.py` 跳过已有 JSON 的说明、`archive_pre_fix` 说明与 `AUDIT_REPORT.md` 条目；更正 Wang 等年份 | 以该配置重跑全部 12 条（属于高-1 重跑的一部分），输出的 JSON 文件名与归档一致；检查 README/appendix 与实际文件树一致 | `cfg_probe_scaledgd.json` 12 条 dry-run 均映射到存在的 JSON，且这 12 个文件即由该配置重跑生成；README/appendix 与实际文件树核对一致（6 个 cfg 文件、39 个 JSON + 1 条无结果配置） |
| **中-11** 耗时比较跨批次、单折耗时波动大 | 时间对比来自不同批次（凸/ALS 为原批次，ScaledGD/GD 为 2026-12-21 重跑批次）；同一凸配置在不同折的耗时 795 s vs 433–454 s，相差近 2 倍；正文只写"约 8.5 min"未提示可比性边界 | `sec6` 计算效率小节增加批次与负载说明（"时间比较只宜看量级，不宜精确到秒"），并补充 ScaledGD/GD 重跑批次的逐折耗时 | 列出各折 `time_s`（runs JSON） | 各折 `time_s` 列于 6.2；sec6 计算效率小节已含批次/负载说明与重跑批次逐折耗时 |
| **低-12** 折大小不完全相等 | 20,000,263 条评分的 5 折中，折 1–3 为 4,000,053 条、折 4–5 为 4,000,052 条（训练集反之 16,000,210 / 16,000,211），表中只写一组数 | `tab:data` 加括号注"（折 4、5 为 …）" | 读 `folds_5_2026.npy` 统计各折条数 | `folds_5_2026.npy`：5 折条数 4,000,053 ×3 + 4,000,052 ×2（合计 20,000,263）；`tab:data` 已加括号注 |
| **中-13** 结果 JSON 与配置文件的覆盖缺口（阶段 4 验证时发现） | 原仓库 `cfg_cv.json` 仅 9 条（convex f1–4、als f1–4、convex f0 α=0.05），`cfg_probe2.json` 3 条（als f0 r=40、als f0 随机初始化、convex f0 r=60），无 `cfg_bias.json`、`cfg_probe_als.json`：21 个原始 JSON 中有 10 个没有对应的配置条目——偏置基线 5 条、ALS 第 1 折 4 条（α=0.1 主配置及 α=0.02/0.05/0.2 网格）、凸方法第 1 折 α=0.1 主配置 1 条（即 `tab_main` 三行所用的第 1 折记录均无配置可复现） | 仅补配置文件、不重跑不改结果：`cfg_cv.json` 追加 2 条（convex f0 r=80 α=0.1 max_iter 25；als f0 r=20 α=0.1 max_sweeps 20）；新增 `cfg_probe_als.json`（3 条：α=0.02/0.05/0.2）与 `cfg_bias.json`（5 条）；README/appendix 同步列出 6 个配置文件 | ① dry-run 脚本：按 `scripts.study.tag_of` 与 `run_one` 的 λ 规则（convex `alpha·lam_max_centered()`、als `alpha·115`）把 40 条配置映射为输出文件名并与 `results/runs/` 比对；② 以跳过模式实跑 `cfg_bias.json`、`cfg_probe_als.json`、`cfg_cv.json`（已有 JSON 自动 `[skip]`，不写文件） | 39/39 命中、`NOT covered: []`；计算得到的 λ=81.56675415039064 与 JSON 中 λ 逐位相同；跳过模式实跑 19 条全部 `[skip]`、打印 RMSE 与 JSON 一致、退出码 0；`git status` 无变化（结果文件未被改写） |

### 已检查但确认无问题的项（不改动）

- 三种方法的目标函数与论文 (P₂)/(P₃)/(P₄) 一致：均先分离均值 μ（训练集均值），在残差上求解，预测加回 μ 并截断到 [0.5,5]；`SoftImpute` 的步长 1（‖P_Ω‖₂=1）、奇异值软阈值、FISTA 外推与函数值上升时重启；ALS 的逐用户/物品岭回归闭式解 `(H_Ωᵀ H_Ω + λI)⁻¹ H_Ωᵀ a`；ScaledGD 的更新式 `W ← W − η S H (HᵀH)⁻¹`（含 `1/p` 缩放与 `λ` 项）及缩放投影。
- `results/illcond.json`：用修复后的 `ScaledGD.fit` 重跑 `scripts.illcond`，与仓库原文件逐迭代完全一致（`max|Δcurve|=0.00e+00`；迭代数 34/33/34/36，GD 40/—/—/—），故保留原文件不动。
- 凸方法、ALS、偏置基线的 21 个 JSON 未被改动；5 折划分（种子 2026，按评分取模 5）与各折 μ 与原始记录逐位一致（说明数据与原始实验是同一份）。这 21 条记录中 10 条原先没有对应配置条目，已在阶段 4 发现并只通过补配置文件修复（中-13），未改任何结果。
- `scripts/diag_init.py` 复跑（只打印到标准输出、不写文件）与第 5 节所述一致：原始谱初始化（除以 p 后）σ̂₁≈1.89×10⁵、max_j‖H_{j,:}‖≈195.36、训练 RMSE 64.07（测试 1.85）；ALS 式谱初始化训练 RMSE 0.941、测试 0.965；用户/物品度数 p50/p99/max = 54/894/7432 与 14/11509/53840——不改动。
- 随机化 SVD、低秩 + 稀疏残差算子、`obs_values`、`csr_rows` 等实现经 `verify_small.py` 与稠密/逐行参考实现对照通过。

---

## 2. 修改文件清单

### 2.1 代码（`src/`）

| 文件 | 变更 | 说明 |
|---|---|---|
| `src/mc/models.py` | 修改 | 修复 `ScaledGD.fit` 迭代记账（高-1） |
| `src/scripts/study.py` | 修改 | JSON 写入 `init_train_rmse` 字段（高-1） |
| `src/scripts/verify_small.py` | 修改 | 新增 [6a]/[6b]/[6c] 记账对齐与停机判据断言（高-1） |
| `src/scripts/make_tables.py` | 修改 | `tab_main` 增加"不截断"列、`\Clean*` 宏、表标题改写（高-6、中-9） |
| `src/scripts/make_figures.py` | 修改 | `fig_convergence` 的 ALS 过滤改为 α=0.1（中-8） |
| `src/cfg_cv.json` | 修改 | 9 → 11 条（追加 convex f0 α=0.1 与 als f0 α=0.1，中-13） |
| `src/cfg_bias.json` | 新增 | 偏置基线 5 折（5 条，中-13） |
| `src/cfg_probe_als.json` | 新增 | ALS 第 1 折 α 网格（3 条，中-13） |
| `src/cfg_probe_scaledgd.json` | 新增 | ScaledGD 第 1 折探查 11 条 + GD 无投影对照 1 条（中-10） |

未改动：`src/mc/data.py`、`src/mc/linalg.py`、`src/mc/__init__.py`、`src/scripts/__init__.py`、`summarize.py`、`illcond.py`、`verify_results.py`、`inspect_data.py`、`diag_init.py`、`diag_rank.py`、`cfg_cv_scaledgd.json`（6 条）、`cfg_probe2.json`（3 条）。

六个配置文件共 40 条（`cfg_cv` 11 + `cfg_bias` 5 + `cfg_probe_als` 3 + `cfg_probe2` 3 + `cfg_cv_scaledgd` 6 + `cfg_probe_scaledgd` 12），覆盖 `results/runs/` 全部 39 个 JSON；余下 1 条为 `cfg_probe2.json` 的 convex f0 r=60（无结果文件，论文不引用）。

### 2.2 结果（`results/`）

- `results/runs/*.json`：18 个 ScaledGD/GD JSON 用修复代码重跑覆盖（高-1）；其余 21 个（convex 6、als 10、bias 5）未改动。
- `results/archive_pre_fix/runs/*.json`（18 个）+ `results/archive_pre_fix/README.md`：修订前原始记录（新增），只作溯源对照，不参与汇总脚本。
- `results/tables/*.tex`（6 个，全部由 `make_tables.py` 重新生成）：`tab_main`（新增"不截断"列与标题说明）、`tab_ablation`、`tab_illcond`、`tab_init`、`tab_sgdgrid`（标题修正 + 重跑耗时）、`tab_grid`（重新生成，数值未变）。
- `results/cv_summary.csv`、`results/cv_table.csv`、`results/summary_all.csv`：重新生成；凸/ALS/偏置数值不变，ScaledGD/GD 耗时行更新。
- `results/illcond.json`：未改动（复跑核验逐点一致，见第 5 节）。

### 2.3 图（`figures/`）

- 内容/时间戳更新的 3 组（PDF + PNG）：`fig_convergence`（ALS 曲线改用 α=0.1，中-8）、`fig_scaledgd`、`fig_time`。
- 仅重新生成、数据未变的 4 个 PDF：`fig_cv`、`fig_hyper`、`fig_illcond`、`fig_spectrum`（对应 4 个 PNG 字节未变）。

### 2.4 报告与文档

- `report/tex/`：`main.tex`、`refs.tex`、`sec1_intro.tex`、`sec2_problem.tex`、`sec3_convex.tex`、`sec4_nonconvex.tex`、`sec5_exp.tex`、`sec5_scaledgd.tex`、`sec6_results.tex`、`sec7_conclusion.tex`、`appendix.tex`、`macros.tex`（由 `make_tables.py` 生成）及重新编译的 `main.pdf`（25 页）。
- `README.md`：配置清单、复现步骤（补 `cfg_probe_als.json`）、环境、已知局限（含选择偏差、ScaledGD 理论适用性、归档说明）。
- `AUDIT_REPORT.md`：本文件（新增）。

无文件被删除；实验数据与缓存（`data/`）按 `.gitignore` 不纳入仓库。

---

## 3. 关键公式修改前后

### 3.1 ScaledGD/GD 迭代记账（代码，`src/mc/models.py` 的 `ScaledGD.fit`）

修改前（第 $t$ 次迭代）：

```
pred_t = obs_values(W_t, 1, H_t);  resid_t = pred_t − A          # 更新前
GW = S H_t / p + λ W_t;  GH = Sᵀ W_t / p + λ H_t
W_{t+1}, H_{t+1} = (W_t, H_t) − step·(dW, dH)  [→ 可选投影]
obj_t       = 1/(2p)‖resid_t‖² + λ/2(‖W_{t+1}‖² + ‖H_{t+1}‖²)    # 残差是旧的，惩罚是新的（混合）
train_rmse_t = rmse(pred_t, A)                                    # 更新前
test_rmse_t  = rmse(pred_{t+1}, A_test)（每 log_every 次）        # 更新后
停机判据：|obj_{t−1} − obj_t| ≤ tol·|obj_{t−1}|（混合 obj）
```

修改后：

```
pred_0 = obs_values(W_0, 1, H_0);  init_train_rmse = rmse(pred_0, A)   # 初始模型单独记录
for t = 1..T:
    resid = pred − A（float32 副本）; GW = S H/p + λW; GH = Sᵀ W/p + λH
    W ← W − step·dW;  H ← H − step·dH  [→ 可选投影]
    pred = obs_values(W, 1, H)                                         # 更新后
    diff = pred − A（float64）
    obj        = 1/(2p)·Σ diff² + λ/2(‖W‖² + ‖H‖²)                    # 同一组更新后参数
    train_rmse = rmse(pred, A);  test_rmse = rmse(pred_test, A_test)   # 同一组更新后参数
    停机判据用上述 obj
```

### 3.2 不分离均值时的收缩效应（第 2.3 节，解析论证）

修改前：只给定性描述 + 不可追溯的"早期实验 RMSE 1.43"。

修改后（可解析复核）：设解 $X$ 的整体均值为 $c$，把 (P$_2$) 的平稳条件
$-\Pom(A-X)+\lambda\,\partial\nuc{X}\ni0$ 沿 $\mathbf 1\mathbf 1^\top/\sqrt{mn}$ 投影。对秩一方向，
$\nuc{\cdot}$ 的次梯度在 $\mathbf 1\mathbf 1^\top/\sqrt{mn}$ 上取值为 $1$（均值分量在谱上占主导时），
$\langle \Pom(A-X),\mathbf 1\mathbf 1^\top/\sqrt{mn}\rangle=\frac{|\Omega|}{\sqrt{mn}}(\mu-c)$，故

$$
\frac{|\Omega|}{\sqrt{mn}}(\mu-c)=\lambda
\quad\Longleftrightarrow\quad
c=\mu-\frac{\lambda}{p\sqrt{mn}},\qquad p=\frac{|\Omega|}{mn}.
$$

代入第 1 折训练集：$p=0.004320$，$\sqrt{mn}=60{,}859$，$p\sqrt{mn}=262.9$。
$\lambda=300$ 时均值被拉低 $300/262.9=1.141$，均方误差仅此一项增加 $1.141^2=1.30$，
常数预测的测试 RMSE 由 $1.0518$ 恶化到 $\sqrt{1.0518^2+1.141^2}\approx1.55$；
$\lambda\gtrsim p\mu\sqrt{mn}=0.004320\times3.5256\times60{,}859\approx927$ 时 $c\le0$，
均值被整体收缩掉。另有量级对照：单是均值分量的惩罚
$\lambda\nuc{\mu\mathbf 1\mathbf 1^\top}=\lambda\mu\sqrt{mn}=6.44\times10^{7}$（λ=300）
是中心化残差平方和 $\tfrac12\Frob{\Pom(A-\mu\mathbf 1\mathbf 1^\top)}^2=8.8545\times10^{6}$ 的 7.27 倍。

> 说明：该推导假设解在 $\mathbf 1\mathbf 1^\top$ 方向上的次梯度取边界值 1（均值分量主导谱时成立），
> 是对收缩效应的量化估计，不是对 (P$_2$) 最优解的精确刻画；论文正文已注明这一前提。

### 3.3 Candès–Recht 样本量条件（第 3.1 节）

- 修改前："若 $A$ 秩为 $r$、满足 $\mu$-非相干条件，观测位置均匀随机、样本量满足 $|\Omega|\gtrsim C\mu^2nr\log^2 n$，则 … 唯一最优解恰为 $A$。"
- 修改后："对满足非相干条件的 $n\times n$ 秩 $r$ 矩阵，若观测位置均匀随机、样本量满足 $|\Omega|\ge Cn^{1.2}r\log n$，则以高概率核范数最小化的唯一最优解恰为 $A$（指数 $1.2$ 换成 $1.25$ 时结论对任意秩成立，矩形矩阵有类似结论）。"

### 3.4 非凸几何的两个定理（第 4.2 节）

- 修改前：写成统一的"矩阵填充平方损失目标（$\mu$-非相干、均匀采样、$|\Omega|\gtrsim C\mu^2nr^2\log n$）下所有局部极小全局最优 / 所有鞍点严格鞍点"，并称"直接检验该结论"。
- 修改后：
  - Ge–Lee–Ma (2016)：对称半正定 $M=ZZ^\top$，完整目标
    $f(X)=\tfrac12\sum_{(i,j)\in\Omega}[M_{ij}-(XX^\top)_{ij}]^2+\lambda R(X)$，$R(X)=\sum_i r(\|X_i\|)$，$r(t)=(|t|-\alpha)^4\mathbf 1\{t\ge\alpha\}$（原稿此处只写了正则项 $\min_Z\sum_i h(\|z_i\|)$，漏掉数据拟合项与 $\lambda$）；假设 1：$\|Z_i\|\le\frac{\mu}{\sqrt d}\|Z\|_F$ 且 $\kappa(Z)=\sigma_{\max}/\sigma_{\min}$ 有界；$p\ge C\max\{\mu^6\kappa^{16}r^4,\ \mu^4\kappa^4r^6\}\,d^{-1}\log^{2}d$、$\alpha=32\mu\kappa r/\sqrt d$、$\lambda\ge\mu^2rp/\alpha^2$ 时，以高概率任意局部极小 $X$ 满足 $f(X)=0$、$XX^\top=ZZ^\top=M$（arXiv:1605.07272v4 定理 5.3；原稿把该式写成 $\log^{1.5}d$，与 v4 定理 5.3 的 $\log^2 d$ 不符）。NIPS 2016 正式版 9 页正文的精确版本是秩 1 定理 4.2：$p\ge c\,\mu^6\log^{1.5}d/d$，$\alpha=10\mu\sqrt{1/d}$，$\lambda\ge\mu^2p/\alpha^2$，结论为满足一、二阶最优性条件的点只有 $\pm z$——正文按 v4 定理 5.3 表述并加版本注记。原文只处理对称半正定情形，并注记非对称情形（$M=ZW^\top$）比对称情形更难。
  - Ge–Jin–Zheng (2017)：非对称模型
    $\tfrac{1}{2p}\Frob{\Pom(UV^\top-M^\star)}^2+\tfrac18\Frob{U^\top U-V^\top V}^2+\lambda_1\sum_i(\|e_i^\top U\|-\alpha_1)_+^4+\lambda_2\sum_j(\|e_j^\top V\|-\alpha_2)_+^4$；
    定义 4 非相干、均匀采样、$p\ge\Omega(\mu^4r^6(\kappa^\star)^6\log d/\min\{d_1,d_2\})$ 时所有局部极小全局最优、所有鞍点严格鞍点（定理 4）。
  - 并说明它们与 (P$_3$) 的差异（岭正则 vs 四次幂/平衡正则；无均值分离与截断；评分非均匀采样无法验证）。

### 3.5 其他引用性陈述的修改

| 位置 | 修改前 | 修改后 |
|---|---|---|
| 第 3.1 节定理出处 | `\begin{theorem}[{\cite[Thm.~1]{fazel2002}}]` | `\begin{theorem}[{\cite{fazel2002}}]`（编号未核验，删去） |
| 第 3.3 节收敛性 | "Mazumder 等针对 Soft-Impute 给出了同样的单调性与全局收敛结论（其定理 3：目标函数单调下降并收敛，任一极限点均为全局极小）" | "Mazumder 等证明了目标函数每步下降（引理 2）并收敛（定理 1），且由引理 5，其任一极限点都满足平稳条件（不动点方程 (16)），因而是 (P$_2$) 的最优解" |
| 第 3.3 节重启 | "自适应重启保证单调性并改善实际收敛速度" | "自适应重启是一种启发式技巧，在不知道目标函数参数的情况下恢复最优收敛率，它并不保证单调性" |
| 第 2.2 节 NP 难 | "极小化秩的矩阵填充与低秩逼近问题均为 NP 难 [gillis2011]" | "带缺失数据的低秩逼近是 NP 难的：即使秩为 1，对加权低秩逼近（权重取 0/1 即对应缺失数据）也难在任意给定精度内近似求解，零误差的特例即为 (P$_0$) 的可行性问题" |
| 第 4.1 节 ALS 出处 | "交替最小二乘（ALS，亦称 alternating minimization）求解 [jain2013]" | "交替最小二乘（ALS）…属于交替最小化方法族，Jain 等对谱初始化 + 交替最小化的矩阵填充算法给出了收敛性与样本复杂度分析" |
| 第 3.3 节秩截断 | "当收敛解的秩小于 $r_{\max}$ 时，所得即为 (P$_2$) 的精确解。" | "当收敛解的秩小于 $r_{\max}$ 时，所得即为 (P$_2$) 的精确解；若解的有效秩达到 $r_{\max}$（本文实验即如此），得到的只是 (P$_2$) 的秩 $r_{\max}$ 截断近似。" |
| 第 5 节适配常数 | "$c=\sqrt p\approx0.066$…初始训练 RMSE 从 64.1 降到 0.94"；"$\lambda=3000\approx0.1\bar n_u/p$" | "$c=\sqrt p\approx0.0657$（实现取 $c=0.066$）…$c^2/p\approx1.008$，比 top-$r$ 截断大 $0.8\%$ 左右（初始训练 RMSE 从 64.1 降到 0.94）"；"$0.1\bar n_u/p\approx2674$，实际取 $\lambda=3000$" |
| 第 5 节 GD 步长 | "其步长按 $\hat\sigma_1=\sigma_1(p^{-1}\Pom(A))$ 归一化（$\eta_{\rm GD}=0.3$ 已在稳定边界附近，$\eta_{\rm GD}=1$ 会发散）" | "GD 消融使用相同初始化、相同 $\lambda$ 与投影，仅去掉预条件器；其步长取 $\eta/\hat\sigma_1$，其中 $\hat\sigma_1=\sigma_1(p^{-1}\Pom(A))$ 为缩放观测矩阵的谱范数。实验取 $\eta_{\rm GD}=0.3$，使两种方法的 $\eta$ 处于可比量纲。"（删去无记录支持的"稳定边界/发散"表述） |
| 第 5 节 $c=1$ 探查 | "即使加上缩放投影，$\eta=0.1$ 跑 12 次迭代后训练 RMSE 仍为 $8.1$、测试 RMSE $2.18$" | "即使加上缩放投影，$\eta=0.1$ 跑 12 次迭代后测试 RMSE 仍为 $2.18$"（8.1 为修复前混合记账下的旧值，删除） |
| 第 1 节结论 | "预条件化确实消除了条件数的影响" | "预条件化在满足定理假设的合成设定下去掉了收敛对条件数的依赖" |
| 第 1/4/6/7 节、摘要 | "检验无伪局部极小现象 / 确实不存在有害的伪局部极小 / 理论得到了实验支持" | "考察 ALS 对初始化的敏感性 / 当前实验条件下 ALS 对初始化具有一定鲁棒性，与理论预期方向一致，但不能直接视为对理论定理的证明" |

---

## 4. 参考文献核验结果（16 条）

核验依据：出版方页面/DOI 解析记录、arXiv 摘要页、JMLR/PMLR 官方卷期目录。全部 16 条 `\bibitem` 均被正文 `\cite` 且无未定义引用（`check_tex.py`：cites 16 = bibs 16）。

| 键 | 文献（修订后） | 修订前的问题 | 核验结果 |
|---|---|---|---|
| `mazumder2010` | Mazumder, Hastie, Tibshirani. JMLR 11(80):2287–2322, 2010 | 正文误引"定理 3"；缺期号 | 题名/卷期页码/年份与 JMLR 目录一致；正文改引 Lemma 2、Theorem 1、Lemma 5 与不动点方程 (16) |
| `ge2016` | Ge, Lee, Ma. NIPS 29:2973–2981, 2016；arXiv:1605.07272 | 定理内容失实（写成矩阵填充平方损失）；缺页码/arXiv | 页码与 NeurIPS Proceedings 一致；定理陈述按 arXiv:1605.07272v4 定理 5.3 重写（含数据拟合项与 $\lambda R(X)$ 的完整目标、假设 1、$\log^2 d$ 样本量与 $f(X)=0$ 结论），并对照 NIPS 正式版 PDF 注明其正文秩 1 定理 4.2 的 $\log^{1.5}d$ 版本 |
| `ge2017` | Ge, Jin, Zheng. ICML, PMLR 70:1233–1242, 2017；arXiv:1704.00708 | 定理内容失实；缺页码/arXiv | 页码与 PMLR 目录一致；定理陈述按原文式 (4)、定义 4、定理 4 重写 |
| `jain2013` | Jain, Netrapalli, Sanghavi. STOC 2013, pp. 665–674. DOI 10.1145/2488608.2488693 | 被写成 ALS 的出处；缺页码/DOI | 页码与 DOI 与 ACM DL 一致；正文改述为"谱初始化 + 交替最小化" |
| `koren2009` | Koren, Bell, Volinsky. IEEE Computer 42(8):30–37, 2009. DOI 10.1109/MC.2009.263 | 缺 DOI | 卷期页码与 DOI 一致 |
| `candes2009` | Candès, Recht. Found. Comput. Math. 9(6):717–772, 2009. DOI 10.1007/s10208-009-9045-5 | 正文把样本量条件写错；缺 DOI | 卷期页码与 DOI 一致；正文样本量条件改为原文 `\|Ω\|≥Cn^{1.2}r\log n`（1.25 对任意秩成立） |
| `fazel2002` | Fazel. *Matrix Rank Minimization with Applications*. PhD thesis, Stanford University, 2002 | 正文引作 "[Thm. 1]" | 作者/题名/学位授予单位/年份一致；**该文具体定理编号未逐字核验**，已删去编号，只保留对凸包络结论的归属引用 |
| `halko2011` | Halko, Martinsson, Tropp. SIAM Review 53(2):217–288, 2011. DOI 10.1137/090771806 | 缺 DOI | 一致 |
| `beck2009` | Beck, Teboulle. SIAM J. Imaging Sci. 2(1):183–202, 2009. DOI 10.1137/080716542 | 缺 DOI | 一致 |
| `odonoghue2015` | O'Donoghue, Candès. Found. Comput. Math. 15(3):715–732, 2015. DOI 10.1007/s10208-013-9150-3 | 正文称"保证单调性"；缺 DOI | 卷期页码与 DOI 一致；正文改为"启发式技巧，不保证单调性" |
| `gillis2011` | Gillis, Glineur. SIAM J. Matrix Anal. Appl. 32(4):1149–1165, 2011. DOI 10.1137/110820361 | 正文泛称"低秩逼近 NP 难"；缺 DOI | 一致；正文改述为加权（0/1）低秩逼近秩 1 亦难在任意精度内近似 |
| `keshavan2010` | Keshavan, Montanari, Oh. IEEE Trans. Inf. Theory 56(6):2980–2998, 2010. DOI 10.1109/TIT.2010.2046205 | 缺 DOI | 一致 |
| `hastie2015` | Hastie, Mazumder, Lee, Zadeh. JMLR 16(104):3367–3402, 2015 | 缺期号 | 与 JMLR 目录一致 |
| `harper2015` | Harper, Konstan. ACM TiiS 5(4):19:1–19:19, 2015. DOI 10.1145/2827872 | 缺 DOI | 一致 |
| `tong2021` | Tong, Ma, Chi. JMLR 22(150):1–63, 2021 | 无（核对定理 3 / Proposition 1 的引用对象） | 卷期页码一致；定理 3（线性收敛、样本复杂度）、Proposition 1（缩放投影闭式行裁剪）与原文一致 |
| `wang2025` | Wang, Yang, Wang, Gao, Liao. INFORMS Journal on Computing, 2026（articles in advance，2026-03-05 在线发表）。DOI 10.1287/ijoc.2025.1169；arXiv:2502.08536 | 标为 2025 | 出版方页面（DOI 10.1287/ijoc.2025.1169）与 arXiv 一致；bib 键保留 `wang2025` 以保持引用稳定，条目改为 2026 在线发表；正文 Theorem 3.5 / Remark 3.6 引用与 arXiv 版编号一致 |

---

## 5. 5 折实验是否需要重跑

| 实验 | 是否重跑 | 理由与依据 |
|---|---|---|
| 凸 Soft-Impute（5 折 + 第 1 折两条探查） | **否** | 算法实现、目标函数、均值分离、截断与记录字段与论文定义一致；5 折划分可逐位复现（各折 μ 与 JSON 记录之差 0.00e+00）。存在的协议不足（第 1 折选参偏差、探查预算不等）按用户确认的方案 A 披露而非重跑；重新生成表后数值不变 |
| ALS（5 折 + 第 1 折探查 5 条，含随机初始化） | **否** | 同上；`train_rmse/test_rmse/obj` 均在更新后计算，无记账问题 |
| 偏置基线（5 折） | **否** | 同上 |
| ScaledGD 5 折（5 条）+ GD 消融（1 条）+ 第 1 折探查（12 条） | **是，全部 18 条已重跑** | 修复记账错位后，历史中的 `train_rmse/obj`/停机判据与 `test_rmse` 才对应同一组参数；原始 18 条归档到 `results/archive_pre_fix/runs/`；重跑前后对比见第 6 节 |
| 条件数合成实验 `illcond.py` | **否（仅复跑核验，未改文件）** | 其指标 `rel_err` 在修改前后都对应更新后参数；用修复后代码重跑与原 `results/illcond.json` 逐点完全相同，故保留原文件 |
| 诊断脚本（`diag_init.py`、`inspect_data.py`、`diag_rank.py`） | **否（`diag_init` 仅复跑核验，未改文件）** | 只打印到标准输出、不产生被引用的结果文件。`diag_init.py` 复跑输出与第 5 节所述一致：σ̂₁≈1.89×10⁵、max_j‖H_{j,:}‖≈195.36、c=1 训练 RMSE 64.07、ALS 式谱初始化训练 0.941/测试 0.965、度数 p50/p99/max 54/894/7432 与 14/11509/53840；`inspect_data.py`、`diag_rank.py` 本轮未复跑 |

**结论**：需要重跑的只有受记账缺陷影响的 18 条 ScaledGD/GD 记录，已全部重跑；其余 5 折实验不需要重跑，其数值与结论保持不变。阶段 4 发现原 21 条记录中 10 条无对应配置条目，仅通过补配置文件解决（中-13），未触发任何重跑。

---

## 6. 最终结果是否变化

### 6.1 归档 vs 重跑：精度指标不变，仅记账对齐

逐文件对比 `results/archive_pre_fix/runs/*.json`（18 个）与 `results/runs/` 中修复后重跑的对应文件（脚本 `compare_runs.py`）：

| 对比量（18 个文件取最大差异） | 差异 |
|---|---|
| 顶层 `test_rmse` | 0.00e+00 |
| 顶层 `test_rmse_unclipped` | 0.00e+00 |
| 顶层 `test_mae` | 0.00e+00 |
| 逐迭代 `test_rmse`（全部迭代） | 0.00e+00 |
| 解的奇异值谱 `spectrum` | 0.00e+00 |
| `重跑.init_train_rmse` vs `归档.history[0].train_rmse` | 0.00e+00 |
| `重跑.history[k].train_rmse` vs `归档.history[k+1].train_rmse` | 0.00e+00 |
| `归档.train_rmse`（顶层）vs `重跑.history[末−1].train_rmse` | 0.00e+00 |

即：修复只改变"训练 RMSE/目标值记在哪一步"（更新前 vs 更新后），不改变迭代轨迹与最终解；精度指标与归档值逐位相同。顶层 `train_rmse` 的变化量即最后一步的更新量（归档顶层 = 状态 T−1，重跑顶层 = 状态 T）：5 折 ScaledGD 1.04e-04～1.05e-04，GD 2.78e-04 / 7.53e-04，λ=0 与 λ=10000 探查 4.46e-04～1.63e-03，η 探查 2.99e-04～1.56e-03，c=1 探查 1.86e+02 / 2.20e+02（仍在发散，故单步变化极大）。迭代数 `n_iter` 与归档完全一致（60/100/12/12/30/30/60/30/30/30/30/60/60/100/100/100/100/100，均等于 `max_iter`）。

### 6.2 耗时变化（18 条重跑）

| 运行 | 迭代 | 归档 (s) | 重跑 (s) |
|---|---|---|---|
| GD f0 无投影 | 60 | 142.2 | 478.9 |
| GD f0 含投影（消融主配置） | 100 | 355.5 | 767.7 |
| ScaledGD f0 c=1 η=0.1 投影 | 12 | 92.3 | 127.0 |
| ScaledGD f0 c=1 η=0.3 投影 | 12 | 60.0 | 123.7 |
| ScaledGD f0 λ=0 η=0.001 | 30 | 52.4 | 266.5 |
| ScaledGD f0 λ=0 η=0.003 | 30 | 49.6 | 268.9 |
| ScaledGD f0 λ=0 η=0.005 | 60 | 162.5 | 458.1 |
| ScaledGD f0 λ=10000 η=0.003 | 30 | 47.1 | 231.7 |
| ScaledGD f0 λ=3000 η=0.001 投影 | 30 | 48.4 | 245.2 |
| ScaledGD f0 λ=3000 η=0.003 | 30 | 47.8 | 233.2 |
| ScaledGD f0 λ=3000 η=0.003 投影 | 30 | 47.3 | 219.9 |
| ScaledGD f0 λ=3000 η=0.005 | 60 | 144.3 | 301.6 |
| ScaledGD f0 λ=3000 η=0.008 | 60 | 308.6 | 276.0 |
| ScaledGD f0 λ=3000 η=0.008 投影（5 折主配置） | 100 | 533.5 | 601.4 |
| ScaledGD f1 主配置 | 100 | 495.1 | 616.8 |
| ScaledGD f2 主配置 | 100 | 525.9 | 789.4 |
| ScaledGD f3 主配置 | 100 | 480.9 | 750.5 |
| ScaledGD f4 主配置 | 100 | 186.8 | 810.2 |

ScaledGD 5 折重跑耗时 [601.4, 616.8, 789.4, 750.5, 810.2] s，均值 713.7 s = 11.9 min（归档批次 [533.5, 495.1, 525.9, 480.9, 186.8] s，均值 444.4 s = 7.4 min）。`\TimeScaled`、README、`tab_main` 与正文的 ScaledGD 耗时已同步为 11.9 min，不再引用旧的 7.4 min；凸 8.5 min、ALS 1.9 min、偏置 0.4 min 来自原批次，未重跑。重跑批次普遍慢于归档批次且同一配置各折波动可达数倍，与 BLAS 线程/系统负载有关，只宜看量级。

### 6.3 5 折结果（未变）

| 方法 | 折1 | 折2 | 折3 | 折4 | 折5 | 均值 ± 标准差 | 第 2–5 折均值（未参与选参） | 不截断均值 |
|---|---|---|---|---|---|---|---|---|
| 偏置基线 μ+b_u+b_i | 0.8573 | 0.8577 | 0.8575 | 0.8574 | 0.8581 | **0.8576** ± 0.0003 | 0.8577（+0.00009） | 0.8577 |
| 凸 Soft-Impute（α=0.1, r_max=80） | 0.8219 | 0.8224 | 0.8223 | 0.8219 | 0.8231 | **0.8223** ± 0.0005 | 0.8224（+0.00011） | 0.8224 |
| 非凸 ALS（r=20, α=0.1） | 0.7914 | 0.7918 | 0.7918 | 0.7915 | 0.7922 | **0.7917** ± 0.0003 | 0.7918（+0.00009） | 0.7942 |
| 非凸 ScaledGD（r=20, η=0.008） | 0.7955 | 0.7961 | 0.7958 | 0.7958 | 0.7966 | **0.7959** ± 0.0004 | 0.7961（+0.00011） | 0.7966 |

- 与修订前相比，四个方法的逐折值、5 折均值、标准差全部不变（ScaledGD/GD 刷新只改记账与耗时，不改精度）。
- 逐折相对次序（截断 RMSE 与不截断 RMSE 均如此，5 折全部成立）：ALS < ScaledGD < 凸 < 偏置基线。
- 不截断列显示截断只影响 ALS（+0.0025）与 ScaledGD（+0.0007），对凸与偏置几乎无影响（≤ 0.0001）。
- 括号内为"第 2–5 折均值 − 5 折均值"，均 ≤ 0.00011，未参与选参的子集上结论次序不变；选择偏差对结论无实质影响。

### 6.4 表、图、宏与正文的再生成与核验

- `scripts.summarize` → `results/cv_summary.csv`、`cv_table.csv`、`summary_all.csv` 重新生成；前三方法数值不变，ScaledGD/GD 行耗时更新为重跑值。
- `scripts.make_tables` → 6 张表 + `report/tex/macros.tex`；`scripts.make_figures` → 7 张图（PDF + PNG）。
- `scripts.verify_results` → "整体: OK"（`tab_main` 的 0.7914…0.8581 等值与 JSON 一致，全部 `tab_*`/`fig_*` 通过）。
- `post_checks.py`（复核脚本，33 项）→ 全部 OK：39 个 JSON（als 10、bias 5、convex 6、gd 2、scaledgd 16）；18 个 ScaledGD/GD 自洽（`init_train_rmse`、`n_iter=max_iter`、末条历史与顶层一致）；`\Clean*` 宏、`\TimeScaled` 与 JSON 复算一致；`tab_main` 10 列含"不截断"；`tab_ablation` 无"稳定上限"/`tab_illcond` 含"无缩放投影"/`tab_init` 含"单次运行"/`tab_sgdgrid` 含"未加缩放投影"；7 张图均为新时间戳；README 含 ScaledGD 均值行且无残留"7.4 min"；逐折次序核验通过。
- `check_tex.py`：cites 16 = bibs 16；`\ref` 目标（tab:ablation、tab:cv、tab:grid、tab:illcond、tab:init、tab:sgdgrid）的 `\label` 均在生成的表格文件中。
- `xelatex` 两遍编译：25 页，`main.pdf` 577,099 字节；pass 2 日志无 Overfull/Underfull/undefined/Missing character/warning/error；抽取文本核对正文数字与宏一致，并渲染查看第 15–21、24–25 页（表格、图、计算效率小节、讨论、结论、附录）。

---

## 7. 遗留局限与未验证项

### 遗留局限（修订后论文已如实写明）

1. **凸方法**：λ=0.1λ_max、r_max=80、T=25 下，有效秩在全部 25 次迭代都触及上限且目标仍在下降 → 报告的 0.8223 是算力预算下的秩 80 截断解，不是 (P₂) 的渐近最优；第 1 折凸方法探查只有 α=0.05 与 α=0.1 两条且迭代预算不同（12 vs 25），缺少同预算的充分比较。
2. **选择偏差**：超参在第 1 折上选定后固定跑 5 折，第 1 折既选参又评估；保留原始 5 折结果、不做嵌套交叉验证，仅以第 2–5 折均值作对照（与 5 折均值相差 ≤ 0.00011）。
3. **评测口径**：5 折按评分随机划分（暖启动），非按用户划分（冷启动）；测试条目与训练条目共享用户/物品。
4. **理论适用性**：Tong 等 (2021)、Wang 等 (2026) 的线性收敛定理与 Ge 等 (2016, 2017) 的几何结论都依赖均匀采样与非相干性，MovieLens 度数重尾不满足或无法验证；条件数无关收敛只在 `illcond.py` 的合成设定（n=200、r=5、p=0.2、无噪声、λ=0、无投影、T=120）中直接检验，外推到真实数据只具定性意义。
5. **耗时可比性**：全部耗时来自同一台机器但不同批次（凸/ALS 为原批次；ScaledGD/GD 为 2026-12-21 重跑批次），受 BLAS 线程与系统负载影响单折耗时相差可达约 2 倍（重跑批次内 f0 主配置 601 s 与 f4 810 s 亦相差 35%），只宜看量级。
6. **环境差异**：原有实验（凸/ALS/偏置）在 Python 3.12.13 / NumPy 2.5.5 / SciPy 1.18.1 下完成；ScaledGD/GD 与 `illcond.py` 在 Python 3.11.9 / NumPy 2.4.6 / SciPy 1.17.1 下完成；折划分、均值分离、截断与评估代码相同。

### 本次无法验证或未验证的项（明确标注）

- **Fazel (2002) 的具体定理编号**：未逐字核对博士论文原文；正文已删去 "[Thm. 1]"，只保留归属引用（高-3）。
- **Ge–Lee–Ma NIPS 2016 正式版的一般秩定理**：只逐字核对了 9 页正文的秩 1 定理 4.2 与 arXiv:1605.07272v4 的定理 5.3；正式版附录或后续版本是否有一般秩定理未核对，正文按 v4 定理 5.3 表述并注明版本（高-2）。
- **无结果文件的配置**：`cfg_probe2.json` 的 convex f0 r=60 α=0.05 一条在仓库中没有对应 JSON（未运行或未留存），无法核验其结果，论文不引用，README/appendix 已注明；其余 39 条记录均有完整 JSON（中-13）。
- **未重跑的原始记录**：凸 6 条、ALS 10 条、偏置 5 条沿用原始记录，本轮未重跑（原环境 Python 3.12.13 / NumPy 2.5.5）；其可信度依据是 5 折划分与 μ 逐位一致、目标/更新式与定义逐项审阅、`verify_small.py` 的合成数据对照，而不是重跑复核。
- **耗时可比性**：未控制 BLAS 线程数或重复计时，跨批次耗时差可达数倍（6.2），只作量级参考（中-11）。
- **选择偏差大小**：未做嵌套交叉验证或重复划分，偏差只能以第 2–5 折均值之差（≤ 0.00011）间接观察，不能定量（高-6）。
- **真实数据上的理论前提**：均匀采样、μ-非相干、条件数有界等假设在 MovieLens 20M 上不成立或无法检验；条件数无关收敛只在 `illcond.py` 的合成实验中直接检验。
- **`inspect_data.py`、`diag_rank.py`**：本轮未复跑，只读代码核对其功能；论文未引用其输出数值。
- **未改动的小瑕疵**：第 6 节"$r_{\max}+p$ 维随机化 SVD"中的 $p$ 是 `SoftImpute` 的过采样参数（`p=10`），与全文表示观测密度的 $p$ 同符号；属修订前既有表述，按局部化原则未改，阅读时需按上下文区分。

已完成的验证（均已实际运行）：`verify_small.py` 全部通过（含新增 [6a]/[6b]/[6c] 断言）；归档 vs 重跑 18/18（6.1）；`illcond.py` 复跑逐点一致；`post_checks.py` 33 项全 OK；`verify_results.py` 整体 OK；`check_tex.py` 16=16 且无未定义引用；`xelatex` 两遍 25 页无警告；`diag_init.py` 复跑与第 5 节数字一致；6 个配置文件 40 条覆盖全部 39 个 JSON（dry-run 映射 + 跳过模式实跑 19 条全部 `[skip]`，退出码 0，结果文件未被改写）。

---

## 8. Git 提交记录

| # | 哈希 | 提交信息 | 内容 |
|---|---|---|---|
| 基线 | `6c1e75b` | Add MovieLens 20M matrix completion course project: convex Soft-Impute, ALS and ScaledGD | 修订前仓库的唯一提交 |
| 1 | `837bebf` | Fix ScaledGD/GD iteration bookkeeping, refresh 18 runs, complete configs | 65 files changed（+469/−211）：`mc/models.py`、`scripts/study.py`、`scripts/verify_small.py`、`scripts/make_tables.py`、`scripts/make_figures.py`；`cfg_cv.json` 扩充；新增 `cfg_probe_scaledgd.json`、`cfg_bias.json`、`cfg_probe_als.json`；18 条重跑 JSON + 18 条归档 JSON + `archive_pre_fix/README.md`；6 张表、3 个 CSV、7 个图 PDF + 3 个 PNG |
| 2 | `0345d8a` | Revise report: theorem/citation corrections, protocol disclosure, fixes | 14 files changed（+342/−169）：`README.md`、`report/tex/` 下 12 个 `.tex`（含 `macros.tex`）与重新编译的 `main.pdf` |
| 3 | 本报告所在提交 | Add AUDIT_REPORT.md: findings, changes, verification record | 仅新增 `AUDIT_REPORT.md`（本文件）；哈希以 `git log -1 --oneline` 为准 |

- `origin` 为 `https://gh-proxy.com/https://github.com/aiqidong812/optimization-theory-and-algorithms.git`（gh-proxy 镜像），本地 `main` 跟踪 `origin/main`。
- 提交 1–3 在本地 `main` 上顺序创建后执行 `git push origin main`（未强制推送、未改写已有提交）；推送后 `git ls-remote origin main` 的远端 `refs/heads/main` 与本地 `HEAD` 相同，`git status` 干净。
- 修订前后全部差异可用 `git diff 6c1e75b..HEAD --stat` 复核。


---

## 9. BiasALS 纳入正式报告的补充修订（2027-01-01）

### 已更新的正式源文件
- 摘要：加入 BiasALS 扩展实验及折 2--5（脚本 fold 1--4）确认结果（ALS 0.7918 → BiasALS 0.7883，约 0.44%）。
- 第 1 节：将偏置增强模型列为补充扩展，不替代 Soft-Impute、ALS、ScaledGD 三种主体求解器。
- 第 4 节：补充 BiasALS 模型目标函数、用户/物品偏置闭式更新、低秩因子更新关系及初始化说明。
- 第 5 节：补充五折协议、超参数选择折、确认折、相同迭代预算和计时限制。
- 第 6 节：新增 tab_biasals.tex 逐折配对表和结果解释，区分 BiasRidge 与 BiasALS。
- 第 7 节：更新主要发现、局限与结论。
- README：更新实验状态与复现结果说明。

### PDF 构建验证（2027-01-01 完成）
在本地 XeLaTeX 环境执行两遍 `xelatex main.tex`（均退出码 0），重新生成 `report/tex/main.pdf`，共 23 页（含统一封面 1 页）。

- 编译日志：无 Overfull、无 undefined reference、无需再次 Rerun 的警告。
- 首次编译发现并修复一处 `\paragraph` 缺失右花括号的语法错误（`sec7_conclusion.tex`）。
- 统一折号口径：正文（摘要、第 1/5/6/7 节）与 `README.md` 统一为“探索折 = 折 1（脚本 fold 0）、确认折 = 折 2--5（脚本 fold 1--4）”，与 `tab_main`/`tab_biasals` 表头一致；英文 `fold` 仅用于标注脚本参数映射。
- 修正结论段一处主语归属歧义（“对条件数不敏感”应属 ScaledGD 而非 BiasALS）。
- 目视检查：第 4.4 节公式 (15)(16) 与偏置闭式更新显示正常；表 6（`tab_biasals.tex`）完整位于版心内、未跨页；第 7 节结论页排版正常。
- 数值核对：`tab_biasals.tex` 的逐折 RMSE、均值（ALS 0.7918、BiasALS 0.7883）与配对差（−0.00345）均由 `results/runs/als_f*_rank20_lam11.5_alpha0.1.json` 与 `results/exploratory/biasals_f*_rank20_lamr11.5_lamb3.json` 复算一致；`verify_results.py` 整体 OK。

### 本次变更范围
未重跑 MovieLens 20M 全量实验；未修改原始 ALS、Soft-Impute、ScaledGD 算法代码和既有实验 JSON。BiasALS 的原始逐折数据与探索报告保留在 results/exploratory/，新增正式汇总表位于 results/tables/tab_biasals.tex。本次为直接更新 main 的多文件提交，PDF 已在本地重新编译并验证后同步到仓库。
