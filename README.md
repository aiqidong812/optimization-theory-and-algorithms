# MovieLens 20M 低秩矩阵填充：凸（核范数）与非凸（ALS / ScaledGD）方法

最优化课程程序作业的实现代码、实验结果与报告。

## 目录结构

```
.
├── data/                     # 原始数据与缓存（不纳入仓库，按复现步骤 1 生成）
│   ├── ml-20m/ratings.csv    # 20,000,263 条评分
│   ├── cache_ratings.npz     # 整型编码后的评分数组（自动生成）
│   └── folds_5_2026.npy      # 5 折划分（固定随机种子，自动生成）
├── src/
│   ├── mc/
│   │   ├── data.py           # 数据读取、编码、5 折划分
│   │   ├── linalg.py         # 低秩+稀疏算子、随机化 SVD、观测位取值
│   │   └── models.py         # SoftImpute（FISTA）、ALS、ScaledGD/GD、偏置基线
│   ├── cfg_cv.json           # 凸方法 / ALS 的 5 折配置
│   ├── cfg_cv_scaledgd.json  # ScaledGD 的 5 折配置 + GD 消融配置
│   ├── cfg_probe2.json       # 第 1 折超参数探查配置
│   └── scripts/
│       ├── verify_small.py   # 合成数据正确性校验（对照稠密/逐行实现）
│       ├── verify_results.py # 产物一致性核验
│       ├── inspect_data.py   # 数据体检：条数、重复、谱、单步耗时
│       ├── diag_rank.py      # 秩-RMSE 诊断
│       ├── diag_init.py      # 谱初始化尺度/度数重尾诊断
│       ├── illcond.py        # 条件数 κ 合成实验（GD vs ScaledGD）
│       ├── study.py          # 实验驱动（5 折 CV，可断点续跑）
│       ├── summarize.py      # 汇总为 CSV
│       ├── make_tables.py    # 生成 LaTeX 表格与正文宏
│       └── make_figures.py   # 生成图（PDF/PNG）
├── results/
│   ├── runs/*.json           # 每次运行的完整记录（含逐迭代历史、奇异值谱）
│   ├── illcond.json          # 条件数合成实验的逐迭代误差曲线
│   ├── tables/*.tex          # 论文表格
│   └── cv_summary.csv        # 5 折汇总
├── figures/                  # 论文用图（fig_*.pdf 供报告编译，fig_*.png 供网页预览）
└── report/tex/               # 报告 LaTeX 源与编译好的 main.pdf
                              # （sec5_scaledgd.tex 为 ScaledGD 理论与算法一节）
```

## 环境

- 原有实验：Python 3.12.13、NumPy 2.5.5、SciPy 1.18.1；
  新增 ScaledGD 实验：Python 3.11.9、NumPy 2.4.6、SciPy 1.17.1（同机，CPU，24 GB 内存）
- 报告编译需要 TeX Live（XeLaTeX + ctex）

## 复现步骤

```powershell
# 1) 数据（约 199 MB，不随仓库分发）
New-Item -ItemType Directory -Force -Path data
curl.exe -k -L -o data/ml-20m.zip https://files.grouplens.org/datasets/movielens/ml-20m.zip
tar -xf data/ml-20m.zip -C data

# 2) 正确性校验（约 30 s）
cd src
python -m scripts.verify_small

# 3) 单折超参数探查（第 1 折）
python -m scripts.study --cfg-file cfg_probe2.json

# 4) 5 折交叉验证（可断点续跑）
python -m scripts.study --cfg-file cfg_cv.json
python -m scripts.study --cfg-file cfg_cv_scaledgd.json

# 4b) 条件数合成实验（约 3 s）
python -m scripts.illcond

# 5) 汇总、表格、图
python -m scripts.summarize
python -m scripts.make_tables
python -m scripts.make_figures

# 6) 编译报告
cd ../report/tex
xelatex main.tex; xelatex main.tex
```

## 关键实现要点

1. **不构造稠密矩阵**：$138{,}493\times26{,}744$ 的评分矩阵若稠密化需约 14.8 GB。
   实现把"填充矩阵" $Z=X+\mathcal P_\Omega(A-X)$ 表示为
   `低秩项 + 观测位稀疏残差`，随机化 SVD 只做稀疏矩阵--向量乘法。
2. **凸方法**：Soft-Impute 近端梯度 + FISTA 外推 + 函数值上升时的自适应重启。
3. **非凸方法**：谱初始化 + 交替最小二乘；用一次稀疏--稠密乘批量得到全部用户/物品的
   Gram 矩阵，再分块批量求解 $r\times r$ 方程组，避免逐用户 Python 循环。
4. **均值分离**：三种方法都建模 $A\approx\mu+L$，避免核范数被均值项主导
   （否则 $\lambda$ 的有效区间极窄，见报告第 2.3 节）。
5. **ScaledGD**：按 Wang 等（IJOC 2025, DOI 10.1287/ijoc.2025.1169）中 GSGD 的
   无图特例实现谱初始化 + 预条件梯度下降；用"观测位残差 CSR 原位替换 data"把每步代价
   压到 $O(|\Omega|r+(m+n)r^2)$；同一类以 `precond=False` 提供 GD 消融，
   并针对真实数据度数重尾做初值缩放 $c=\sqrt p$、岭正则与缩放投影（报告第 5 节）。

## 结果（5 折交叉验证，测试 RMSE）

| 方法 | 折1 | 折2 | 折3 | 折4 | 折5 | 均值 ± 标准差 | 单折时间 |
|---|---|---|---|---|---|---|---|
| 偏置基线 $\mu+b_u+b_i$ | 0.8573 | 0.8577 | 0.8575 | 0.8574 | 0.8581 | **0.8576** ± 0.0003 | 0.4 min |
| 凸：核范数 Soft-Impute（$\alpha=0.1$, $r_{\max}=80$） | 0.8219 | 0.8224 | 0.8223 | 0.8219 | 0.8231 | **0.8223** ± 0.0005 | 8.5 min |
| 非凸：ALS（$r=20$, $\alpha=0.1$） | 0.7914 | 0.7918 | 0.7918 | 0.7915 | 0.7922 | **0.7917** ± 0.0003 | 1.9 min |
| 非凸：ScaledGD（$r=20$, $\eta=0.008$, 100 次迭代） | 0.7955 | 0.7961 | 0.7958 | 0.7958 | 0.7966 | **0.7959** ± 0.0004 | 7.4 min |

另外两组对照（`results/tables/tab_ablation.tex`、`tab_illcond.tex`）：
第 1 折同初始化同正则下，100 次迭代后 ScaledGD 测试 RMSE 0.7955、GD 0.7973，
且 ScaledGD 全程收敛更快；条件数合成实验中 $\kappa=1,5,10,20$ 时 ScaledGD 达到
$10^{-3}$ 相对误差只需 34/33/34/36 次迭代，GD 在 $\kappa\ge5$ 时 120 次迭代内均达不到。

数据来源 `results/cv_summary.csv`（由 `src/scripts/make_figures.py` 从 `results/runs/*.json` 生成，
`summarize.py` 另产出 `cv_table.csv` / `summary_all.csv`）；
表格与正文数字由 `src/scripts/make_tables.py` 同步生成，报告见 `report/tex/main.pdf`。

## 已知局限

1. 凸方法的解秩在第 25 次迭代时仍触及上限 $r_{\max}=80$（目标函数仍在下降），
   因此 0.8223 是"给定算力预算下"的截断凸解，不是 (P$_2$) 的渐近最优值。
2. 全部计算在 CPU + NumPy 上完成（单机 24 GB），未使用 GPU 或分布式实现。
3. 5 折按评分随机划分，测试条目与训练条目共享用户/电影，属暖启动（warm-start）评测。
4. ScaledGD 的收敛定理（Tong 等 2021；Wang 等 2025）假设均匀 Bernoulli 观测与
   $\mu$-非相干真值，MovieLens 度数重尾不满足该假设，故真实数据上的初值缩放、
   岭正则、缩放投影属工程适配；条件数无关收敛性只在 `illcond.py` 的合成设定下被直接检验。
5. 原有实验与新增实验的 Python/NumPy 版本不同（见"环境"），
   折划分、均值分离、截断规则与评估代码则完全一致。
