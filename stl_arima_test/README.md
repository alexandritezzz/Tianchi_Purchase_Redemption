# STL 分解 + ARIMA 可行性验证

目的：按项目现有口径，快速验证「STL 分解 + ARIMA」对天池 Purchase Redemption（日频、30 天 horizon、申购/赎回总额）是否有继续投入的价值。

结论：**作为独立主线，前景低到中等；其中真正有价值的是 STL 的分解结构，而不是 ARIMA。**

- 「STL + ARIMA 原样」比项目星期基线**差约 8%~10%**（3 窗口 0.2334 vs 0.2118）。
- 把 ARIMA 的水平项换成「最近 28 天去季节均值」后反超基线（6 窗口 0.2289 vs 0.2418，**5/6 窗口更优**），但把 ARIMA 完全去掉结果几乎一样（0.2295），**说明 ARIMA 本身没有贡献**。
- 收益集中在 purchase（6 窗口 MAPE 0.187 vs 基线 0.226），redeem 反而略差（0.263 vs 0.255）。
- 不值得继续调 ARIMA（见第 6、7 节），值得借鉴的是第 8 节列出的四条结构性结论。

本目录只读取根目录数据，不修改任何已有文件；产物全部写在 `stl_arima_test/results/`（已被 `.gitignore` 忽略）。

## 1. 验证口径

与 `forecast.py` / `hybridts_test` 完全一致，保证可比：

- 数据：`data_processing.load_daily_data`，2013-07-01 ~ 2014-08-31，427 天
- 主回测 origin：2014-05-31 / 06-30 / 07-31（与项目一致）；稳健性检验扩到 6 个窗口（含 02-28 / 03-31 / 04-30）
- 每个 origin 预测未来 30 天，指标为逐日相对误差均值，`weighted_mape_proxy = 0.45*purchase + 0.55*redeem`
- 基线：`weekday_baseline`（项目星期基线）、`project_lgbm`（项目 `forecast.py` 的 LightGBM，进程内训练）

建模统一在 `log1p` 空间（该项目季节效应基本是乘性，见第 7 节），并对目标日期使用**已知日历**（星期、日号、法定节假日），不使用任何未来金额信息。

## 2. 候选模型

| 名称 | 结构 |
|---|---|
| `stl7_arima` | STL(period=7, robust) → 对 trend+remainder 跑 ARIMA(自动按 AIC 选阶) + 周季节项用最近 4 个周期按相位平均 |
| `stl7_arima_dom` | 上面 + 月内日效应（日号中位数因子，向 0 收缩） |
| `stl7_sarimax_hol` | 上面 + 节假日哑变量进 SARIMAX（法定节假日 / 节前 / 节后，`chinese_calendar`） |
| `mstl7_30_arima` | MSTL(periods=[7, 30]) → 对去双季节项跑 ARIMA |
| `sarima_log` | 不做 STL，直接 SARIMA(1,1,1)(0,1,1,7)，用于隔离 STL 的贡献 |

## 3. 主对比（3 个窗口，与 `forecast.py` 同口径，越小越好）

| 模型 | purchase | redeem | weighted |
|---|---|---|---|
| weekday_baseline | 0.1687 | 0.2472 | **0.2118** |
| project_lgbm | 0.1684 | 0.2549 | 0.2160 |
| stl7_arima_dom | 0.1628 | 0.2850 | 0.2300 |
| stl7_sarimax_hol | **0.1552** | 0.2967 | 0.2330 |
| stl7_arima | 0.1637 | 0.2905 | 0.2334 |
| mstl7_30_arima | 0.1748 | 0.2827 | 0.2341 |
| sarima_log | 0.1754 | 0.4758 | 0.3406 |

分目标看，STL 系列的 **purchase 一致优于基线**（0.1552~0.1748 vs 0.1687），**redeem 一致更差**（0.283~0.297 vs 0.247），差距全部来自 redeem。单次 fit+predict 约 1.3s（含 18 组定阶搜索），比项目 LightGBM 慢但完全可接受。

## 4. 差距来自哪里

### 4.1 整窗水平偏置是主因（`diag_error_split.csv`）

| 模型 | purchase 带符号偏差 | purchase 扣偏置后 MAPE | redeem 带符号偏差 | redeem 扣偏置后 MAPE |
|---|---|---|---|---|
| weekday_baseline | +0.0606 | 0.1647 | +0.0803 | **0.2380** |
| project_lgbm | +0.0590 | 0.1703 | +0.1029 | 0.2443 |
| stl7_arima | −0.0321 | **0.1580** | +0.1346 | 0.2813 |
| stl7_arima_dom | −0.0258 | 0.1590 | +0.1267 | 0.2744 |
| stl7_sarimax_hol | −0.0432 | **0.1485** | +0.1462 | 0.2816 |

扣掉整窗偏置后，purchase 上 STL 系列的**形状比基线更准**；redeem 仍是 STL 更差，说明 redeem 的问题是形状 + 水平双重。

### 4.2 redeem 的问题是非平稳水平，不是周季节

月度日均（亿分）显示 redeem 在 2014-06 冲高到 3.17，随后 07/08 回落到 2.75/2.51：

| 月份 | 2014-05 | 2014-06 | 2014-07 | 2014-08 |
|---|---|---|---|---|
| purchase | 2.71 | 2.62 | 2.49 | 2.56 |
| redeem | 2.49 | 3.17 | 2.75 | 2.51 |

origin=2014-06-30 时最近水平最高，ARIMA 沿趋势继续外推 → redeem MAPE 0.4147（基线 0.2395，靠 0.7×28 天 + 0.3×56 天混合历史勉强对冲）。**这是水平建模问题，不是分解问题。**

### 4.3 消融（3 窗口，`ablation_summary.csv`）

| 配置 | purchase | redeem | weighted |
|---|---|---|---|
| 水平校准(28天) | 0.1646 | 0.2343 | **0.2030** |
| weekday_baseline | 0.1687 | 0.2472 | 0.2118 |
| 周季节 cycles=8 | 0.1635 | 0.2811 | 0.2282 |
| 水平校准(14天) | 0.1527 | 0.2924 | 0.2295 |
| log+dom（主方案） | 0.1628 | 0.2850 | 0.2300 |
| 无月内日效应 | 0.1637 | 0.2905 | 0.2334 |
| 周季节 cycles=1 | 0.1799 | 0.2937 | 0.2425 |
| level 空间+dom | 0.1686 | 0.3032 | 0.2426 |
| 趋势保持+残差 ARIMA | 0.1940 | 0.3086 | 0.2570 |

三点：

1. **log 空间必要**：直接用金额建模变差 0.243 vs 0.230，与 `hybridts_test` 的尺度诊断一致。
2. **周季节项要平滑**：cycles=1 明显变差（0.2425），4~8 周期平均才稳。
3. **趋势保持（只对残差跑 ARIMA）最差**：说明 STL 的 trend 在 30 天外推中不可用，ARIMA 对 trend+remainder 的整体外推至少还算「像」。

## 5. 稳健性：6 个窗口 + 校准天数敏感性

3 个窗口不足以支撑结论，因此把 origin 扩到 6 个（`robust_summary.csv`）：

| 模型 | purchase | redeem | weighted | 优于基线的窗口数 |
|---|---|---|---|---|
| stl7_anchor28 | 0.1874 | 0.2628 | **0.2289** | **5/6** |
| weekday_baseline | 0.2256 | 0.2550 | 0.2418 | 0/6 |
| project_lgbm | 0.2311 | 0.2537 | 0.2435 | 4/6 |
| stl7_sarimax_hol | 0.2118 | 0.2706 | 0.2442 | 4/6 |
| stl7_arima_dom | 0.2172 | 0.2781 | 0.2507 | 3/6 |

水平校准天数扫描（`span_sweep_summary.csv`，6 窗口平均）：

| span | 7 | 14 | 21 | **28** | 42 | 56 |
|---|---|---|---|---|---|---|
| weighted | 0.2565 | 0.2432 | 0.2475 | **0.2289** | 0.2376 | 0.2390 |

**这是本方案最大的软肋**：28 天最优，但 21/42/56 都在 0.237~0.248，7 天则退化到 0.2565；逐窗口看，06-30 窗口 7 天与 56 天差一倍（0.3277 vs 0.1818）。即「锚定天数」是一个强超参，6 个窗口不足以稳定识别它，超出样本很可能失效。

## 6. ARIMA 到底贡献了什么（`arima_value_summary.csv`）

把 ARIMA 的水平外推整个换成「最近 28 天去季节均值」，其余不变：

| 模型 | purchase | redeem | weighted |
|---|---|---|---|
| stl_arima_anchor28（ARIMA + 水平校准） | 0.1874 | 0.2628 | 0.2289 |
| stl_flat28（**无 ARIMA**，水平=28 天均值） | 0.1895 | 0.2622 | 0.2295 |
| weekday_baseline | 0.2256 | 0.2550 | 0.2418 |
| stl_arima（纯 ARIMA 外推） | 0.2172 | 0.2781 | 0.2507 |

结论很直接：**一旦水平被锚定，ARIMA 的增量≈0（0.2289 vs 0.2295）**；不锚定时 ARIMA 是负收益（0.2507）。ARIMA 在这份数据上提供的只是「把最近的随机波动递推 30 步」，而 30 天 horizon 下这部分信息量为零。

## 7. 序列结构诊断（`diag_series_structure.csv`）

| 指标 | purchase | redeem |
|---|---|---|
| log 空间 R²：星期哑变量 | 0.054 | 0.029 |
| log 空间 R²：日号哑变量 | 0.016 | 0.027 |
| log 空间 R²：线性趋势 | 0.515 | 0.693 |
| STL 趋势强度 | 0.889 | 0.910 |
| STL 周季节强度 | 0.392 | 0.305 |
| 周内相对振幅 2013Q3 → 2014Q3 | 0.047 → 0.031 | 0.029 → 0.031 |
| STL 残差 Ljung-Box p（lag 14 / 28） | ~1e-26 / ~1e-22 | ~1e-13 / ~1e-15 |
| STL 残差 |ACF| 最大（lag≤30） | 0.42 | 0.30 |

要点：

1. **周周期存在但方差占比不高**：单看星期只解释 3%~5% 的 log 方差，因为方差被趋势吃掉大半（趋势强度 0.89/0.91）。这也是「直接用 30 天前的星期基线」就很能打的根本原因。
2. **月内日效应存在但更小**（1.6%/2.7%），且它**不是周期=30 的严格周期项**：MSTL(7,30) 反而比 STL(7) 差（0.2341 vs 0.2334）。用日历月的日号哑变量表达才对，收益约 1%。
3. **节假日影响真实存在**：STL 残差在春节（2014-01-31）、国庆（2013-10）等处出现明显尖峰（`fig_stl_decomposition.png`），残差 ACF 最大 0.42、Ljung-Box 强烈拒绝白噪声，说明 STL(7) 之后仍留下可解释结构。加节假日哑变量在 3 窗口上把 purchase 做到全场最好（0.1552），但 6 窗口上不稳定（0.2442）。
4. **周内振幅被模型系统性压缩**：`fig_backtest_forecast.png` 里实际值周一峰值明显高于预测峰值，多周期平均的周季节项会低估振幅。

## 8. 判断

**不建议把「STL + ARIMA」作为主线或主线的一部分继续投入**，理由：

1. 原样使用比项目现有基线差 8%~10%，而唯一的翻盘手段（水平锚定）一旦替换，ARIMA 就变成零贡献的部件。
2. 没有外生变量入口的价值：`statsmodels` 的 SARIMAX 可以加 `yield_*/shibor_*/consume/balance` 等回归项，但在这类 30 天多步外推上，外生变量的作用远不如项目 LightGBM 直接学「相对星期基线的对数修正」（`make_training_samples` 已经在做）。
3. 超参敏感（锚定天数、周季节平均周期数）而可用窗口极少（6 个），任何在 6 窗口上挑出的配置都缺乏可信度。
4. redeem 是权重大（0.55）且最难的目标，STL+ARIMA 在它上面全面落后，purchase 的优势补不回来。

**值得借鉴并可以并入现有主线的四条结论**（成本低、有证据）：

1. **log 空间建模**（项目已在做，本项目数据上再验证一次：0.243 → 0.230）。
2. **周季节项要用多周期平均、且要允许振幅随时间衰减**；现有基线的「0.7×28 天 + 0.3×56 天」方向正确，但可以显式加入「周内振幅」这一随时间变化的特征。
3. **月内日效应用日历日号（含收缩）表达**，不要用 period=30 的周期项。
4. **水平锚定值得单独做成特征/后处理**：redeem 的失败几乎全部来自水平误判（06-30 窗口 +33% 系统性高估），现有的 7/14/28/56 天均值特征方向正确，可以再补「去季节后的 28 天均值 / 56 天均值比值」这类纯水平特征。

## 9. 脚本与复现

```powershell
cd 'c:/Users/alexandrite/OneDrive/1_ML_EXP/Tianchi_Purchase_Redemption'
& $HOME/miniconda3/envs/mlexpfin/python.exe stl_arima_test/01_backtest.py      # 主对比，约 50s
& $HOME/miniconda3/envs/mlexpfin/python.exe stl_arima_test/02_diagnostics.py   # 误差归因 + 序列结构 + 图，约 10s
& $HOME/miniconda3/envs/mlexpfin/python.exe stl_arima_test/03_ablation.py      # 消融，约 2min
& $HOME/miniconda3/envs/mlexpfin/python.exe stl_arima_test/04_robustness.py    # 6 窗口 + 校准天数扫描，约 3min
& $HOME/miniconda3/envs/mlexpfin/python.exe stl_arima_test/05_arima_value.py   # ARIMA 增量，约 1min
```

| 脚本 | 作用 |
|---|---|
| `stl_arima.py` | 核心：STL/MSTL 分解、ARIMA 定阶与预测、周季节相位平均、月内日因子、节假日哑变量 |
| `harness.py` | 回测窗口配置 + 「一次分解、多次组装」的复用件（供 04/05 共用） |
| `01_backtest.py` | 主对比：5 个 STL/ARIMA 候选 vs 两个项目基线 |
| `02_diagnostics.py` | 整窗偏置、按 horizon / 月内位置的误差拆解、序列结构与 STL 残差检验、两张图 |
| `03_ablation.py` | log/level 空间、周季节平均周期数、趋势处理方式、水平校准 |
| `04_robustness.py` | 6 个回测窗口的胜负统计 + 水平校准天数敏感性 |
| `05_arima_value.py` | 用朴素水平替换 ARIMA，量化 ARIMA 的实际贡献 |
| `06_onehot_exog.py` | one-hot 日历特征的增量解释力、共线性、系数稳定性与回测（第 10 节） |

依赖：`statsmodels==0.14.6`（已装入 `mlexpfin`，根目录 `requirements.txt` 未改动），其余沿用根目录依赖。

产物（`results/`）：

| 文件 | 内容 |
|---|---|
| `backtest_metrics.csv` / `backtest_summary.csv` / `backtest_detail.csv` | 3 窗口主对比的明细、均值、逐日预测 |
| `ablation_metrics.csv` / `ablation_summary.csv` | 消融结果 |
| `robust_metrics.csv` / `robust_summary.csv` | 6 窗口稳健性 |
| `span_sweep.csv` / `span_sweep_summary.csv` | 水平校准天数敏感性 |
| `arima_value_metrics.csv` / `arima_value_summary.csv` | ARIMA 增量对比 |
| `diag_error_split.csv` | 整窗偏置、按 horizon、按月内位置的误差 |
| `diag_series_structure.csv` | log 空间方差分解、STL 强度、残差白噪声检验 |
| `fig_stl_decomposition.png` | 两个目标的 STL 四行分解图 |
| `fig_backtest_forecast.png` | 2014-07-31 窗口的预测 vs 实际 |
| `onehot_*.csv` | 见第 10 节（one-hot 离散特征实验） |
| `*_log.txt` | 各脚本的运行日志 |

## 10. 附加实验：引入 one-hot 离散特征

`stl_arima.py` 新增 `calendar_frame` / `calendar_dummies`（weekday、weekend、法定节假日、节前节后、调休上班、月初/月末、具名节日），实验脚本 `06_onehot_exog.py`。

**能用**：SARIMAX 的 `exog` 通道就是入口，现有管道（`forecast_stl(use_holiday=True)`）本来就是这条路径，换成任意哑变量集合即可。但有三条硬约束：

1. **共线性**：weekday one-hot 加在 STL(7) 之后等于没加 —— 对去周季节序列的增量 R² 只有 0.0025/0.0022；`weekday_1-6 + is_weekend` 同时进设计矩阵直接奇异（rank 7/8）。`is_weekend` 与 `is_workday` 在这份数据里**不是**互补的（存在 19 天调休上班），可以共存。
2. **稀疏**：逐节日哑变量在历史里只有 3~7 天支撑（中秋 3、国庆 7、春节 7），系数不可靠（purchase 中秋 t=−1.45），30 天窗口里那一天几乎由单个系数决定。
3. **STL 之后剩下的离散信号很集中**（对去周季节 log 序列的增量 R²）：法定节假日 4.3%/2.8%、逐节日 10.4%/6.6%、月初末 1.0%/1.5%、调休上班 0.2%/0.1%、节前节后 ~0.1%、weekday/weekend ≈0。

6 个窗口的回测（骨架均为 STL(7) + 水平校准 28 天）：

| 配置 | purchase | redeem | weighted | 优于星期基线 |
|---|---|---|---|---|
| 无 STL + one-hot 全套 + 水平校准 | 0.1712 | 0.2457 | **0.2122** | 6/6 |
| anchor28 + 节日池化（hol/pre/post） | 0.1798 | 0.2532 | 0.2202 | — |
| anchor28 + 日历全套（+调休/月初末） | 0.1828 | 0.2576 | 0.2239 | — |
| anchor28（无 exog） | 0.1874 | 0.2628 | 0.2289 | 5/6 |
| anchor28 + 逐节日 | 0.1916 | 0.2622 | 0.2304 | — |
| weekday_baseline | 0.2256 | 0.2550 | 0.2418 | 0/6 |

- 同一骨架下加节假日池化：0.2289 → 0.2202（−3.8%），**one-hot 本身是正收益**。
- 逐节日不如池化（0.2304），与第 2 条稀疏问题一致。
- 用 weekday one-hot 直接替代 STL 的周季节项（连 STL 一起去掉）：0.2122，**6/6 窗口优于基线**，比 STL 路线更好 —— 但收益仍来自"日历形状 + 水平锚定"，ARIMA 只是配角（见第 6 节）。
- 结论：one-hot 值得加到主线上，但要**池化**、**别和 STL 周季节重复**、**必须配水平锚定**；在 LightGBM 主线里这类特征（`target_is_weekend/is_workday/is_month_start/...`）基本已有，缺的是"具名节日 + 调休上班"，且树模型不需要把 weekday 展开成 7 列。
