# HybridTS 快速验证

目的：在 `mlexpin(mlexpfin)` 环境安装 [hybridts](https://pypi.org/project/hybridts/) 0.5.0，验证它对本项目（天池 Purchase Redemption，日频 30 天申购/赎回总额预测）是否有前景。

结论：**前景低，不建议作为主线方案。** 在完全相同的回测窗口和指标下，HybridTS 明显不如项目现有的星期基线，甚至不如项目现成的 LightGBM。

本目录内的脚本只读取根目录数据，不修改任何已有文件；产物全部写在 `hybridts_test/results/`。

## 1. 这个包到底是什么

`pip install hybridts` 装到的是 PyPI 上的 `hybridts 0.5.0`（作者 Davi Franco，2026-04-14 发布，Beta）。
它不是深度学习框架，而是一个 **Prophet + 梯度提升残差修正** 的两阶段封装：

1. `ProphetModel` 拟合趋势 + 周/年季节性（用 Prophet `cross_validation` 网格选参）；
2. 残差 = 实际值 − Prophet 预测；
3. `LightGBMModel` / `XGBoostModel`（经 sktime `make_reduction`）用日历/节假日/发薪日特征修正残差；
4. 最终预测 = Prophet + 残差修正。

如果你想要的是 Transformer/LSTM 混合时序框架，那不是这个包。

安装记录（已装进 `mlexpfin` 环境，额外带入 `sktime 1.3.0`、`xgboost 3.4.1`、`scikit-base 1.2.1`、`loguru 0.8.0`）：

```powershell
& $HOME/miniconda3/envs/mlexpfin/python.exe -m pip install hybridts==0.5.0
```

## 2. 验证口径

与 `forecast.py` 完全一致，保证可比：

- 数据：2013-07-01 ~ 2014-08-31，日频 427 天（`data_processing.load_daily_data` 读取，只读）
- 回测 origin：2014-05-31、2014-06-30、2014-07-31，各自预测未来 30 天
- 指标：每天的相对误差取平均（`purchase_mape`、`redeem_mape`），`weighted_mape_proxy = 0.45*purchase + 0.55*redeem`
- 对比对象：`hybridts`（Prophet+LightGBM）、`prophet_only`（框架内 Prophet 基线）、`weekday_base`（项目星期基线）、`project_lgbm`（项目 `forecast.py` 的 LightGBM，进程内训练）

HybridTS 侧配置：`holidays_country="CN"`、`holidays_state=None`、`paydays_set=None`（默认是巴西发薪日，对本项目无意义），Prophet 网格固定 `changepoint_prior_scale=0.05`，残差 LightGBM `n_estimators=200, lr=0.05, max_depth=3, strategy="recursive", fh=30`。

## 3. 结果

三个窗口平均（越小越好）：

| 模型 | purchase MAPE | redeem MAPE | weighted proxy |
|---|---|---|---|
| weekday_base（项目星期基线） | 0.1687 | 0.2472 | **0.2118** |
| project_lgbm（项目现有 LightGBM） | 0.1684 | 0.2549 | 0.2160 |
| prophet_only（HybridTS 的 Prophet 部分） | 0.2130 | 0.4369 | 0.3361 |
| hybridts（Prophet + LightGBM 残差） | 0.2238 | 0.4389 | 0.3421 |

关闭 Prophet 年度季节性后的消融（`results/ablation_no_yearly.csv`）：

| 模型 | purchase MAPE | redeem MAPE | weighted proxy |
|---|---|---|---|
| hybridts_no_yearly | 0.2782 | 0.2781 | 0.2781 |
| prophet_only_no_yearly | 0.2194 | 0.2932 | 0.2600 |

分窗口看，2014-06-30 窗口 HybridTS 的 redeem MAPE 高达 0.66（基线 0.24），是主要拖累；2014-05-31 窗口 purchase 也明显劣于基线。关掉年度季节性后误差从 0.3421 降到 0.2781，说明 427 天数据下 Prophet 年度季节性过拟合（Prophet 自己会警告 < 730 天不稳定），但即便如此仍远不及星期基线。

## 4. 为什么不适合本项目

1. **精度不达标**：最好情况（关年度季节性）仍比星期基线差约 31%，比项目现有 LightGBM 差约 29%。而且**残差修正这一步是负收益**（0.2781 vs 纯 Prophet 的 0.2600），LightGBM 只是把 Prophet 的偏差换了一种形式。
2. **没有可用的外生变量入口**：`ProphetModel` 只接受 `ds/y`，不能加 regressor；管道里也没有把 `yield_*`、`shibor_*`、用户活跃度等本项目关键特征（`make_origin_features` 里那 96 列）喂进去的接口。本项目目前的收益恰恰来自这些特征。
3. **季节结构不匹配**：这个包的设计重心是巴西零售日历（发薪日、母亲节、黑色星期五等），节假日/发薪日默认全是巴西的；本项目的日频规律主要是星期效应 + 月初月末效应 + 收益结转（周末顺延），Prophet 的"趋势 + 年/周季节性"结构表达不了这些。
4. **成本高**：每次 fit 都强制跑 Prophet 交叉验证（1 个参数 × 4 个 cutoff ≈ 20s/目标/窗口），两个目标三个窗口 ≈ 40s/窗口；项目 LightGBM 是秒级。做调参和模型搜索会被拖得很慢。
5. **数据量吃亏**：只有 427 天，不足两个完整年度，Prophet 的年度项不可识别；而 30 天 horizon 中 9 月正好跨月，趋势外推容易跑偏。
6. **API 摩擦**（实测）：`LightGBMModel` 的 `param_grid` 必须传，否则报 `'NoneType' object is not iterable`；`lgbm_regressor_params` 里必须塞 `strategy` 键；`forecast_final` 被 `.astype(int)` 截断；`fit_static`/`static_params` 那条快速路径管道根本不会调用；残差用 MAPE 做 sktime 选参，残差跨零时这个目标函数不可靠（实验中 depth 3/7 选的是 7，但即便纯 Prophet 也更好）。

## 5. 可以借鉴的地方

- "基线 + 残差修正"的两阶段思路本身没错，但本项目用 LightGBM 直接学 `log1p(truth) - log1p(基线)` 已经在做（`make_training_samples`），且带 96 维外生特征，比这个框架的实现更贴合数据。
- 若后续想换主线，值得投入的方向仍是：更强的星期/月内位置基线 + 特征工程 + 树模型/轻量 NN，而不是接入这个通用 Prophet 封装。

## 6. 原理层诊断（差距来自哪里）

前提：项目方法已调优，点对点比较本身不足以否定新方法。所以下面拆解误差来源，并给出"哪一处假设错配贡献了多少"。诊断脚本 `04_principle_diagnostics.py`。

### 6.1 主导原因：加性/绝对尺度参数化（贡献最大）

Prophet 在**绝对金额**（约 2~3 亿分）上拟合 `y = g(t) + s_weekly + s_yearly + h(t) + ε`，因此周/年季节项被估计成**固定绝对偏移量**。但这份数据的季节效应基本是乘性的，且相对振幅随时间漂移（`results/diag_series_structure.csv`）：

| 目标 | 周振幅/均值 2013Q3 → 2014Q3 | 日1-10/日21-31 均值比 |
|---|---|---|
| purchase | 0.880 / 0.592 / 0.630 / 0.534 / 0.561 | 0.887 → 0.800 → 1.162 → 1.112 |
| redeem | 0.424 / 0.776 / 0.837 / 0.548 / 0.573 | 0.637 → 0.672 → 0.818 → 0.926 |

固定绝对振幅在水平低时过度修正、水平高时修正不足，误差呈系统性而非随机。

量化验证（`diag_prophet_logspace.csv`）：**只把 Prophet 换到 log1p 空间拟合**（关年度季节性、不调参、不加节假日、无外生变量）：

| origin | purchase | redeem | weighted proxy |
|---|---|---|---|
| 2014-05-31 | 0.2039 | 0.3077 | 0.2610 |
| 2014-06-30 | 0.1389 | 0.1878 | 0.1658 |
| 2014-07-31 | 0.1526 | 0.2190 | 0.1891 |
| **平均** | 0.1651 | 0.2382 | **0.2053** |

对比：同空间 Prophet 0.2600 → log 空间 0.2053，已略优于星期基线 0.2118。也就是说**单是尺度假设这一项，就解释了大部分差距**；剩下的部分才归因于结构与信息集。

### 6.2 整窗水平偏置：框架没有任何水平锚定机制

`forecast_final = 趋势外推 + 日历哑变量的残差修正`，全程没有"最近 7/14/28 天观测水平"这种显式条件（残差模型只有 12 个日历特征，表达不了水平）。而这份数据的水平项是非平稳的（2014Q2 出现结构性抬升），于是残差留下整窗同号的偏置（`diag_bias.csv`）：

| 模型 | 目标 | MAPE | 平均带符号相对误差 | 若水平完全正确后的 MAPE |
|---|---|---|---|---|
| hybridts | redeem | 0.4389 | **+0.3310** | 0.2628 |
| prophet_only | redeem | 0.4369 | +0.3278 | 0.2711 |
| weekday_base | redeem | 0.2472 | +0.0803 | 0.2203 |
| project_lgbm | redeem | 0.2549 | +0.1029 | 0.2215 |

redeem 误差的一半是"整窗系统性高估 33%"，属于水平/趋势误判，不是日历形状问题。项目方法用 `lag_0/lag_1`、7/14/28/56 日均值、14 日趋势比把预测锚在当前水平上，因此不会出现整窗偏置。

补充观察（`diag_by_horizon.csv`）：项目的模型误差随 horizon 走远而上升（purchase 0.179→0.215），HybridTS 反而平坦但整体偏高——说明差距不是"多步误差累积"，而是**起点就偏**。

### 6.3 残差修正这一步在本数据上结构性失效

两阶段残差学习生效的前提是：主模型误差里存在**可被残差特征解释的结构**。这里残差的主要成分恰恰是低频、同号、跨 30 天持续的偏置，而 `LightGBMModel` 的输入只有 `is_weekend / is_month_start(定义为 day<10) / is_month_end / day_of_week / day_of_month / is_holiday / is_payday / days_since_payday`——**没有任何水平或趋势特征**，函数空间里没有"整体抬高/压低"这一维。

再叠加两处实现细节：`sktime make_reduction(strategy="recursive")` 把残差当自回归序列递推 30 步（残差近似白噪声时只放大方差）；选参用 sktime 的 `MeanAbsolutePercentageError`，而残差跨零、分母趋零，该目标本身病态（实测 depth 3 vs 7 的选择无实际意义）。

实测印证：残差阶段几乎不动偏置（+0.3278 → +0.3310），关闭年度季节性后 hybridts 0.2781 仍略差于纯 Prophet 0.2600。**即残差阶段是负收益。**

### 6.4 季节项覆盖不全：缺月内周期

Prophet 只有周/年季节性；这份数据的月内位置（月初/月末、收益结转日）是独立机制。log 空间方差分解（`diag_series_structure.csv`）：仅星期哑变量解释 5.4%（purchase）/2.9%（redeem），再叠加"日"哑变量升到 7.0% / 5.5%——月内位置与星期同量级。框架只把懂 `day_of_month` 的粗特征给了残差模型，没给 Prophet，也没有 `target_days_to_month_end / is_workday` 这类项目特征（`is_month_start` 还被实现成 `day < 10`）。

### 6.5 目标函数与评测指标错位

官方指标是每日相对误差。框架在绝对金额空间用 Prophet 自带 MAPE 选参（CV 只有 4 个 cutoff），残差选参也是 MAPE；项目在 log1p 空间用 `objective="regression_l1"` 拟合"相对基线的对数修正"，等价于优化中位相对误差，与指标对齐。加上项目 LGBM 的强正则（`num_leaves=10, max_depth=3, min_child_samples=300, reg_lambda=20`）把函数类压得很窄，427 天数据上方差小；而 Prophet 默认年 10 阶 + 周 3 阶 Fourier + 25 个 changepoint ≈ 60 个自由参数。

### 6.6 信息集差异（无法通过调参弥补）

`purchase = 直接购买 + 收益结转`，收益 = 余额 × 万份收益、且周末顺延；redeem 与消费/转出强相关。框架是纯单变量 `ds/y`，`ProphetModel` 只向 Prophet 透传模型参数，没有 `add_regressor` / `add_seasonality` / `growth` 的入口，因此 `yield_*`、`shibor_*`、`consume/transfer/balance/recorded_users` 这些项目特征**根本进不去**。这是设计边界，不是调参问题。

### 6.7 结论修正

不是因为"新方法没调优所以必然差"，而是：**它的默认参数化（加性/绝对尺度、无水平锚定、残差特征无水平维度）与这份数据的生成机制系统性错配**；把尺度这一条修正（log 空间）就能追平基线，说明骨架（趋势+周季节性）可用，但要继续追平/超过项目方法，需要补月内季节、水平锚定、外生变量——这三样恰好是项目现有实现已经做掉的，而框架既没提供入口也没提供机制。因此它的可复用价值（残差修正工程）在本项目里已被 `make_training_samples` + LightGBM 更贴合地覆盖，前景仍然低。

## 7. 脚本说明

全部脚本只读根目录数据，产物统一写到 `results/`（该目录被 `.gitignore` 忽略，可随时重跑生成）。

| 脚本 | 作用 |
|---|---|
| `01_smoke.py` | 接口连通性。用 CN 节假日、关掉默认的巴西发薪日，跑通 `fit` / `predict`，打印自动生成的特征列、耗时、输出列名，确认这套 API 在本项目数据上可用 |
| `02_backtest.py` | 主对比。与 `forecast.py` 完全同口径：回测 origin 2014-05-31 / 06-30 / 07-31，30 天跨度，目标 purchase / redeem，指标为逐日相对误差均值与 `weighted_mape_proxy`。对比 hybridts、框架内 Prophet 基线、项目星期基线、项目现有 LightGBM（进程内训练，不落盘） |
| `03_ablation.py` | 消融。给 HybridTS 最有利的设定（关闭 Prophet 年度季节性），看能否追平基线；同时用 depth 3 / 7 的网格诊断"残差模型以 MAPE 选参"是否可靠（残差跨零时分母趋零） |
| `04_principle_diagnostics.py` | 原理层归因。用已有回测明细做误差拆解：MAPE 随 horizon 分段、误差的月内位置偏差、整体水平偏置 vs 残余波动；用原始序列算周振幅/月内振幅随水平的变化（加性 vs 乘性证据）与 log 空间方差解释率；最后用 log 空间 Prophet 对照量化尺度假设的影响 |

## 8. 复现与产物

```powershell
cd 'c:/Users/28943/OneDrive/1_ML_EXP/Tianchi_Purchase_Redemption'
& $HOME/miniconda3/envs/mlexpfin/python.exe hybridts_test/01_smoke.py                 # 接口连通性，约 30s
& $HOME/miniconda3/envs/mlexpfin/python.exe hybridts_test/02_backtest.py              # 主对比，约 3min
& $HOME/miniconda3/envs/mlexpfin/python.exe hybridts_test/03_ablation.py              # 消融 + 选参诊断，约 3min
& $HOME/miniconda3/envs/mlexpfin/python.exe hybridts_test/04_principle_diagnostics.py # 原理层诊断，约 1min
```

产物（`results/`）：

| 文件 | 内容 |
|---|---|
| `backtest_metrics.csv` | 每个窗口 × 每个模型的明细指标 |
| `backtest_summary.csv` | 三窗口平均 |
| `backtest_detail.csv` | 逐日实际值与各模型预测值 |
| `ablation_no_yearly.csv` | 关闭年度季节性的结果 |
| `diag_by_horizon.csv` | MAPE 按预测天数分段 |
| `diag_by_month_position.csv` | 误差按月内位置分段（含带符号偏差） |
| `diag_bias.csv` | 整体水平偏置分解 |
| `diag_series_structure.csv` | 周/月内振幅随水平变化、log 空间方差解释率 |
| `diag_prophet_logspace.csv` | log 空间 Prophet 对照结果 |
