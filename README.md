# 项目说明

天池学习赛 Purchase Redemption：用 2013-07-01 ~ 2014-08-31 的日频数据，预测 2014-09 每天的全平台申购总额与赎回总额（单位：分）。赛事要求见 `天池.md`。

## 数据准备

拉取仓库后解压 `Purchase Redemption Data.zip`，把其中 csv 全部放到 `data/`（单个 csv 超过 100MB，未直接上传）。依赖见 `requirements.txt`（Python 3.12）。

## 预测架构

核心思想是「星期基线锚定水平 + LightGBM 学习对数空间的相对修正」，申购与赎回分别建模。

```
data/*.csv
  │ data_processing.load_daily_data：校验、按日汇总、合并利率
  ▼
日频汇总表
  │ features.make_origin_features / make_forecast_features
  ▼
每个 origin 的特征 + 未来 30 天逐日展开 + 星期基线
  │ 标签 = log1p(真值) - log1p(基线)
  ▼
LightGBM × 2（purchase / redeem 各一个，各用一份特征白名单）
  │ 金额 = expm1(log1p(基线) + clip(修正量, -2, 2))
  ▼
月度回测 → 全量重训 → 2014-09 提交文件
```

### 1. 数据层 `data_processing.py`

- 只读取到 `TRAIN_END = 2014-08-31`，避免测试期泄漏。
- 校验：用户-日期不重复、金额非空非负、日历不允许缺整天（缺整天直接报错，不补零）。
- 按日汇总申购、赎回、直接申购、收益、消费、转出、余额、活跃用户数。
- 左连收益率表（`yield_*`）与 Shibor 表（`shibor_*`），只在完整日历上 `ffill`，不用 `bfill`。

### 2. 特征层 `features.py` + `task_features.py`

- `make_origin_features`：所有特征截止于预测时点 origin。含 origin 日历、申购/赎回的 lag(0/1/6/7/13/27)、7/14/28/56 日均值与变异系数、14 日趋势比、用户行为量、利率水平与 7 日变化，以及 `consume_share_28`、`income_share_28`。
- 星期基线：同一星期几的 `0.7 × 近 28 天均值 + 0.3 × 近 56 天均值`，既是水平锚，也是标签的参照点。
- `make_forecast_features`：未来 30 天逐日一行，加入 `horizon`、目标日日历（星期、周末、工作日、月初月末、距月末天数）与两个目标的星期基线。
- 标签是相对基线的对数修正，因此模型输出必须加回基线才能还原金额。
- `TASK_FEATURES`：两个任务各自的特征白名单，仅列出的特征参与训练与预测；注释掉的行表示已关闭但保留以便回溯。`{task}_baseline` 由 `task_feature_columns` 强制保留。
- 训练样本按滑动 origin 生成，每个 origin 30 个样本，共享历史，不是独立观测。

### 3. 模型层 `forecast.py`

- 每个目标一个 `LGBMRegressor`：`objective=regression_l1`，强正则（`num_leaves=7`、`max_depth=3`、`min_child_samples=300`、`reg_lambda=20`），匹配 427 天样本量与逐日相对误差指标。
- 回测时训练集按 `label_date <= origin` 截断，只用当时可见的标签。
- 预测对修正量做 `[-2, 2]` 截断后指数还原，并截到非负。

### 4. 回测与产出

- 固定参数、固定回测 origin = 2014-05-31 / 06-30 / 07-31，各预测 30 天；每个窗口同时输出 LightGBM 与星期基线，用于判断模型是否真的优于基线。
- 指标：逐日相对误差均值（`purchase_mape`、`redeem_mape`），`weighted_mape_proxy = 0.45 × purchase + 0.55 × redeem` 仅作参照，不是官方积分。
- 最终用截止 8-31 的全部标签重训，预测 2014-09-01 ~ 09-30。输出目录 `output_时间戳`：
  - `tc_comp_predict_table.csv` 提交文件（无表头）、`prediction_preview.csv` 带表头版本
  - `backtest_metrics.csv`、`backtest_predictions.csv`
  - `{purchase,redeem}_lightgbm.txt`、`{purchase,redeem}_feature_importance.csv`、`config.json`

## 脚本说明

### 根目录

| 文件 | 作用 |
|---|---|
| `data_processing.py` | 数据读取与校验、按日汇总、合并利率表、生成训练样本 |
| `features.py` | 预测时点特征与未来 30 天特征构造，含星期基线 |
| `task_features.py` | 两个任务各自的特征白名单（当前生效配置） |
| `forecast.py` | 主流程：训练、月度回测、全量重训、预测与导出；运行 `python forecast.py` |
| `grid_search.py` | 网格调参：复用同一批样本与回测窗口，只回测、不生成提交文件、不改 `forecast.py` 中的参数 |
| `backup/task_features_baseline.py` | 早期特征清单存档，不参与运行 |

`grid_search.py` 细节：默认搜索 `PARAM_GRID`（8 组）；输出 `grid_search_时间戳/`，每组结果在 `trial_编号/`，汇总为 `grid_search_results.csv`，最佳参数为 `best_params.json`；可用 `--grid params.json --output-dir 目录` 指定自定义网格。回测月份属于验证集，最终评估建议另留未参与选参的窗口。

### `stl_arima_test/`（探索性，结论：前景低）

验证「STL 分解 + ARIMA」能否替代或补充主线。结论：原样使用比星期基线差 8%~10%，ARIMA 在 30 天外推上贡献接近零，值得借鉴的只有 log 空间建模、多周期平均的周季节、日号表达的月内效应、水平锚定。

| 文件 | 作用 |
|---|---|
| `stl_arima.py` | 核心：STL/MSTL 分解、ARIMA 定阶与预测、周季节相位平均、月内日因子、节假日哑变量 |
| `harness.py` | 回测窗口配置与「一次分解、多次组装」的复用件 |
| `01_backtest.py` | 主对比：5 个 STL/ARIMA 候选 vs 两个项目基线 |
| `02_diagnostics.py` | 整窗偏置、按 horizon 与月内位置的误差拆解、序列结构与残差检验、出图 |
| `03_ablation.py` | log/level 空间、周季节周期数、趋势处理方式、水平校准消融 |
| `04_robustness.py` | 6 个回测窗口的胜负统计与水平校准天数敏感性 |
| `05_arima_value.py` | 用朴素水平替换 ARIMA，量化 ARIMA 的实际贡献 |
| `06_onehot_exog.py` | one-hot 日历特征的增量解释力、共线性与回测 |

结论与证据详见 `stl_arima_test/README.md`，产物写入 `stl_arima_test/results/`。

### `hybridts_test/`（探索性，结论：前景低）

验证第三方包 `hybridts`（Prophet + LightGBM 残差修正）在本项目的前景。结论：明显不如星期基线，且是无外生变量入口的单变量框架，与数据生成机制错配。

| 文件 | 作用 |
|---|---|
| `01_smoke.py` | 接口连通性验证：CN 节假日、跑通 `fit` / `predict` |
| `02_backtest.py` | 与 `forecast.py` 同口径的主对比 |
| `03_ablation.py` | 关闭 Prophet 年度季节性的消融与残差选参诊断 |
| `04_principle_diagnostics.py` | 误差归因：尺度假设、水平偏置、残差修正有效性、信息集差异 |

结论与证据详见 `hybridts_test/README.md`，产物写入 `hybridts_test/results/`。
