# 项目说明

天池学习赛 Purchase Redemption：用 2013-07-01 ~ 2014-08-31 的日频数据，预测 2014-09 每天的全平台申购总额与赎回总额（单位：分）。赛事要求见 `天池.md`。

## 当前项目方法

正式入口为 `correction.py`：复用 `forecast.py` 的 LightGBM 基础预测，依次应用假期四阶段校准和逐日百分比修正。当前配置沿用 `calendar_reference_calibration_test` 最新结果（±1% 偏移已归零），保留两层取整：阶段结果先取整到分，再应用每日百分比并取整。`forecast.py` 单独运行仍只输出基础模型结果；其输出目录固定在仓库根目录，不依赖启动位置。

在根目录执行：

```powershell
python -B correction.py
```

结果写入新的 `output_correction_时间戳/`，其中 `tc_comp_predict_table.csv` 为正式提交：无表头，30 行，依次为日期、申购、赎回，金额单位为整数分。`september_predictions.tsv` 记录阶段金额、每日百分比和最终金额；`correction_config.json` 为本次逐日配置快照；`phase/` 保存阶段配置、历史回测、系数和阶段提交。可用 `--run-name 名称` 指定结果目录后缀。

| 文件 | 用途 |
|---|---|
| `correction.py` | 假期阶段校准、回测和逐日修正的统一入口，复用基础训练函数 |
| `correction_config.json` | 30 天申购/赎回的 `offset_percent`；10 表示上调 10%，0 表示保持阶段金额；`phase_config` 相对本配置文件定位 |
| `holiday_phase_config.json` | 四阶段先验、方向、幅度和手工覆盖值 |
| `holiday_calendar.py` | 从中心日距离实验迁入的短假日历；未向基础模型追加距离特征 |

只调整每日百分比时可复用已有阶段提交：

```powershell
python -B correction.py --base output_correction_上次运行/phase/tc_comp_predict_table.csv --run-name manual_01
```

只运行阶段校准和回测时，使用 `--phase-only`，产物写入 `output_phase_时间戳/`。

```powershell
python -B correction.py --phase-only
```

`--config` 可按模式指定逐日配置或阶段配置。完整流程直接使用取整后的阶段金额做逐日修正，同时导出阶段提交供复用。同名产物内容不同时，需指定新的 `--run-name`。正式运行不依赖实验目录及其 CSV；迁移复核通过后，三个对应实验目录及 `backup/` 已移入系统回收站。过程与历史依据见 [日历参考校准记录](日历参考校准记录.md)、[假期阶段校准记录](假期阶段校准记录.md)、[假期中心日距离记录](假期中心日距离记录.md)。百分比来自参考提交校准，与参考的距离不代表真实预测误差或线上分数。

2026-12-07 迁移验证：完整重训后的阶段与最终提交分别与原阶段归档、最新 `to_160_clip_3` 结果的全部 60 个金额一致。验证产物见 [提交文件](output_correction_migration_20261207/tc_comp_predict_table.csv)。

## 数据准备

仓库已包含原始数据压缩包、绘图参考提交和当前结果归档，不需要本机用户名、固定 Conda 安装路径或相邻工程。使用 Python 3.12，在已激活的独立环境中执行：

```powershell
python -m pip install -r requirements.txt
python -B prepare_data.py
python -B correction.py
```

本机继续使用现有 `mlexpfin` 环境即可；其他主机可自行创建 Conda 或 venv 环境，环境名不限。`prepare_data.py` 以脚本位置定位压缩包和 `data/`，只解压缺少的文件，保留所有已有 CSV。原始 CSV 不纳入 Git，同步仓库中的 `Purchase Redemption Data.zip` 后即可准备数据。

### 绘图与跨主机验证

```powershell
python -B plot_compare_test/plot_compare.py
python -B plot_compare_test/plot_compare_similarity_minmax.py
python -B holiday_compare_test/plot_holiday_compare.py
python -B portability_test/verify.py
```

对比图默认读取仓库内 `plot_compare_test/reference_submissions/` 的两份参考 CSV，保留原来的标签、顺序和比较方式。`TIANCHI_REFERENCE_DIR` 仅作为显式可选覆盖，兼容已有外部参考工程；正常运行不需要设置。所有脚本按自身位置定位输入和输出，可以从其他工作目录启动。

`portability_test/verify.py` 会新建隔离副本，仅复制 Git 跟踪及未忽略的项目文件，从数据包准备数据；清除外部参考环境变量，并禁止验证子进程访问原工作区和相邻参考工程。它执行主流程、基础模型、阶段入口及各绘图模式，并逐项比较当前归档的 60 个预测金额。结果、提交 CSV 和日志保留在被 Git 忽略的 `portability_test/runs/`，不覆盖现有输出。此验证使用当前解释器，不替代其他操作系统上的实际运行验证。

### 分析 Notebook（可选）

```powershell
python -m pip install -r requirements-notebook.txt
python -B portability_test/verify.py --notebook
```

在 IDE 或 Jupyter 中选择当前环境的 Python 内核，从仓库根目录打开 `数据可视化与特征分析.ipynb`。数据包不包含额外的 `date_label.csv`；缺少时只跳过该项额外核验，仍执行原始流水的校验和全部分析；本机已有该文件时继续逐日核对。字体按系统可用字体选择，未安装中文字体的主机需自行补充字体以完整显示中文。

## 基础模型架构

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
  │ 金额 = expm1(log1p(基线) + clip(修正量, -3, 3))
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
- 预测对修正量做 `[-3, 3]` 截断后指数还原，并截到非负。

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
| `forecast.py` | 基础模型：训练、月度回测、全量重训、预测与导出；正式校准入口见 `correction.py` |
