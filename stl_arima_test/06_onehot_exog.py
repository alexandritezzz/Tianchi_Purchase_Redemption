"""引入 one-hot 离散特征（weekday / weekend / 节假日 / 调休 / 月初末）是否还可用。

三个问题：
1. 哪些离散信息在 STL 分解之后还剩下增量（否则加了只是共线）；
2. 现有管道能否直接接这些列（SARIMAX 的 exog 入口），会不会奇异/病态；
3. 真接进去之后回测有没有收益（6 窗口）。

产物：stl_arima_test/results/onehot_*.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULT_DIR = HERE / "results"
RESULT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from data_processing import (  # noqa: E402
    HORIZON,
    TARGETS,
    TRAIN_END,
    load_daily_data,
    make_forecast_features,
)
from forecast import evaluate  # noqa: E402
from harness import ORIGINS  # noqa: E402
from stl_arima import (  # noqa: E402
    apply_dom,
    arima_forecast,
    calendar_dummies,
    cycle_component,
    dom_factors,
    from_log,
    future_index,
    to_log,
)

POOLED = ["is_stat_holiday", "is_pre_holiday", "is_post_holiday"]
RICH = POOLED + ["is_makeup_workday", "is_month_start_3", "is_month_end_3"]
INDIVIDUAL = ["is_mid_autumn", "is_national_day", "is_spring_festival", "is_pre_holiday", "is_post_holiday"]
WEEKDAY = [f"weekday_{i}" for i in range(1, 7)]


def r2_with(y, columns):
    """给定日历列在 y 上的解释力（含截距），用于判断 STL 之后还剩多少信号。"""
    values = y.to_numpy(dtype=float)
    design = calendar_dummies(y.index, y.index, columns)[0].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(values)), design])
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    resid = values - design @ coef
    return 1 - float(resid.var() / values.var())


def design_check(hist_index, columns):
    """检查加入这些列后设计矩阵是否奇异/病态。"""
    design = calendar_dummies(hist_index, hist_index, columns)[0].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(design)), design])
    return {
        "n_columns": design.shape[1] - 1,
        "rank": int(np.linalg.matrix_rank(design)),
        "cond": float(np.linalg.cond(design)),
        "singular": bool(np.linalg.matrix_rank(design) < design.shape[1]),
    }


def forecast_with_exog(series, horizon, columns=None, span=28):
    """STL(7) + ARIMA + 水平校准，可选把日历哑变量作为 SARIMAX 外生项。"""
    y = to_log(series)
    target_index = future_index(series, horizon)
    stl = STL(y, period=7, robust=True).fit()

    factors = dom_factors(y - stl.trend - stl.seasonal)
    level_series = y - stl.seasonal - apply_dom(factors, y.index)

    exog = exog_future = None
    if columns:
        exog, exog_future = calendar_dummies(series.index, target_index, columns)

    level_fc, order = arima_forecast(level_series, horizon, exog=exog, exog_future=exog_future)
    level_fc = level_fc + (
        float(level_series.iloc[-span:].mean()) - float(level_fc[:span].mean())
    )

    total = level_fc + cycle_component(stl.seasonal, y.index, target_index, 7, 4)
    total = total + apply_dom(factors, target_index)
    return pd.Series(from_log(total), index=target_index), {
        "order": order,
        "n_exog": 0 if exog is None else int(exog.shape[1]),
    }


def forecast_sarimax_onehot(series, horizon, columns, span=28):
    """不做 STL，直接把全套 one-hot 当作 SARIMAX 外生项（用户设想的最直接做法）。"""
    y = to_log(series)
    target_index = future_index(series, horizon)
    exog, exog_future = calendar_dummies(series.index, target_index, columns)

    level_fc, order = arima_forecast(y, horizon, exog=exog, exog_future=exog_future)
    level_fc = level_fc + (float(y.iloc[-span:].mean()) - float(level_fc[:span].mean()))
    return pd.Series(from_log(level_fc), index=target_index), {
        "order": order,
        "n_exog": int(exog.shape[1]),
    }


CONFIGS = {
    "anchor28（无 exog）": lambda s, h: forecast_with_exog(s, h),
    "anchor28+节日池化": lambda s, h: forecast_with_exog(s, h, POOLED),
    "anchor28+日历全套": lambda s, h: forecast_with_exog(s, h, RICH),
    "anchor28+逐节日": lambda s, h: forecast_with_exog(s, h, INDIVIDUAL),
    "无STL+onehot全套": lambda s, h: forecast_sarimax_onehot(s, h, WEEKDAY + RICH),
}


def part_a(daily, origin):
    """STL 之后的增量解释力与设计矩阵共线性。"""
    rows = []
    groups = {
        "weekday_1-6": WEEKDAY,
        "is_weekend": ["is_weekend"],
        "is_workday": ["is_workday"],
        "is_stat_holiday": ["is_stat_holiday"],
        "pre/post_holiday": ["is_pre_holiday", "is_post_holiday"],
        "is_makeup_workday": ["is_makeup_workday"],
        "month_start/end": ["is_month_start_3", "is_month_end_3"],
        "逐节日(3个)": ["is_mid_autumn", "is_national_day", "is_spring_festival"],
    }
    for target in TARGETS:
        history = daily.loc[:origin, target]
        y = to_log(history)
        stl = STL(y, period=7, robust=True).fit()
        deseasonalized = y - stl.seasonal
        resid = y - stl.trend - stl.seasonal

        for name, columns in groups.items():
            rows.append(
                {
                    "target": target,
                    "group": name,
                    "r2_on_deseasonalized": r2_with(deseasonalized, columns),
                    "r2_on_stl_residual": r2_with(resid, columns),
                    **design_check(history.index, columns),
                }
            )

    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "onehot_redundancy.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== A. STL(7) 之后这些列的增量解释力（历史截止 {origin:%Y-%m-%d}）===")
    print(
        table.pivot_table(
            index="group",
            columns="target",
            values=["r2_on_deseasonalized", "r2_on_stl_residual"],
        ).to_string(float_format="%.4f")
    )

    counts = pd.DataFrame(
        {
            "非零天数": calendar_dummies(daily.loc[:origin].index, daily.loc[:origin].index, RICH + ["is_mid_autumn", "is_national_day", "is_spring_festival"])[0].sum(),
        }
    )
    counts.to_csv(RESULT_DIR / "onehot_nonzero_counts.csv", encoding="utf-8-sig")
    print("\n=== 各哑变量在历史窗口内的非零天数 ===")
    print(counts.to_string(float_format="%.0f"))

    print("\n=== 设计矩阵共线性检查（非零天数相同的列容易病态）===")
    for name, columns in [
        ("weekday_1-6 + is_weekend", WEEKDAY + ["is_weekend"]),
        ("is_weekend + is_workday", ["is_weekend", "is_workday"]),
        ("RICH", RICH),
        ("RICH + weekday_1-6", WEEKDAY + RICH),
    ]:
        check = design_check(daily.loc[:origin].index, columns)
        print(f"  {name}: {check}")
    return table


def part_b(daily):
    rows = []
    for origin in ORIGINS:
        print(f"\n=== origin {origin:%Y-%m-%d} ===", flush=True)
        forecast_index = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        truth = daily.loc[forecast_index, TARGETS]
        features = make_forecast_features(daily, origin)

        baseline = pd.DataFrame(
            {t: features[f"{t}_baseline"] for t in TARGETS}, index=forecast_index
        )
        rows.append(
            {"origin": origin.strftime("%Y-%m-%d"), "config": "weekday_baseline", **evaluate(truth, baseline)}
        )

        for name, factory in CONFIGS.items():
            block = pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
            infos = []
            for target in TARGETS:
                pred, info = factory(daily.loc[:origin, target], HORIZON)
                block[target] = pred.to_numpy()
                infos.append(info)
            rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "config": name,
                    "n_exog": infos[0]["n_exog"],
                    "orders": str([i["order"] for i in infos]),
                    **evaluate(truth, block),
                }
            )
            print(f"  {name}: {rows[-1]['weighted_mape_proxy']:.4f}", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULT_DIR / "onehot_metrics.csv", index=False, encoding="utf-8-sig")
    summary = (
        metrics.groupby("config")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]]
        .mean()
        .sort_values("weighted_mape_proxy")
    )
    summary.to_csv(RESULT_DIR / "onehot_summary.csv", encoding="utf-8-sig")

    print("\n=== B. 6 窗口平均 ===")
    print(summary.to_string(float_format="%.4f"))
    print("\n=== 逐窗口 weighted proxy ===")
    print(
        metrics.pivot(index="origin", columns="config", values="weighted_mape_proxy").to_string(
            float_format="%.4f"
        )
    )


def part_c(daily):
    """逐节日哑变量的系数是否可估：看 t 值与标准误。"""
    origin = pd.Timestamp("2014-07-31")
    rows = []
    for target in TARGETS:
        history = daily.loc[:origin, target]
        y = to_log(history)
        stl = STL(y, period=7, robust=True).fit()
        level_series = y - stl.seasonal
        exog = calendar_dummies(history.index, history.index, INDIVIDUAL)[0]
        fit = SARIMAX(level_series, exog=exog, order=(1, 1, 1), trend="n").fit(disp=False, maxiter=200)
        for column in exog.columns:
            coef = float(fit.params[column])
            bse = float(fit.bse[column])
            rows.append(
                {
                    "target": target,
                    "column": column,
                    "coef": coef,
                    "std_err": bse,
                    "t": coef / bse if bse > 0 else np.nan,
                    "nonzero_days": int(exog[column].sum()),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "onehot_coef_stability.csv", index=False, encoding="utf-8-sig")
    print("\n=== C. 逐节日哑变量的系数稳定性（origin 2014-07-31, ARIMA(1,1,1)）===")
    print(table.to_string(index=False, float_format="%.3f"))


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    part_a(daily, pd.Timestamp("2014-07-31"))
    part_b(daily)
    part_c(daily)


if __name__ == "__main__":
    main()
