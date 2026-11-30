"""STL+ARIMA 的消融：定位差距来源，并检验“换个水平项”能否追上基线。

三个问题：
1. log 空间是否必要（对比直接用金额建模）；
2. 周季节项用几个周期平均更稳；
3. 差距是否主要来自 ARIMA 的趋势外推——换成“趋势保持”或“水平校准”能否追上项目基线。

产物：stl_arima_test/results/ablation_*.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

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
from stl_arima import (  # noqa: E402
    apply_dom,
    arima_forecast,
    cycle_component,
    dom_factors,
    forecast_stl,
    from_log,
    future_index,
    to_log,
)

ORIGINS = [
    pd.Timestamp("2014-05-31"),
    pd.Timestamp("2014-06-30"),
    pd.Timestamp("2014-07-31"),
]


def stl_variant(
    series,
    horizon,
    *,
    level_mode="arima",
    span=14,
    season_cycles=4,
    use_dom=True,
    use_log=True,
    period=7,
):
    """STL(单周期) 的三种水平项处理方式。

    arima  : 对去季节后的趋势+残差跑 ARIMA（原方案）
    flat   : 趋势保持最后值，只对 STL 残差跑 ARIMA
    anchor : 保留 ARIMA 的形状，但把整窗水平平移到最近 span 天的去季节均值
    """
    series = series.astype(float)
    y = to_log(series) if use_log else series.copy()
    target_index = future_index(series, horizon)

    stl = STL(y, period=period, robust=True).fit()
    factors = dom_factors(y - stl.trend - stl.seasonal) if use_dom else None

    level_series = y - stl.seasonal
    if factors is not None:
        level_series = level_series - apply_dom(factors, level_series.index)

    if level_mode == "flat":
        resid_fc, order = arima_forecast(stl.resid, horizon)
        level_fc = float(stl.trend.iloc[-1]) + resid_fc
    else:
        level_fc, order = arima_forecast(level_series, horizon)
        if level_mode == "anchor":
            shift = float(level_series.iloc[-span:].mean()) - float(level_fc[:span].mean())
            level_fc = level_fc + shift

    total = level_fc + cycle_component(
        stl.seasonal, y.index, target_index, period, season_cycles
    )
    if factors is not None:
        total = total + apply_dom(factors, target_index)

    pred = from_log(total) if use_log else np.maximum(total, 0.0)
    return pd.Series(pred, index=target_index), order


CONFIGS = {
    "log+dom（主方案）": lambda s, h: stl_variant(s, h),
    "level 空间+dom": lambda s, h: stl_variant(s, h, use_log=False),
    "周季节 cycles=1": lambda s, h: stl_variant(s, h, season_cycles=1),
    "周季节 cycles=8": lambda s, h: stl_variant(s, h, season_cycles=8),
    "无月内日效应": lambda s, h: stl_variant(s, h, use_dom=False),
    "趋势保持+残差ARIMA": lambda s, h: stl_variant(s, h, level_mode="flat"),
    "水平校准(14天)": lambda s, h: stl_variant(s, h, level_mode="anchor", span=14),
    "水平校准(28天)": lambda s, h: stl_variant(s, h, level_mode="anchor", span=28),
}


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    rows = []

    for origin in ORIGINS:
        print(f"\n=== origin {origin:%Y-%m-%d} ===", flush=True)
        forecast_index = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        truth = daily.loc[forecast_index, TARGETS]
        features = make_forecast_features(daily, origin)

        baseline = pd.DataFrame(
            {t: features[f"{t}_baseline"] for t in TARGETS}, index=forecast_index
        )
        rows.append({"origin": origin.strftime("%Y-%m-%d"), "config": "weekday_baseline", **evaluate(truth, baseline)})

        for name, factory in CONFIGS.items():
            block = pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
            orders = []
            for target in TARGETS:
                pred, order = factory(daily.loc[:origin, target], HORIZON)
                block[target] = pred.to_numpy()
                orders.append(order)
            rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "config": name,
                    "orders": str(orders),
                    **evaluate(truth, block),
                }
            )
            print(f"  {name}: {rows[-1]['weighted_mape_proxy']:.4f}", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULT_DIR / "ablation_metrics.csv", index=False, encoding="utf-8-sig")

    summary = (
        metrics.groupby("config")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]]
        .mean()
        .sort_values("weighted_mape_proxy")
    )
    summary.to_csv(RESULT_DIR / "ablation_summary.csv", encoding="utf-8-sig")
    print("\n=== 消融：三窗口平均 ===")
    print(summary.to_string(float_format="%.4f"))

    main_summary = pd.read_csv(RESULT_DIR / "backtest_summary.csv", index_col=0)
    print("\n=== 参照：主对比（01_backtest.py）===")
    print(main_summary.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
