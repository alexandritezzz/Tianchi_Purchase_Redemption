"""回测窗口配置，以及可复用部分（一次分解、多次组装）的 STL 预测件。"""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from stl_arima import (
    apply_dom,
    arima_forecast,
    cycle_component,
    dom_factors,
    from_log,
    future_index,
    to_log,
)

ORIGINS = [
    pd.Timestamp("2014-02-28"),
    pd.Timestamp("2014-03-31"),
    pd.Timestamp("2014-04-30"),
    pd.Timestamp("2014-05-31"),
    pd.Timestamp("2014-06-30"),
    pd.Timestamp("2014-07-31"),
]

SPANS = [7, 14, 21, 28, 42, 56]


def decompose(series, horizon, *, period=7, season_cycles=4, use_dom=True):
    """STL 分解 + ARIMA 只做一次，后续不同水平处理共用同一份结果。"""
    series = series.astype(float)
    y = to_log(series)
    target_index = future_index(series, horizon)

    stl = STL(y, period=period, robust=True).fit()
    factors = dom_factors(y - stl.trend - stl.seasonal) if use_dom else None
    level_series = y - stl.seasonal
    if factors is not None:
        level_series = level_series - apply_dom(factors, level_series.index)

    level_fc, order = arima_forecast(level_series, horizon)
    seasonal_fc = cycle_component(stl.seasonal, y.index, target_index, period, season_cycles)
    dom_fc = apply_dom(factors, target_index) if factors is not None else 0.0

    return {
        "level_series": level_series,
        "level_fc": level_fc,
        "seasonal_fc": seasonal_fc,
        "dom_fc": dom_fc,
        "order": order,
        "target_index": target_index,
    }


def compose(parts, span=None):
    """组装回金额；span 给出时把 ARIMA 水平项校准到最近 span 天的去季节均值。"""
    level_fc = parts["level_fc"]
    if span is not None:
        recent = float(parts["level_series"].iloc[-span:].mean())
        level_fc = level_fc + (recent - float(level_fc[:span].mean()))
    total = level_fc + parts["seasonal_fc"] + parts["dom_fc"]
    return pd.Series(from_log(total), index=parts["target_index"])
