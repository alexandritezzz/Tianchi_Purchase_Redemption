"""STL/MSTL 分解 + ARIMA 的核心实现与共用工具。

只读取根目录数据，不写入根目录任何文件。
统一在 log1p 空间建模：金额序列的季节效应基本是乘性的（见 hybridts_test 诊断）。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from chinese_calendar import get_holiday_detail, is_holiday, is_workday
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

# 去除周季节后的水平项已较平滑，d 只取 0/1，控制拟合次数。
ORDER_GRID = [(p, d, q) for p in range(3) for d in range(2) for q in range(3)]


@dataclass
class ForecastResult:
    pred: pd.Series
    info: dict = field(default_factory=dict)


# 工具
def to_log(series):
    return np.log1p(series.astype(float))


def from_log(values):
    return np.maximum(np.expm1(np.asarray(values, dtype=float)), 0.0)


def future_index(series, horizon):
    return pd.date_range(
        series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )


def cycle_component(values, index, target_index, period, cycles):
    """STL 季节项是严格周期项，按相位对最近 cycles 个周期取平均后映射到未来。"""
    values = np.asarray(values, dtype=float)
    keep = min(len(values), period * cycles)
    tail = values[len(values) - keep :]
    anchor = index[-1]
    phase = np.asarray((index[len(index) - keep :] - anchor).days) % period
    total = np.zeros(period)
    count = np.zeros(period)
    np.add.at(total, phase, tail)
    np.add.at(count, phase, 1)
    pattern = np.divide(total, count, out=np.zeros(period), where=count > 0)
    target_phase = np.asarray((target_index - anchor).days) % period
    return pattern[target_phase]


def dom_factors(resid, lam=5.0):
    """月内日效应因子（log 空间），向 0 收缩以免样本稀疏的日号过拟合。"""
    frame = pd.DataFrame({"dom": resid.index.day.to_numpy(), "v": resid.to_numpy()})
    grouped = frame.groupby("dom")["v"]
    median = grouped.median()
    count = grouped.size()
    return median * (count / (count + lam))


def apply_dom(factors, index):
    return factors.reindex(pd.Index(index.day)).fillna(0.0).to_numpy(dtype=float)


def holiday_dummies(hist_index, target_index):
    """法定节假日/节前/节后哑变量，未来日期由已知的放假安排给出。"""
    start = min(hist_index.min(), target_index.min()) - pd.Timedelta(days=7)
    end = max(hist_index.max(), target_index.max()) + pd.Timedelta(days=7)
    full = pd.date_range(start, end, freq="D")

    work = np.array([is_workday(d.date()) for d in full], dtype=bool)
    off = ~work
    weekend = full.dayofweek.to_numpy() >= 5
    stat_holiday = off & ~weekend  # 含调休的法定节假日

    frame = pd.DataFrame(
        {
            "holiday": stat_holiday.astype(float),
            "pre_holiday": (work & np.r_[off[1:], False]).astype(float),
            "post_holiday": (work & np.r_[False, off[:-1]]).astype(float),
        },
        index=full,
    )

    hist = frame.loc[hist_index]
    # 历史窗口内无变异的哑变量会导致设计矩阵奇异，直接丢弃。
    keep = hist.std() > 0
    return hist.loc[:, keep], frame.loc[target_index, keep]


# 通用日历哑变量：一次构造全部候选列，再按需选取
HOLIDAY_KIND_NAMES = {
    "Mid-autumn Festival": "mid_autumn",
    "National Day": "national_day",
    "Spring Festival": "spring_festival",
    "Labour Day": "labour_day",
    "Dragon Boat Festival": "dragon_boat",
    "Tomb-sweeping Day": "qingming",
    "New Year's Day": "new_year",
}


def calendar_frame(start, end):
    """在完整日历上构造 all-in 的日历哑变量，避免逐列重复计算。"""
    full = pd.date_range(start, end, freq="D")
    details = [get_holiday_detail(d.date()) for d in full]
    is_hol = np.array([flag for flag, _ in details], dtype=bool)
    names = [name for _, name in details]

    work = np.array([is_workday(d.date()) for d in full], dtype=bool)
    off = ~work
    weekend = full.dayofweek.to_numpy() >= 5

    columns = {
        "is_weekend": weekend.astype(float),
        "is_workday": work.astype(float),
        "is_stat_holiday": (is_hol & ~weekend).astype(float),
        "is_makeup_workday": (work & weekend).astype(float),
        "is_pre_holiday": (work & np.r_[off[1:], False]).astype(float),
        "is_post_holiday": (work & np.r_[False, off[:-1]]).astype(float),
        "is_month_start_3": (full.day <= 3).astype(float),
        "is_month_end_3": (full.day >= full.days_in_month - 2).astype(float),
    }
    for weekday in range(1, 7):  # 丢掉周一, 避免与截距共线
        columns[f"weekday_{weekday}"] = (full.dayofweek == weekday).astype(float)
    for english, short in HOLIDAY_KIND_NAMES.items():
        columns[f"is_{short}"] = np.array(
            [float(flag and name == english) for flag, name in details]
        )
    return pd.DataFrame(columns, index=full)


def calendar_dummies(hist_index, target_index, columns):
    """按列名取子集；历史窗口内无变异的列直接丢弃，避免设计矩阵奇异。"""
    start = min(hist_index.min(), target_index.min()) - pd.Timedelta(days=7)
    end = max(hist_index.max(), target_index.max()) + pd.Timedelta(days=7)
    frame = calendar_frame(start, end)

    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"未知的日历列：{missing}")

    hist = frame.loc[hist_index, list(columns)]
    future = frame.loc[target_index, list(columns)]
    keep = (hist.std() > 0).to_numpy()
    return hist.loc[:, keep], future.loc[:, keep]


# ARIMA
def select_order(series, grid=ORDER_GRID):
    """按 AIC 选 (p, d, q)；不收敛的候选重罚。"""
    best_score, best_order = np.inf, None
    for order in grid:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(
                    series, order=order, trend="c" if order[1] == 0 else "n"
                ).fit(method_kwargs={"maxiter": 200})
        except Exception:
            continue
        converged = res.mle_retvals.get("converged", True)
        score = res.aic + (0.0 if converged else 1e4)
        if score < best_score:
            best_score, best_order = score, order
    if best_order is None:
        raise RuntimeError("ARIMA 所有候选阶数均拟合失败。")
    return best_order


def arima_forecast(series, horizon, order=None, exog=None, exog_future=None):
    if order is None:
        order = select_order(series)
    trend = "c" if order[1] == 0 else "n"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if exog is None:
            res = ARIMA(series, order=order, trend=trend).fit(
                method_kwargs={"maxiter": 200}
            )
            forecast = np.asarray(res.forecast(horizon), dtype=float)
        else:
            res = SARIMAX(series, exog=exog, order=order, trend=trend).fit(
                disp=False, maxiter=200
            )
            forecast = np.asarray(
                res.forecast(horizon, exog=np.asarray(exog_future, dtype=float)),
                dtype=float,
            )
    return forecast, order


# 候选模型
def forecast_stl(
    series,
    horizon,
    *,
    period=7,
    use_log=True,
    season_cycles=4,
    use_dom=False,
    use_holiday=False,
    robust=True,
):
    """单周期 STL + ARIMA：STL 取周季节项，ARIMA 拟合去季节后的趋势+残差。"""
    series = series.astype(float)
    y = to_log(series) if use_log else series.copy()
    target_index = future_index(series, horizon)

    stl = STL(y, period=period, robust=robust).fit()
    seasonal = stl.seasonal
    resid = y - stl.trend - seasonal

    factors = dom_factors(resid) if use_dom else None
    level_series = y - seasonal
    if factors is not None:
        level_series = level_series - apply_dom(factors, level_series.index)

    exog = exog_future = None
    if use_holiday:
        exog, exog_future = holiday_dummies(series.index, target_index)

    level_fc, order = arima_forecast(
        level_series, horizon, exog=exog, exog_future=exog_future
    )

    total = level_fc + cycle_component(
        seasonal, y.index, target_index, period, season_cycles
    )
    if factors is not None:
        total = total + apply_dom(factors, target_index)

    pred = from_log(total) if use_log else np.maximum(total, 0.0)
    return ForecastResult(
        pd.Series(pred, index=target_index, name="pred"),
        {
            "model": "stl",
            "order": order,
            "period": period,
            "use_log": use_log,
            "use_dom": use_dom,
            "use_holiday": use_holiday,
            "season_cycles": season_cycles,
        },
    )


def forecast_mstl(series, horizon, *, periods=(7, 30), use_log=True, cycles=None):
    """MSTL 多周期分解 + ARIMA；长周期默认只取最后一个周期，避免过度平滑。"""
    series = series.astype(float)
    y = to_log(series) if use_log else series.copy()
    target_index = future_index(series, horizon)

    cycles = cycles or {7: 4, 30: 1}
    decomposed = MSTL(y, periods=list(periods), stl_kwargs={"robust": True}).fit()
    seasonal = decomposed.seasonal

    level_series = y - seasonal.sum(axis=1)
    level_fc, order = arima_forecast(level_series, horizon)

    total = level_fc.copy()
    for column in seasonal.columns:
        period = int(str(column).split("_")[-1])
        total = total + cycle_component(
            seasonal[column], y.index, target_index, period, cycles.get(period, 1)
        )

    pred = from_log(total) if use_log else np.maximum(total, 0.0)
    return ForecastResult(
        pd.Series(pred, index=target_index, name="pred"),
        {"model": "mstl", "order": order, "periods": tuple(periods), "use_log": use_log},
    )


def forecast_sarima(
    series, horizon, *, order=(1, 1, 1), seasonal_order=(0, 1, 1, 7), use_log=True
):
    """纯 SARIMA（不做 STL），用于隔离 STL 这一步的贡献。"""
    series = series.astype(float)
    y = to_log(series) if use_log else series.copy()
    target_index = future_index(series, horizon)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(
            y, order=order, seasonal_order=seasonal_order, trend="n"
        ).fit(disp=False, maxiter=200)
    total = np.asarray(res.forecast(horizon), dtype=float)

    pred = from_log(total) if use_log else np.maximum(total, 0.0)
    return ForecastResult(
        pd.Series(pred, index=target_index, name="pred"),
        {
            "model": "sarima",
            "order": order,
            "seasonal_order": seasonal_order,
            "use_log": use_log,
        },
    )
