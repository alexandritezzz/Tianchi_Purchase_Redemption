"""Forecast-origin feature engineering, with per-task feature lists from task_features."""

import numpy as np
import pandas as pd
from chinese_calendar import is_workday

from task_features import TASK_FEATURES

HORIZON = 30
LOOKBACK = 56
TARGETS = ["purchase", "redeem"]


def task_feature_columns(task):
    """返回 task 的特征列；task 为 None 时表示使用全部特征。"""
    if task is None:
        return None
    if task not in TARGETS:
        raise ValueError(f"未知的 task：{task}；可选：{TARGETS}")
    # 去重并保持顺序
    return list(dict.fromkeys([f"{task}_baseline", *TASK_FEATURES[task]]))


# 预测时点特征
def make_origin_features(daily, origin, task=None):
    """所有历史特征均截止于 origin。未来 30 天共用这些已知历史信息。"""
    history = daily.loc[:origin]
    if len(history) < LOOKBACK:
        raise ValueError("历史长度不足。")

    features = {
        "origin_weekday": origin.dayofweek,
        "origin_month": origin.month,
        "origin_day": origin.day,
    }

    for target in TARGETS:
        series = history[target]

        # lag=0 表示预测时点当天，已经观测到。
        for lag in [0, 1, 6, 7, 13, 27]:
            features[f"{target}_lag_{lag}"] = np.log1p(series.iloc[-1 - lag])

        for window in [7, 14, 28, 56]:
            tail = series.iloc[-window:]
            features[f"{target}_mean_{window}"] = np.log1p(tail.mean())
            features[f"{target}_cv_{window}"] = tail.std(ddof=0) / max(tail.mean(), 1.0)

        recent = series.iloc[-14:].mean()
        previous = series.iloc[-28:-14].mean()
        features[f"{target}_trend_14"] = recent / max(previous, 1.0)

    for column in [
        "direct_purchase",
        "share",
        "consume",
        "transfer",
        "balance",
        "recorded_users",
    ]:
        series = history[column]
        features[f"{column}_last"] = np.log1p(series.iloc[-1])
        features[f"{column}_mean_7"] = np.log1p(series.iloc[-7:].mean())
        features[f"{column}_mean_28"] = np.log1p(series.iloc[-28:].mean())
        # features['balance_mean_28'] = np.log1p(series.iloc[-28:].mean())

    features["consume_share_28"] = history["consume"].iloc[-28:].sum() / max(
        history["redeem"].iloc[-28:].sum(), 1.0
    )
    features["income_share_28"] = history["share"].iloc[-28:].sum() / max(
        history["purchase"].iloc[-28:].sum(), 1.0
    )

    for column in daily.columns:
        if column.startswith(("yield_", "shibor_")):
            series = history[column]
            features[f"{column}_last"] = series.iloc[-1]
            features[f"{column}_mean_7"] = series.iloc[-7:].mean()
            features[f"{column}_change_7"] = series.iloc[-1] - series.iloc[-8]

    # 对每个星期几构造历史基线；不涉及预测期金额。
    weekday_baselines = {}

    for weekday in range(7):
        weekday_baselines[weekday] = {}

        for target in TARGETS:
            recent_28 = history[target].iloc[-28:]
            recent_56 = history[target].iloc[-56:]

            mean_28 = recent_28.loc[recent_28.index.dayofweek == weekday].mean()
            mean_56 = recent_56.loc[recent_56.index.dayofweek == weekday].mean()

            baseline = 0.7 * mean_28 + 0.3 * mean_56
            weekday_baselines[weekday][target] = max(float(baseline), 0.0)

    return features, weekday_baselines


def make_forecast_features(daily, origin, task=None):
    """task 为 None 时返回全部特征，否则只返回该任务特征列表中的列。"""
    origin_features, baselines = make_origin_features(daily, origin, task)

    rows = []
    future_dates = pd.date_range(
        origin + pd.Timedelta(days=1), periods=HORIZON, freq="D"
    )

    for horizon, date in enumerate(future_dates, start=1):
        row = dict(origin_features)

        row.update(
            {
                "horizon": horizon,
                "target_weekday": date.dayofweek,
                "target_month": date.month,
                "target_day": date.day,
                "target_is_weekend": int(date.dayofweek >= 5),
                "target_is_workday": int(is_workday(date.date())),
                "target_is_month_start": int(date.is_month_start),
                "target_is_month_end": int(date.is_month_end),
                "target_days_to_month_end": date.days_in_month - date.day,
                "target_is_first_week": int(date.day <= 7),
                "target_is_last_week": int(date.day > date.days_in_month - 7),
            }
        )

        for target in TARGETS:
            row[f"{target}_baseline"] = baselines[date.dayofweek][target]

        rows.append(row)

    features = pd.DataFrame(rows, index=future_dates)

    columns = task_feature_columns(task)
    if columns is None:
        return features

    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise ValueError(f"task {task} 的特征列表包含不存在的特征：{missing}")
    return features[columns]
