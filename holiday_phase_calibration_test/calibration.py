"""假期阶段、比例估计和预测校准。"""

from math import isfinite

import numpy as np
import pandas as pd

from features import TARGETS
from holiday_center_distance_test.compare import (
    DAY,
    FEATURE as SHORT_DISTANCE,
    HOLIDAYS as SHORT_HOLIDAYS,
    RADIUS,
    holiday_calendar as short_calendar,
)


LONG_HOLIDAYS = {
    pd.Timestamp("2013-10-04"): "2013国庆",
    pd.Timestamp("2014-02-03"): "2014春节",
    pd.Timestamp("2014-10-04"): "2014国庆",
}
LONG_HALF_LENGTH = 3
DIRECTIONS = {"short_pre": 1, "short_during": -1, "short_post": 1, "long_pre": 1}
SHORT_PHASES = {"节前": "short_pre", "假期中": "short_during", "节后": "short_post"}
EDGE_DAYS = {
    "short_pre": RADIUS - 1,
    "short_post": RADIUS - 1,
    "long_pre": RADIUS - LONG_HALF_LENGTH,
}


def validate_config(config):
    weight = config["prior_event_weight"]
    minimum, maximum = config["minimum_percent"], config["maximum_percent"]
    outer_weight = config["outer_day_weight"]
    if not (isfinite(weight) and weight >= 0):
        raise ValueError("prior_event_weight 必须为有限非负数。")
    if not (0 <= minimum <= maximum < 100 and 0 <= outer_weight <= 1):
        raise ValueError("请检查修正幅度上下限及最外侧权重。")
    known_events = set(SHORT_HOLIDAYS.values()) | set(LONG_HOLIDAYS.values())
    excluded = config["excluded_events"]
    if not isinstance(excluded, list) or set(excluded).difference(known_events):
        raise ValueError("excluded_events 必须是已知假期名称的列表。")
    if set(config["phases"]) != set(DIRECTIONS):
        raise ValueError("phases 必须包含四种假期阶段。")
    for phase, direction in DIRECTIONS.items():
        settings = config["phases"][phase]
        if set(settings) != set(TARGETS):
            raise ValueError(f"{phase} 必须配置申购和赎回。")
        for target, entry in settings.items():
            for key in ("prior_percent", "override_percent"):
                value = entry[key]
                if key == "override_percent" and value is None:
                    continue
                if not (isfinite(value) and 0 <= direction * value <= maximum):
                    raise ValueError(f"{phase}.{target}.{key} 的方向或幅度无效。")


def phase_calendar(dates):
    short = short_calendar(dates)
    phase = short["phase"].map(SHORT_PHASES).fillna("")
    distance = (short[SHORT_DISTANCE].abs() - 1).clip(lower=0)
    calendar = pd.DataFrame(
        {"holiday": short["holiday"], "phase": phase, "distance_days": distance},
        index=dates,
    )
    # 短假休息日优先。其余重叠日归长假节前，避免对同一天叠加。
    for center, holiday in LONG_HOLIDAYS.items():
        start = center - LONG_HALF_LENGTH * DAY
        days_before = (start - dates).days
        active = (days_before >= 1) & (days_before <= EDGE_DAYS["long_pre"])
        active &= calendar["phase"].to_numpy() != "short_during"
        calendar.loc[active, "holiday"] = holiday
        calendar.loc[active, "phase"] = "long_pre"
        calendar.loc[active, "distance_days"] = days_before[active]
    return calendar


def fit_coefficients(history, origin, config):
    visible = history.loc[
        (history.index <= origin) & ~history["holiday"].isin(config["excluded_events"])
    ]
    coefficients = []
    for phase, direction in DIRECTIONS.items():
        window = visible.loc[visible["phase"] == phase]
        for target in TARGETS:
            settings = config["phases"][phase][target]
            residuals = window.groupby("holiday")[f"residual_{target}"].median()
            events = len(residuals)
            empirical = float(residuals.median()) if events else 0.0
            prior_weight = config["prior_event_weight"]
            prior = np.log1p(settings["prior_percent"] / 100)
            total_weight = events + prior_weight
            blended = (
                (events * empirical + prior_weight * prior) / total_weight
                if total_weight else 0.0
            )
            empirical_percent = 100 * np.expm1(empirical) if events else np.nan
            blended_percent = 100 * np.expm1(blended)
            signed_magnitude = np.clip(
                direction * blended_percent,
                config["minimum_percent"],
                config["maximum_percent"],
            )
            override = settings["override_percent"]
            percent = direction * signed_magnitude if override is None else override
            coefficients.append(
                {
                    "phase": phase,
                    "target": target,
                    "event_count": events,
                    "day_count": len(window),
                    "empirical_percent": empirical_percent,
                    "prior_percent": settings["prior_percent"],
                    "blended_percent": blended_percent,
                    "coefficient_percent": percent,
                    "manual_override": override is not None,
                }
            )
    return pd.DataFrame(coefficients)


def apply_calibration(detail, coefficients, config):
    result = detail.copy()
    max_distance = result["phase"].map(EDGE_DAYS)
    fraction = (result["distance_days"] - 1) / (max_distance - 1)
    weight = (1 - (1 - config["outer_day_weight"]) * fraction).fillna(1)
    result["distance_weight"] = weight.where(result["phase"] != "", 0)
    for target in TARGETS:
        rates = coefficients.loc[coefficients["target"] == target].set_index("phase")
        percent = result["phase"].map(rates["coefficient_percent"]).fillna(0)
        percent = percent * result["distance_weight"]
        result[f"adjustment_percent_{target}"] = percent
        result[f"calibrated_{target}"] = result[f"base_{target}"] * (1 + percent / 100)
    return result
