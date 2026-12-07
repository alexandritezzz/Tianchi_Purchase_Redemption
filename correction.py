"""运行 LightGBM、假期阶段校准和逐日百分比修正，导出 9 月提交。"""

import argparse
import csv
from datetime import datetime
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np
import pandas as pd

from features import TARGETS, make_forecast_features
from holiday_calendar import (
    DAY,
    FEATURE as SHORT_DISTANCE,
    HOLIDAYS as SHORT_HOLIDAYS,
    RADIUS,
    holiday_calendar as short_calendar,
)


PROJECT_DIR = Path(__file__).resolve().parent
SEPTEMBER_DATES = pd.date_range("2014-09-01", "2014-09-30", name="report_date")
SUBMISSION_FILE = "tc_comp_predict_table.csv"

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
    prior_weight = config["prior_event_weight"]
    for phase, direction in DIRECTIONS.items():
        window = visible.loc[visible["phase"] == phase]
        for target in TARGETS:
            settings = config["phases"][phase][target]
            residuals = window.groupby("holiday")[f"residual_{target}"].median()
            events = len(residuals)
            empirical = float(residuals.median()) if events else 0.0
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

def event_origins(train_end):
    events = {
        holiday: center - (RADIUS + 1) * DAY
        for center, holiday in SHORT_HOLIDAYS.items()
        if center + RADIUS * DAY <= train_end
    }
    # 长假节前对齐月末预测，用第 27 至 30 天的误差估计 9 月月底补偿。
    for center, holiday in LONG_HOLIDAYS.items():
        eve = center - (LONG_HALF_LENGTH + 1) * DAY
        if eve <= train_end:
            events[holiday] = eve.replace(day=1) - DAY
    return events


def predict_window(daily, samples, origin):
    from forecast import fit_models, predict_amounts

    features = {
        target: make_forecast_features(daily.loc[:origin], origin, target)
        for target in TARGETS
    }
    models = fit_models(samples, label_date_end=origin)
    prediction = predict_amounts(models, features)
    calendar = phase_calendar(prediction.index)
    return calendar.join(prediction.add_prefix("base_"))


def actuals_and_residuals(detail, daily):
    result = detail.join(daily.loc[detail.index, TARGETS].add_prefix("actual_"))
    for target in TARGETS:
        result[f"residual_{target}"] = (
            np.log1p(result[f"actual_{target}"]) - np.log1p(result[f"base_{target}"])
        )
    return result


def summarize(detail, **labels):
    from forecast import evaluate

    truth = detail[[f"actual_{target}" for target in TARGETS]].set_axis(TARGETS, axis=1)
    result = {**labels, "days": len(detail)}
    for arm in ("base", "calibrated"):
        columns = [f"{arm}_{target}" for target in TARGETS]
        values = detail[columns].set_axis(TARGETS, axis=1)
        for name, value in evaluate(truth, values).items():
            result[f"{arm}_{name}"] = value
    result["weighted_mape_delta_pp"] = 100 * (
        result["calibrated_weighted_mape_proxy"] - result["base_weighted_mape_proxy"]
    )
    return result


def backtest(history, windows, events, daily, config, monthly_origins):
    results, details, event_blocks = [], [], []
    for holiday, origin in events.items():
        tested = history.loc[history["holiday"] == holiday]
        coeffs = fit_coefficients(history, origin, config)
        adjusted = apply_calibration(tested, coeffs, config)
        labels = {"group": "event", "fold": holiday, "origin": origin.date()}
        for phase, block in adjusted.groupby("phase", sort=False):
            results.append(summarize(block, **labels, scope=phase))
        details.append(adjusted.assign(**labels))
        event_blocks.append(adjusted)

    for origin in monthly_origins:
        tested = actuals_and_residuals(windows[origin], daily)
        coeffs = fit_coefficients(history, origin, config)
        adjusted = apply_calibration(tested, coeffs, config)
        name = (origin + DAY).strftime("%Y-%m")
        labels = {"group": "month", "fold": name, "origin": origin.date()}
        results.append(summarize(adjusted, **labels, scope="all"))
        details.append(adjusted.assign(**labels))

    pooled = pd.concat(event_blocks)
    for phase, block in pooled.groupby("phase", sort=False):
        results.append(summarize(block, group="event_total", fold="all", scope=phase))
    return pd.DataFrame(results), pd.concat(details)


def verify_september(future):
    pd.testing.assert_index_equal(future.index, SEPTEMBER_DATES, check_names=False)
    for start, end, phase in (
        ("2014-09-01", "2014-09-05", "short_pre"),
        ("2014-09-06", "2014-09-08", "short_during"),
        ("2014-09-09", "2014-09-14", "short_post"),
        ("2014-09-15", "2014-09-26", ""),
        ("2014-09-27", "2014-09-30", "long_pre"),
    ):
        if not future.loc[start:end, "phase"].eq(phase).all():
            raise ValueError(f"9 月阶段校验失败：{start} 至 {end}")
    arms = ("base", "calibrated")
    columns = [f"{arm}_{target}" for arm in arms for target in TARGETS]
    numeric = future[columns]
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
        raise ValueError("9 月预测包含无效金额。")

def phase_outputs(config_path, run_dir):
    from data_processing import TRAIN_END, load_daily_data, make_training_samples
    from forecast import BACKTEST_ORIGINS

    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    parameters_path = run_dir / "parameters.json"
    if parameters_path.exists():
        previous = json.loads(parameters_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("该结果目录已使用不同配置，请指定新的 --run-name。")

    daily = load_daily_data(train_end=TRAIN_END)
    samples = {target: make_training_samples(daily, target) for target in TARGETS}
    events = event_origins(TRAIN_END)
    origins = sorted({*events.values(), *BACKTEST_ORIGINS, TRAIN_END})
    windows = {origin: predict_window(daily, samples, origin) for origin in origins}
    event_windows = []
    for holiday, origin in events.items():
        window = windows[origin]
        matched = window.loc[window["holiday"] == holiday]
        event_windows.append(actuals_and_residuals(matched, daily))
    history = pd.concat(event_windows).sort_index()
    if not history.index.is_unique or history.empty:
        raise ValueError("历史节假日校准必须按目标日去重。")

    metrics, details = backtest(history, windows, events, daily, config, BACKTEST_ORIGINS)
    coefficients = fit_coefficients(history, TRAIN_END, config)
    future = apply_calibration(windows[TRAIN_END], coefficients, config)
    verify_september(future)

    # 阶段金额先取整到分，供阶段提交和逐日修正共用。
    base_columns = [f"base_{target}" for target in TARGETS]
    calibrated_columns = [f"calibrated_{target}" for target in TARGETS]
    rounded = future.copy()
    rounded[base_columns + calibrated_columns] = (
        future[base_columns + calibrated_columns].round().astype("int64")
    )
    amounts = rounded[calibrated_columns].set_axis(TARGETS, axis=1).rename_axis("report_date")
    outputs = {
        run_dir / SUBMISSION_FILE: submission_text(amounts),
        parameters_path: json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        run_dir / "metrics.tsv": metrics.to_csv(sep="\t", index=False, float_format="%.10g"),
        run_dir / "backtest_daily.tsv": details.to_csv(
            sep="\t", index_label="report_date", float_format="%.10g",
        ),
        run_dir / "coefficients.tsv": coefficients.to_csv(
            sep="\t", index=False, float_format="%.10g",
        ),
        run_dir / "september_predictions.tsv": rounded.to_csv(
            sep="\t", index_label="report_date", float_format="%.10g",
        ),
    }
    summary_columns = [
        "scope", "days", "base_weighted_mape_proxy", "calibrated_weighted_mape_proxy",
        "weighted_mape_delta_pp",
    ]
    print(metrics.loc[metrics["group"] == "event_total", summary_columns].to_string(index=False))
    return amounts, outputs

def read_submission(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    if (
        any(len(row) != 3 for row in rows)
        or [row[0] for row in rows] != SEPTEMBER_DATES.strftime("%Y%m%d").tolist()
        or any(re.fullmatch(r"[0-9]+", value) is None for row in rows for value in row[1:])
    ):
        raise ValueError(f"{path} 必须包含 9 月连续 30 天的无表头、非负整数分预测。")
    return pd.DataFrame(
        [(int(purchase), int(redeem)) for _, purchase, redeem in rows],
        index=SEPTEMBER_DATES,
        columns=TARGETS,
    )


def apply_offsets(base, offsets):
    date_keys = base.index.strftime("%Y%m%d")
    if not isinstance(offsets, dict) or set(offsets) != set(date_keys):
        raise ValueError("offset_percent 必须覆盖 9 月全部 30 天。")
    for date, entry in offsets.items():
        if not isinstance(entry, dict) or set(entry) != set(TARGETS):
            raise ValueError(f"{date} 必须分别设置申购、赎回的百分比。")
        for target, percent in entry.items():
            if (
                type(percent) not in (int, Decimal)
                or not Decimal(percent).is_finite()
                or percent < -100
            ):
                raise ValueError(f"{date} {target} 的百分比必须为有限数字且不小于 -100。")

    detail = base.add_prefix("base_")
    for target in TARGETS:
        percentages = [Decimal(offsets[date][target]) for date in date_keys]
        detail[f"offset_percent_{target}"] = percentages
        detail[target] = [
            round(int(amount) * (1 + percent / 100))
            for amount, percent in zip(base[target], percentages)
        ]
    return detail

def submission_text(amounts):
    return amounts.to_csv(header=False, date_format="%Y%m%d", lineterminator="\n")


def save_outputs(outputs):
    # 先检查同名产物，避免发现冲突时已有部分新文件写入。
    pending = []
    for path, content in outputs.items():
        if not path.exists():
            pending.append((path, content))
        elif path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"{path} 已存在且内容不同，请指定新的 --run-name。")
    for path, content in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8", newline="") as file:
                file.write(content)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"{path} 已存在且内容不同，请指定新的 --run-name。") from None


def run(config_path, run_dir, base_path=None):
    config_text = config_path.read_text(encoding="utf-8")
    config = json.loads(config_text, parse_float=Decimal)
    phase_dir = run_dir / "phase"
    if base_path is None:
        phase_config = config_path.parent / config["phase_config"]
        base, outputs = phase_outputs(phase_config, phase_dir)
    else:
        base = read_submission(Path(base_path))
        outputs = {}

    detail = apply_offsets(base, config["offset_percent"])
    amounts = detail[TARGETS]
    destination = run_dir / SUBMISSION_FILE
    outputs.update({
        run_dir / "correction_config.json": config_text,
        destination: submission_text(amounts),
        run_dir / "september_predictions.tsv": detail.to_csv(sep="\t", lineterminator="\n"),
    })
    save_outputs(outputs)

    # 回读验证两层提交的日期、格式和金额。
    if base_path is None:
        pd.testing.assert_frame_equal(read_submission(phase_dir / SUBMISSION_FILE), base)
        print(phase_dir)
    pd.testing.assert_frame_equal(read_submission(destination), amounts)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="配置文件，默认按运行模式选择")
    parser.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base", type=Path, help="仅对已有阶段提交应用逐日修正")
    mode.add_argument("--phase-only", action="store_true", help="仅运行假期阶段校准与回测")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("--run-name 仅允许字母、数字、下划线和连字符。")

    if args.phase_only:
        config = args.config or PROJECT_DIR / "holiday_phase_config.json"
        run_dir = PROJECT_DIR / f"output_phase_{args.run_name}"
        amounts, outputs = phase_outputs(config.resolve(), run_dir)
        save_outputs(outputs)
        pd.testing.assert_frame_equal(read_submission(run_dir / SUBMISSION_FILE), amounts)
        print(run_dir)
        return

    config = args.config or PROJECT_DIR / "correction_config.json"
    run_dir = PROJECT_DIR / f"output_correction_{args.run_name}"
    print(run(config.resolve(), run_dir, args.base))


if __name__ == "__main__":
    main()
