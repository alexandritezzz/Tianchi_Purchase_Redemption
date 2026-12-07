"""回测假期阶段的比例校准，生成 9 月预测和天池提交文件。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
from data_processing import TARGETS, TRAIN_END, load_daily_data, make_training_samples
from features import make_forecast_features
from forecast import BACKTEST_ORIGINS, evaluate, fit_models, predict_amounts
from calibration import (
    DAY,
    LONG_HALF_LENGTH,
    LONG_HOLIDAYS,
    RADIUS,
    SHORT_HOLIDAYS,
    apply_calibration,
    fit_coefficients,
    phase_calendar,
    validate_config,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "holiday_phase_config.json")
    parser.add_argument("--run-name", help="结果子目录名，省略时使用当前时间")
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("--run-name 仅允许字母、数字、下划线和连字符。")
    return args


def event_origins():
    events = {
        holiday: center - (RADIUS + 1) * DAY
        for center, holiday in SHORT_HOLIDAYS.items()
        if center + RADIUS * DAY <= TRAIN_END
    }
    # 长假节前对齐月末预测，用第 27 至 30 天的误差估计 9 月月底补偿。
    for center, holiday in LONG_HOLIDAYS.items():
        eve = center - (LONG_HALF_LENGTH + 1) * DAY
        if eve <= TRAIN_END:
            events[holiday] = eve.replace(day=1) - DAY
    return events


def predict_window(daily, samples, origin):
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


def backtest(history, windows, events, daily, config):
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

    for origin in BACKTEST_ORIGINS:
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
    dates = pd.date_range("2014-09-01", "2014-09-30")
    pd.testing.assert_index_equal(future.index, dates)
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


def save_results(run_dir, config, metrics, details, coefficients, future):
    columns = [f"calibrated_{target}" for target in TARGETS]
    amounts = future[columns].round().astype("int64")
    submission = amounts.to_csv(header=False, date_format="%Y%m%d", lineterminator="\n")
    content = submission.encode("ascii")
    destination = run_dir / "tc_comp_predict_table.csv"
    try:
        with destination.open("xb") as file:
            file.write(content)
    except FileExistsError:
        if destination.read_bytes().replace(b"\r\n", b"\n") != content:
            raise FileExistsError("已有不同的提交结果，请使用新的 --run-name。") from None

    parameters = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    (run_dir / "parameters.json").write_text(parameters, encoding="utf-8")
    metrics.to_csv(run_dir / "metrics.tsv", sep="\t", index=False, float_format="%.10g")
    details.to_csv(
        run_dir / "backtest_daily.tsv", sep="\t", index_label="report_date",
        float_format="%.10g",
    )
    coefficients.to_csv(
        run_dir / "coefficients.tsv", sep="\t", index=False, float_format="%.10g"
    )
    rounded = future.copy()
    for target in TARGETS:
        rounded[f"base_{target}"] = rounded[f"base_{target}"].round().astype("int64")
        rounded[f"calibrated_{target}"] = amounts[f"calibrated_{target}"]
    rounded.to_csv(
        run_dir / "september_predictions.tsv", sep="\t", index_label="report_date",
        float_format="%.10g",
    )


def run(config_path, run_dir):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    saved_config = run_dir / "parameters.json"
    if saved_config.exists():
        previous = json.loads(saved_config.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("该结果目录已使用不同配置，请指定新的 --run-name。")

    daily = load_daily_data(train_end=TRAIN_END)
    samples = {target: make_training_samples(daily, target) for target in TARGETS}
    events = event_origins()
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

    metrics, details = backtest(history, windows, events, daily, config)
    coefficients = fit_coefficients(history, TRAIN_END, config)
    future = apply_calibration(windows[TRAIN_END], coefficients, config)
    verify_september(future)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_results(run_dir, config, metrics, details, coefficients, future)
    columns = [
        "scope", "days", "base_weighted_mape_proxy", "calibrated_weighted_mape_proxy",
        "weighted_mape_delta_pp",
    ]
    summary = metrics.loc[metrics["group"] == "event_total", columns]
    print(summary.to_string(index=False))
    print(run_dir)
    return run_dir / "tc_comp_predict_table.csv"


def main():
    args = arguments()
    run(args.config.resolve(), PROJECT_DIR / f"output_phase_{args.run_name}")


if __name__ == "__main__":
    main()
