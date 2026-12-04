"""回测三日小长假中心日距离对 LightGBM 残差修正的影响。"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from chinese_calendar import is_workday

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing import TARGETS, TRAIN_END, load_daily_data, make_training_samples
from forecast import BACKTEST_ORIGINS, MODEL_PARAMS, evaluate, fit_models, predict_amounts
from features import HORIZON, make_forecast_features


FEATURE = "short_holiday_center_distance"
RADIUS = 7
DAY = pd.Timedelta(days=1)
OUTPUT_DIR = Path(__file__).resolve().parent
# 国务院办公厅 2013、2014 年放假通知中的三日连休，中心是第二个休息日。
HOLIDAYS = {
    pd.Timestamp("2013-09-20"): "2013中秋",
    pd.Timestamp("2014-04-06"): "2014清明",
    pd.Timestamp("2014-05-02"): "2014劳动节",
    pd.Timestamp("2014-06-01"): "2014端午",
    pd.Timestamp("2014-09-07"): "2014中秋",
}
PHASES = {"pre": "节前", "holiday": "假期中", "post": "节后", "outside": "范围外"}
CONFIGS = {
    "project": MODEL_PARAMS,
    "all_columns": {**MODEL_PARAMS, "colsample_bytree": 1.0},
}


def holiday_calendar(dates):
    """按绝对距离找最近中心。同距时取更早的中心。"""
    centers = pd.DatetimeIndex(sorted(HOLIDAYS))
    differences = (
        np.subtract.outer(dates.to_numpy(dtype="datetime64[D]"),
                          centers.to_numpy(dtype="datetime64[D]"))
        .astype(int)
    )
    nearest = np.abs(differences).argmin(axis=1)
    offset = differences[np.arange(len(dates)), nearest]
    in_range = np.abs(offset) <= RADIUS
    phase = np.select([~in_range, offset < -1, offset > 1], ["outside", "pre", "post"],
                      default="holiday")
    return pd.DataFrame(
        {
            FEATURE: np.where(in_range, offset, np.nan),
            "holiday": np.where(in_range, centers.map(HOLIDAYS).to_numpy()[nearest], ""),
            "phase": pd.Series(phase, index=dates).map(PHASES),
        },
        index=dates,
    )


def check_calendar():
    for center in HOLIDAYS:
        rest = pd.date_range(center - DAY, center + DAY)
        assert all(not is_workday(date.date()) for date in rest)
    dates = pd.to_datetime(["2014-09-05", "2014-09-06", "2014-09-07", "2014-09-08",
                            "2014-09-09", "2014-09-14", "2014-09-15", "2014-01-01"])
    np.testing.assert_equal(holiday_calendar(dates)[FEATURE].to_numpy(),
                            [-2, -1, 0, 1, 2, 7, np.nan, np.nan])


def fit_and_predict(daily, samples, augmented, origin, params):
    history = daily.loc[:origin]
    features = {target: make_forecast_features(history, origin, target) for target in TARGETS}
    dates = features[TARGETS[0]].index
    pd.testing.assert_index_equal(dates, pd.date_range(origin + DAY, periods=HORIZON))
    calendar = holiday_calendar(dates)
    with_distance = {target: frame.assign(**{FEATURE: calendar[FEATURE]})
                     for target, frame in features.items()}
    base_models = fit_models(samples, model_params=params, label_date_end=origin)
    distance_models = fit_models(augmented, model_params=params, label_date_end=origin)
    base = predict_amounts(base_models, features)
    variant = predict_amounts(distance_models, with_distance)
    assert np.isfinite(base.to_numpy()).all() and np.isfinite(variant.to_numpy()).all()
    assert (base >= 0).all().all() and (variant >= 0).all().all()

    info = {}
    for target, model in distance_models.items():
        x, _, meta = augmented[target]
        near = (meta["label_date"] <= origin) & x[FEATURE].notna()
        info[f"{target}_holiday_training_rows"] = int(near.sum())
        info[f"{target}_holiday_training_dates"] = meta.loc[near, "label_date"].nunique()
        booster = model.booster_
        index = booster.feature_name().index(FEATURE)
        info[f"{target}_distance_splits"] = int(booster.feature_importance("split")[index])
    detail = calendar.join(base.add_prefix("base_")).join(variant.add_prefix("distance_"))
    return detail, info


def summarize(detail, **labels):
    truth = detail[[f"actual_{target}" for target in TARGETS]].set_axis(TARGETS, axis=1)
    row = {**labels, "days": len(detail)}
    for name in ("base", "distance"):
        prediction = detail[[f"{name}_{target}" for target in TARGETS]].set_axis(TARGETS, axis=1)
        for metric, value in evaluate(truth, prediction).items():
            row[f"{name}_{metric}"] = value
    row["weighted_mape_delta_pp"] = 100 * (
        row["distance_weighted_mape_proxy"] - row["base_weighted_mape_proxy"]
    )
    return row


def main():
    check_calendar()
    daily = load_daily_data(train_end=TRAIN_END)
    samples = {target: make_training_samples(daily, target) for target in TARGETS}
    augmented = {}
    for target, (x, y, meta) in samples.items():
        distance = holiday_calendar(pd.DatetimeIndex(meta["label_date"]))[FEATURE]
        augmented[target] = (x.assign(**{FEATURE: distance.to_numpy()}), y, meta)

    event_folds = [(name, center - (RADIUS + 1) * DAY)
                   for center, name in HOLIDAYS.items() if center + RADIUS * DAY <= TRAIN_END]
    month_folds = [((origin + DAY).strftime("%Y-%m"), origin) for origin in BACKTEST_ORIGINS]
    rows, backtests, september = [], [], []
    for config, params in CONFIGS.items():
        event_blocks = []
        for group, folds in [("event", event_folds), ("month", month_folds)]:
            for name, origin in folds:
                detail, info = fit_and_predict(daily, samples, augmented, origin, params)
                detail = detail.join(daily.loc[detail.index, TARGETS].add_prefix("actual_"))
                labels = {"config": config, "group": group, "fold": name, "origin": origin.date()}
                if group == "event":
                    detail = detail.loc[detail["holiday"] == name]
                    assert len(detail) == 2 * RADIUS + 1
                    # 没有历史三日假期的 2013 中秋单独报告。
                    if info["purchase_holiday_training_dates"]:
                        event_blocks.append(detail)
                rows.append(summarize(detail, **labels, scope="全部", **info))
                for phase, block in detail.groupby("phase", sort=False):
                    rows.append(summarize(block, **labels, scope=phase, **info))
                backtests.append(detail.assign(**labels))

        pooled = pd.concat(event_blocks)
        labels = {"config": config, "group": "event", "fold": "有历史假期合计"}
        rows.append(summarize(pooled, **labels, scope="全部"))
        for phase, block in pooled.groupby("phase", sort=False):
            rows.append(summarize(block, **labels, scope=phase))

        future, info = fit_and_predict(daily, samples, augmented, TRAIN_END, params)
        pd.testing.assert_index_equal(future.index, pd.date_range("2014-09-01", "2014-09-30"))
        for target in TARGETS:
            for name in ("base", "distance"):
                column = f"{name}_{target}"
                future[column] = future[column].round().astype("int64")
            future[f"delta_{target}"] = future[f"distance_{target}"] - future[f"base_{target}"]
        september.append(future.assign(config=config, **info))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT_DIR / "metrics.tsv", sep="\t", index=False, float_format="%.10g")
    pd.concat(backtests).to_csv(OUTPUT_DIR / "backtest_daily.tsv", sep="\t",
                               index_label="report_date", float_format="%.10g")
    pd.concat(september).to_csv(OUTPUT_DIR / "september_predictions.tsv", sep="\t",
                               index_label="report_date")
    columns = ["config", "group", "fold", "scope", "days", "base_weighted_mape_proxy",
               "distance_weighted_mape_proxy", "weighted_mape_delta_pp"]
    print(metrics.loc[(metrics["scope"] == "全部") | (metrics["fold"] == "有历史假期合计"),
                      columns].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
