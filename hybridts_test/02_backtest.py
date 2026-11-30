"""HybridTS vs 本项目现有基线，在同一批回测窗口上对比。

口径与 forecast.py 完全一致：
- 回测 origin：2014-05-31 / 2014-06-30 / 2014-07-31
- 预测跨度 30 天，目标 purchase / redeem
- 指标：per-target MAPE，weighted_mape_proxy = 0.45*purchase + 0.55*redeem

对比对象：
1. hybridts      Prophet + LightGBM 残差修正（框架默认两阶段）
2. prophet_only  hybridts 内部 Prophet 基线（不加残差修正）
3. weekday_base  本项目 data_processing 里的星期基线
4. project_lgbm  本项目 forecast.py 的 LightGBM 方案（只在本进程内训练，不落盘到根目录）

产物：hybridts_test/results/*.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULT_DIR = HERE / "results"
RESULT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

from data_processing import (  # noqa: E402
    HORIZON,
    TARGETS,
    TRAIN_END,
    load_daily_data,
    make_forecast_features,
    make_training_samples,
)
from forecast import MODEL_PARAMS, evaluate, fit_models, predict_amounts  # noqa: E402

from hybridts import (  # noqa: E402
    HybridForecaster,
    LightGBMModel,
    ProphetModel,
    create_features,
    create_holidays_prophet,
)

ORIGINS = [
    pd.Timestamp("2014-05-31"),
    pd.Timestamp("2014-06-30"),
    pd.Timestamp("2014-07-31"),
]


def to_ds_y(daily, target):
    return pd.DataFrame({"ds": daily.index, "y": daily[target].astype(float).to_numpy()})


def feature_kwargs(years):
    return dict(
        paydays_set=None,
        min_year=min(years),
        max_year=max(years),
        holidays_country="CN",
        holidays_state=None,
    )


def hybridts_forecast(train_df, horizon):
    years = sorted(
        set(train_df["ds"].dt.year.tolist())
        | {(train_df["ds"].max() + pd.Timedelta(days=horizon)).year}
    )
    kwargs = feature_kwargs(years)

    holidays = create_holidays_prophet(years=years, country="CN", state=None)
    features = create_features(train_df[["ds"]], **kwargs)
    future = pd.DataFrame(
        {
            "ds": pd.date_range(
                train_df["ds"].max() + pd.Timedelta(days=1), periods=horizon, freq="D"
            )
        }
    )
    future_features = create_features(future, **kwargs)

    prophet = ProphetModel(
        param_grid={"changepoint_prior_scale": [0.05]},
        cv_params={"initial": "300 days", "period": "30 days", "horizon": "30 days"},
    )
    lgbm = LightGBMModel(
        lgbm_regressor_params={
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 20,
            "verbosity": -1,
            "strategy": "recursive",
        },
        fh=horizon,
        initial_window=60,
        step_length=30,
        window_length=21,
        param_grid={"estimator__max_depth": [3]},
    )
    model = HybridForecaster(
        primary_model=prophet,
        secondary_model=lgbm,
        test_size=horizon,
        holidays_country="CN",
        holidays_state=None,
    )
    model.fit(train_df, holidays=holidays, features=features)
    out = model.predict(
        horizon=horizon, features=future_features, start_date=train_df["ds"].max()
    )
    return out.set_index("data")


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    print(f"数据范围 {daily.index.min():%Y-%m-%d} ~ {daily.index.max():%Y-%m-%d}，{len(daily)} 天")

    X, y, metadata = make_training_samples(daily)
    print(f"本项目训练样本：{X.shape}")

    metrics_rows = []
    detail_blocks = []

    for origin in ORIGINS:
        print(f"\n=== 回测 origin {origin:%Y-%m-%d} ===", flush=True)
        forecast_index = pd.date_range(
            origin + pd.Timedelta(days=1), periods=HORIZON, freq="D"
        )
        truth = daily.loc[forecast_index, TARGETS]

        features_fc = make_forecast_features(daily, origin)
        assert features_fc.index.equals(forecast_index)

        predictions = {}

        # 本项目 LightGBM
        mask = metadata["label_date"] <= origin
        models = fit_models(X.loc[mask], y.loc[mask], model_params=MODEL_PARAMS)
        predictions["project_lgbm"] = predict_amounts(models, features_fc)

        # 星期基线
        predictions["weekday_base"] = pd.DataFrame(
            {t: features_fc[f"{t}_baseline"] for t in TARGETS}, index=forecast_index
        )

        hybrid = pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
        prophet_only = pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
        cost = 0.0
        for target in TARGETS:
            train_df = to_ds_y(daily.loc[:origin], target)
            start = time.perf_counter()
            out = hybridts_forecast(train_df, HORIZON)
            used = time.perf_counter() - start
            cost += used
            print(f"  hybridts {target}: {used:.1f}s，{len(out)} 行", flush=True)
            hybrid[target] = out["forecast_final"].to_numpy(dtype=float)
            prophet_only[target] = out["forecast_primary_base"].to_numpy(dtype=float)

        predictions["hybridts"] = hybrid
        predictions["prophet_only"] = prophet_only

        for name, values in predictions.items():
            metrics_rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "model": name,
                    "fit_predict_seconds": round(cost, 1) if name.startswith(("hybridts", "prophet_only")) else None,
                    **evaluate(truth, values),
                }
            )

        detail = truth.add_prefix("actual_")
        for name, values in predictions.items():
            detail = detail.join(values.add_prefix(f"{name}_"))
        detail["origin"] = origin.strftime("%Y-%m-%d")
        detail_blocks.append(detail)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(RESULT_DIR / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
    detail = pd.concat(detail_blocks)
    detail.to_csv(
        RESULT_DIR / "backtest_detail.csv", index_label="report_date", encoding="utf-8-sig"
    )

    print("\n=== 每个窗口的明细 ===")
    print(metrics.to_string(index=False, float_format="%.4f"))

    summary = (
        metrics.groupby("model")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]]
        .mean()
        .sort_values("weighted_mape_proxy")
    )
    print("\n=== 三个窗口平均（越小越好）===")
    print(summary.to_string(float_format="%.4f"))
    summary.to_csv(RESULT_DIR / "backtest_summary.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
