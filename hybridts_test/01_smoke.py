"""HybridTS 冒烟测试：只验证接口能否跑通，不看精度。

只读取项目根目录的数据（不修改任何已有文件），产物写在 hybridts_test/ 下。
"""

import sys
import time
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data_processing import TRAIN_END, load_daily_data  # noqa: E402


def build_series(daily, target):
    return pd.DataFrame(
        {"ds": daily.index, "y": daily[target].astype(float).to_numpy()}
    )


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    print(f"数据范围 {daily.index.min():%Y-%m-%d} ~ {daily.index.max():%Y-%m-%d}，{len(daily)} 天")

    df = build_series(daily, "purchase")

    from hybridts import (
        HybridForecaster,
        LightGBMModel,
        ProphetModel,
        create_features,
        create_holidays_prophet,
    )

    years = sorted(df["ds"].dt.year.unique().tolist())
    print("年份：", years)

    holidays = create_holidays_prophet(years=years, country="CN", state=None)
    print(f"节假日行数：{len(holidays)}")

    features = create_features(
        df[["ds"]],
        paydays_set=None,
        min_year=min(years),
        max_year=max(years) + 1,
        holidays_country="CN",
        holidays_state=None,
    )
    print("自动特征列：", list(features.columns))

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
        fh=30,
        initial_window=60,
        step_length=30,
        window_length=21,
        param_grid={"estimator__max_depth": [3]},
    )
    forecaster = HybridForecaster(
        primary_model=prophet,
        secondary_model=lgbm,
        test_size=30,
        holidays_country="CN",
        holidays_state=None,
    )

    start = time.perf_counter()
    forecaster.fit(df, holidays=holidays, features=features)
    print(f"fit 耗时 {time.perf_counter() - start:.1f}s")

    future_dates = pd.DataFrame(
        {"ds": pd.date_range(df["ds"].max() + pd.Timedelta(days=1), periods=30, freq="D")}
    )
    future_features = create_features(
        future_dates,
        paydays_set=None,
        min_year=min(years),
        max_year=max(years) + 1,
        holidays_country="CN",
        holidays_state=None,
    )

    start = time.perf_counter()
    forecast = forecaster.predict(
        horizon=30, features=future_features, start_date=df["ds"].max()
    )
    print(f"predict 耗时 {time.perf_counter() - start:.1f}s")
    print(forecast.head(5).to_string(index=False))
    print(forecast.tail(3).to_string(index=False))
    print("列：", list(forecast.columns))
    print(f"forecast_final 均值 {forecast['forecast_final'].mean():,.0f}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
