"""STL/ARIMA 候选模型与项目现有基线的主对比回测。

口径与 forecast.py / hybridts_test 完全一致：
- origin：2014-05-31 / 2014-06-30 / 2014-07-31，各预测未来 30 天
- 指标：逐日相对误差均值，weighted_mape_proxy = 0.45*purchase + 0.55*redeem
- 基线：weekday_baseline（项目星期基线）、project_lgbm（项目现有 LightGBM）

产物：stl_arima_test/results/*.csv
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
sys.path.insert(0, str(HERE))

from data_processing import (  # noqa: E402
    HORIZON,
    TARGETS,
    TRAIN_END,
    load_daily_data,
    make_forecast_features,
    make_training_samples,
)
from forecast import MODEL_PARAMS, evaluate, fit_models, predict_amounts  # noqa: E402
from stl_arima import (  # noqa: E402
    forecast_mstl,
    forecast_sarima,
    forecast_stl,
)

ORIGINS = [
    pd.Timestamp("2014-05-31"),
    pd.Timestamp("2014-06-30"),
    pd.Timestamp("2014-07-31"),
]

# 候选模型：只依赖历史序列与日历，不使用任何未来金额信息。
CANDIDATES = {
    "stl7_arima": lambda s, h: forecast_stl(s, h),
    "stl7_arima_dom": lambda s, h: forecast_stl(s, h, use_dom=True),
    "stl7_sarimax_hol": lambda s, h: forecast_stl(s, h, use_dom=True, use_holiday=True),
    "mstl7_30_arima": lambda s, h: forecast_mstl(s, h),
    "sarima_log": lambda s, h: forecast_sarima(s, h),
}


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    print(f"数据范围 {daily.index.min():%Y-%m-%d} ~ {daily.index.max():%Y-%m-%d}，{len(daily)} 天")

    X, y, metadata = make_training_samples(daily)
    print(f"项目训练样本 {X.shape}")

    metric_rows = []
    detail_blocks = []

    for origin in ORIGINS:
        print(f"\n=== origin {origin:%Y-%m-%d} ===", flush=True)
        forecast_index = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        truth = daily.loc[forecast_index, TARGETS]
        features = make_forecast_features(daily, origin)
        assert features.index.equals(forecast_index)

        predictions = {}
        seconds = {}

        # 项目基线：星期基线 + 现成 LightGBM
        predictions["weekday_baseline"] = pd.DataFrame(
            {target: features[f"{target}_baseline"] for target in TARGETS},
            index=forecast_index,
        )

        mask = metadata["label_date"] <= origin
        models = fit_models(X.loc[mask], y.loc[mask], model_params=MODEL_PARAMS)
        predictions["project_lgbm"] = predict_amounts(models, features)

        for name, factory in CANDIDATES.items():
            block = pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
            cost = 0.0
            for target in TARGETS:
                start = time.perf_counter()
                result = factory(daily.loc[:origin, target], HORIZON)
                cost += time.perf_counter() - start
                block[target] = result.pred.to_numpy()
                print(
                    f"  {name} / {target}: {result.info.get('order')} "
                    f"{cost:.1f}s",
                    flush=True,
                )
            predictions[name] = block
            seconds[name] = round(cost, 1)

        for name, values in predictions.items():
            metric_rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "model": name,
                    "fit_predict_seconds": seconds.get(name),
                    **evaluate(truth, values),
                }
            )

        detail = truth.add_prefix("actual_")
        for name, values in predictions.items():
            detail = detail.join(values.add_prefix(f"{name}_"))
        detail["origin"] = origin.strftime("%Y-%m-%d")
        detail_blocks.append(detail)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULT_DIR / "backtest_metrics.csv", index=False, encoding="utf-8-sig")

    detail = pd.concat(detail_blocks)
    detail.to_csv(RESULT_DIR / "backtest_detail.csv", index_label="report_date", encoding="utf-8-sig")

    print("\n=== 每个窗口明细（越小越好）===")
    print(metrics.to_string(index=False, float_format="%.4f"))

    summary = (
        metrics.groupby("model")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]]
        .mean()
        .sort_values("weighted_mape_proxy")
    )
    print("\n=== 三个窗口平均 ===")
    print(summary.to_string(float_format="%.4f"))
    summary.to_csv(RESULT_DIR / "backtest_summary.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
