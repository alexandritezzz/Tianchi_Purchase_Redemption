"""稳健性检验：把回测窗口从 3 个扩到 6 个，并对“水平校准天数”做敏感性扫描。

原因：3 个窗口不足以区分方案优劣；消融显示水平锚定是唯一能追上基线的改动，
而锚定天数会显著改变结果，必须看它在更多窗口上是否稳定。

产物：stl_arima_test/results/robust_*.csv、span_sweep.csv
"""

import sys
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
from harness import ORIGINS, SPANS, compose, decompose  # noqa: E402
from stl_arima import forecast_stl  # noqa: E402


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    X, y, metadata = make_training_samples(daily)

    metric_rows = []
    sweep_rows = []

    for origin in ORIGINS:
        print(f"\n=== origin {origin:%Y-%m-%d} ===", flush=True)
        forecast_index = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        truth = daily.loc[forecast_index, TARGETS]
        features = make_forecast_features(daily, origin)

        predictions = {}
        predictions["weekday_baseline"] = pd.DataFrame(
            {t: features[f"{t}_baseline"] for t in TARGETS}, index=forecast_index
        )

        mask = metadata["label_date"] <= origin
        models = fit_models(X.loc[mask], y.loc[mask], model_params=MODEL_PARAMS)
        predictions["project_lgbm"] = predict_amounts(models, features)

        # STL 主体：分解 + ARIMA 只做一次，锚定天数在组装阶段扫描
        blocks = {name: pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
                  for name in ["stl7_arima_dom", "stl7_anchor28", "stl7_sarimax_hol"]}
        blocks.update({f"anchor_{span}": pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
                       for span in SPANS})

        for target in TARGETS:
            history = daily.loc[:origin, target]
            parts = decompose(history, HORIZON)

            blocks["stl7_arima_dom"][target] = compose(parts).to_numpy()
            blocks["stl7_anchor28"][target] = compose(parts, span=28).to_numpy()
            for span in SPANS:
                blocks[f"anchor_{span}"][target] = compose(parts, span=span).to_numpy()

            # 带节假日外生变量的版本需要单独拟合
            holiday = forecast_stl(history, HORIZON, use_dom=True, use_holiday=True)
            blocks["stl7_sarimax_hol"][target] = holiday.pred.to_numpy()

        predictions.update(
            {k: v for k, v in blocks.items() if not k.startswith("anchor_")}
        )

        for name, values in predictions.items():
            metric_rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "model": name,
                    **evaluate(truth, values),
                }
            )
        for span in SPANS:
            sweep_rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "span": span,
                    **evaluate(truth, blocks[f"anchor_{span}"]),
                }
            )
        print("  done", flush=True)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULT_DIR / "robust_metrics.csv", index=False, encoding="utf-8-sig")
    summary = (
        metrics.groupby("model")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]]
        .mean()
        .sort_values("weighted_mape_proxy")
    )
    summary.to_csv(RESULT_DIR / "robust_summary.csv", encoding="utf-8-sig")

    # 逐窗口胜负场次，避免只看平均
    pivot = metrics.pivot(index="origin", columns="model", values="weighted_mape_proxy")
    wins = (pivot.lt(pivot["weekday_baseline"], axis=0)).sum()
    print("\n=== 6 窗口平均 ===")
    print(summary.to_string(float_format="%.4f"))
    print("\n=== 各窗口优于/不优于星期基线 ===")
    print(wins.to_string())
    print("\n=== 逐窗口 weighted proxy ===")
    print(pivot.to_string(float_format="%.4f"))

    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(RESULT_DIR / "span_sweep.csv", index=False, encoding="utf-8-sig")
    sweep_summary = sweep.groupby("span")[
        ["purchase_mape", "redeem_mape", "weighted_mape_proxy"]
    ].mean()
    sweep_summary.to_csv(RESULT_DIR / "span_sweep_summary.csv", encoding="utf-8-sig")
    print("\n=== 水平校准天数敏感性（6 窗口平均）===")
    print(sweep_summary.to_string(float_format="%.4f"))
    print("\n=== 校准天数逐窗口 weighted proxy ===")
    print(
        sweep.pivot(index="origin", columns="span", values="weighted_mape_proxy").to_string(
            float_format="%.4f"
        )
    )


if __name__ == "__main__":
    main()
