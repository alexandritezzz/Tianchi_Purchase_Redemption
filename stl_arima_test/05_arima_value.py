"""ARIMA 到底贡献了什么：把水平项换成“最近 N 天去季节均值”，与 ARIMA 外推对照。

如果两者接近，说明 STL 的增益来自分解本身，ARIMA 只是可替换的水平估计器，
这也决定了“STL + ARIMA”这条路线的上限。

产物：stl_arima_test/results/arima_value_*.csv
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
)
from forecast import evaluate  # noqa: E402
from harness import ORIGINS, decompose  # noqa: E402
from stl_arima import from_log  # noqa: E402

SPANS = [28, 56]


def compose_with_level(parts, level_fc):
    total = level_fc + parts["seasonal_fc"] + parts["dom_fc"]
    return pd.Series(from_log(total), index=parts["target_index"])


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    rows = []

    for origin in ORIGINS:
        print(f"\n=== origin {origin:%Y-%m-%d} ===", flush=True)
        forecast_index = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        truth = daily.loc[forecast_index, TARGETS]
        features = make_forecast_features(daily, origin)

        blocks = {
            name: pd.DataFrame(index=forecast_index, columns=TARGETS, dtype=float)
            for name in ["weekday_baseline", "stl_arima", "stl_arima_anchor28", "stl_flat28", "stl_flat56"]
        }
        for target in TARGETS:
            blocks["weekday_baseline"][target] = features[f"{target}_baseline"].to_numpy()

        for target in TARGETS:
            parts = decompose(daily.loc[:origin, target], HORIZON)
            arima_fc = parts["level_fc"]

            blocks["stl_arima"][target] = compose_with_level(parts, arima_fc).to_numpy()

            shift28 = float(parts["level_series"].iloc[-28:].mean()) - float(arima_fc[:28].mean())
            blocks["stl_arima_anchor28"][target] = compose_with_level(parts, arima_fc + shift28).to_numpy()

            for span in SPANS:
                flat = float(parts["level_series"].iloc[-span:].mean())
                blocks[f"stl_flat{span}"][target] = compose_with_level(parts, flat).to_numpy()

        for name, values in blocks.items():
            rows.append(
                {"origin": origin.strftime("%Y-%m-%d"), "model": name, **evaluate(truth, values)}
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULT_DIR / "arima_value_metrics.csv", index=False, encoding="utf-8-sig")
    summary = (
        metrics.groupby("model")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]]
        .mean()
        .sort_values("weighted_mape_proxy")
    )
    summary.to_csv(RESULT_DIR / "arima_value_summary.csv", encoding="utf-8-sig")

    print("\n=== 6 窗口平均 ===")
    print(summary.to_string(float_format="%.4f"))
    print("\n=== 逐窗口 weighted proxy ===")
    print(
        metrics.pivot(index="origin", columns="model", values="weighted_mape_proxy").to_string(
            float_format="%.4f"
        )
    )


if __name__ == "__main__":
    main()
