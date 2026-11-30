"""补充验证：关掉 Prophet 年度季节性后 HybridTS 是否改善 + 内置残差调参是否可用。

背景：主对比里 HybridTS 明显落后星期基线，怀疑是 427 天数据下 Prophet 年度季节性
过拟合（Prophet 自己会警告 yearly seasonality < 730 天不稳定）。这里做两个小实验。

1) yearly_seasonality=False：3 个窗口 x 2 个目标，重跑 hybridts / prophet_only
2) 残差模型的 MAPE 选参诊断：残差均值接近 0，sktime 用 MAPE 选参会遇到除零
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULT_DIR = HERE / "results"
RESULT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

sys.argv = [sys.argv[0]]

from data_processing import HORIZON, TARGETS, TRAIN_END, load_daily_data  # noqa: E402
from forecast import evaluate  # noqa: E402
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


def build(yearly, lgbm_depth_grid=(3,), horizon=HORIZON, train_df=None):
    prophet = ProphetModel(
        param_grid={"changepoint_prior_scale": [0.05]},
        cv_params={"initial": "300 days", "period": "30 days", "horizon": "30 days"},
        yearly_seasonality=yearly,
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
        param_grid={"estimator__max_depth": list(lgbm_depth_grid)},
    )
    return HybridForecaster(
        primary_model=prophet,
        secondary_model=lgbm,
        test_size=horizon,
        holidays_country="CN",
        holidays_state=None,
    )


def run(train_df, yearly=True, depth_grid=(3,)):
    years = sorted(
        set(train_df["ds"].dt.year.tolist())
        | {(train_df["ds"].max() + pd.Timedelta(days=HORIZON)).year}
    )
    kwargs = dict(
        paydays_set=None,
        min_year=min(years),
        max_year=max(years),
        holidays_country="CN",
        holidays_state=None,
    )
    holidays = create_holidays_prophet(years=years, country="CN", state=None)
    features = create_features(train_df[["ds"]], **kwargs)
    future = pd.DataFrame(
        {
            "ds": pd.date_range(
                train_df["ds"].max() + pd.Timedelta(days=1), periods=HORIZON, freq="D"
            )
        }
    )
    future_features = create_features(future, **kwargs)

    model = build(yearly, depth_grid, train_df=train_df)
    model.fit(train_df, holidays=holidays, features=features)
    out = model.predict(
        horizon=HORIZON, features=future_features, start_date=train_df["ds"].max()
    )
    return model, out.set_index("data")


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    rows = []

    print("=== 实验 1：yearly_seasonality=False ===", flush=True)
    for origin in ORIGINS:
        idx = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        truth = daily.loc[idx, TARGETS]
        hybrid = pd.DataFrame(index=idx, columns=TARGETS, dtype=float)
        prophet_only = pd.DataFrame(index=idx, columns=TARGETS, dtype=float)
        cost = 0.0
        for target in TARGETS:
            train_df = pd.DataFrame(
                {"ds": daily.loc[:origin].index, "y": daily.loc[:origin, target].astype(float).to_numpy()}
            )
            start = time.perf_counter()
            _, out = run(train_df, yearly=False)
            cost += time.perf_counter() - start
            hybrid[target] = out["forecast_final"].to_numpy(dtype=float)
            prophet_only[target] = out["forecast_primary_base"].to_numpy(dtype=float)
        for name, values in [("hybridts_no_yearly", hybrid), ("prophet_only_no_yearly", prophet_only)]:
            rows.append(
                {"origin": origin.strftime("%Y-%m-%d"), "model": name,
                 "seconds": round(cost, 1), **evaluate(truth, values)}
            )
            print(f"{origin:%Y-%m-%d} {name}: " + str({k: round(v, 4) for k, v in rows[-1].items() if k.endswith('mape') or k == 'weighted_mape_proxy'}), flush=True)

    ablation = pd.DataFrame(rows)
    ablation.to_csv(RESULT_DIR / "ablation_no_yearly.csv", index=False, encoding="utf-8-sig")
    print("\n=== 实验 1 平均 ===")
    print(ablation.groupby("model")[["purchase_mape", "redeem_mape", "weighted_mape_proxy"]].mean().to_string(float_format="%.4f"))

    print("\n=== 实验 2：残差模型的 MAPE 选参诊断（2014-07-31 purchase，depth 3 vs 7）===", flush=True)
    origin = pd.Timestamp("2014-07-31")
    train_df = pd.DataFrame(
        {"ds": daily.loc[:origin].index, "y": daily.loc[:origin, "purchase"].astype(float).to_numpy()}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, out = run(train_df, yearly=False, depth_grid=(3, 7))
    chosen = model.secondary_model.model_
    try:
        print("选中的参数 max_depth：", chosen.estimator.get_params().get("max_depth"))
    except Exception as exc:  # noqa: BLE001
        print("未能读取选中参数：", repr(exc))
    counts = {}
    for w in caught:
        key = f"{w.category.__name__}: {str(w.message)[:120]}"
        counts[key] = counts.get(key, 0) + 1
    for key, count in sorted(counts.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  [{count}x] {key}")


if __name__ == "__main__":
    main()
