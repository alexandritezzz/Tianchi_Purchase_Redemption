"""比较周周期基线上的三种残差回归器。"""

from itertools import count
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing import (
    HORIZON, TARGETS, TRAIN_END, load_daily_data, make_forecast_features, make_training_samples,
)
from forecast import BACKTEST_ORIGINS, MODEL_PARAMS, evaluate, fit_models, predict_amounts


def xgboost_model():
    p = MODEL_PARAMS
    return XGBRegressor(
        objective="reg:absoluteerror", tree_method="hist",
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        max_depth=p["max_depth"], max_leaves=p["num_leaves"],
        min_child_weight=p["min_child_samples"], colsample_bytree=p["colsample_bytree"],
        reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"],
        random_state=p["random_state"], n_jobs=p["n_jobs"],
    )


def fit_variant(samples, origin, factory):
    models = {}
    for task, (features, labels, metadata) in samples.items():
        visible = metadata["label_date"] <= origin
        models[task] = factory().fit(features.loc[visible], labels.loc[visible, task])
    return models


def forecast_window(daily, samples, origin):
    features = {task: make_forecast_features(daily, origin, task) for task in TARGETS}
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON)
    for frame in features.values():
        pd.testing.assert_index_equal(frame.index, dates, check_names=False)
    # 缩放仅使用当期可见的训练样本。
    variants = {
        "LightGBM": fit_models(samples, label_date_end=origin),
        "LinearRegression": fit_variant(
            samples, origin, lambda: make_pipeline(StandardScaler(), LinearRegression())
        ),
        "XGBoost": fit_variant(samples, origin, xgboost_model),
    }
    for name, models in variants.items():
        pred = predict_amounts(models, features)
        if not np.isfinite(pred.to_numpy()).all() or (pred < 0).any().any():
            raise ValueError(f"{origin} {name} 预测金额无效")
        yield name, pred


def export_submission(september, model, tag, directory):
    amounts = september[[f"{model}_purchase", f"{model}_redeem"]]
    content = amounts.to_csv(header=False, date_format="%Y%m%d", lineterminator="\n").encode("ascii")
    # 相同结果复用已有文件，预测变化时递增版本号。
    for version in count(1):
        suffix = "" if version == 1 else f"_v{version}"
        path = directory / f"tc_comp_predict_table_{tag}{suffix}.csv"
        try:
            with path.open("xb") as file:
                file.write(content)
        except FileExistsError:
            if path.read_bytes() != content:
                continue
        return path


def main():
    daily = load_daily_data()
    samples = {task: make_training_samples(daily, task) for task in TARGETS}
    rows = []
    for origin in BACKTEST_ORIGINS:
        for name, pred in forecast_window(daily, samples, origin):
            truth = daily.loc[pred.index, TARGETS]
            rows.append({"origin": origin.date(), "model": name, **evaluate(truth, pred)})

    results = pd.DataFrame(rows)
    metrics = ["purchase_mape", "redeem_mape", "weighted_mape_proxy"]
    print(results.to_string(index=False, float_format="%.8f"))
    print(results.groupby("model")[metrics].mean().to_string(float_format="%.8f"))

    # 以 8 月末为起点重新训练，按原提交口径四舍五入到分。
    predictions = [
        pred.round().astype("int64").add_prefix(f"{name}_")
        for name, pred in forecast_window(daily, samples, TRAIN_END)
    ]
    september = pd.concat(predictions, axis=1)
    pd.testing.assert_index_equal(
        september.index, pd.date_range("2014-09-01", "2014-09-30"), check_names=False
    )
    path = Path(__file__).with_name("september_predictions.tsv")
    september.to_csv(path, sep="\t", date_format="%Y%m%d", index_label="report_date")
    print(f"9 月逐日预测已保存至 {path}")
    for model, tag in [("LinearRegression", "linear_regression"), ("XGBoost", "xgboost")]:
        submission_path = export_submission(september, model, tag, path.parent)
        print(f"{model} 提交文件：{submission_path}")


if __name__ == "__main__":
    main()
