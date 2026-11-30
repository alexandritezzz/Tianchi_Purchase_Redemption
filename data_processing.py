"""Data loading, validation, feature engineering and training samples."""

from pathlib import Path
import numpy as np
import pandas as pd

from features import (
    HORIZON,
    LOOKBACK,
    TARGETS,
    make_forecast_features,
    make_origin_features,
)

# 数据目录固定为项目根目录下的 data/，不依赖运行时的工作目录。
DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_END = pd.Timestamp("2014-08-31")


# 数据读取与检查
def parse_dates(series):
    """兼容 20140831 和 2014-08-31。"""
    text = series.astype(str).str.strip()
    compact = text.str.fullmatch(r"\d{8}")

    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    result.loc[compact] = pd.to_datetime(
        text.loc[compact], format="%Y%m%d", errors="raise"
    )
    result.loc[~compact] = pd.to_datetime(text.loc[~compact], errors="raise")
    return result


def load_daily_data(data_dir=DATA_DIR, train_end=TRAIN_END):
    """Load and validate daily data up to train_end."""
    data_dir = Path(data_dir)
    train_end = pd.Timestamp(train_end)
    path = data_dir / "user_balance_table.csv"
    columns = [
        "user_id",
        "report_date",
        "tBalance",
        "total_purchase_amt",
        "total_redeem_amt",
        "direct_purchase_amt",
        "share_amt",
        "consume_amt",
        "transfer_amt",
    ]
    raw = pd.read_csv(path, usecols=columns, dtype={"report_date": str})
    raw["report_date"] = parse_dates(raw["report_date"])

    # 防止输入文件意外包含测试期数据。
    raw = raw.loc[raw["report_date"] <= train_end].copy()

    if raw.empty:
        raise ValueError("没有读取到训练数据。")
    if raw.duplicated(["user_id", "report_date"]).any():
        raise ValueError("存在重复的 用户-日期 记录，请先检查数据。")

    amount_columns = [c for c in columns if c not in {"user_id", "report_date"}]
    raw[amount_columns] = raw[amount_columns].apply(pd.to_numeric, errors="raise")

    if raw[amount_columns].isna().any().any():
        raise ValueError("关键金额字段存在缺失值，请检查输入文件。")

    if (raw[amount_columns] < 0).any().any():
        raise ValueError("金额字段存在负值，请检查输入文件。")

    daily = raw.groupby("report_date").agg(
        purchase=("total_purchase_amt", "sum"),
        redeem=("total_redeem_amt", "sum"),
        direct_purchase=("direct_purchase_amt", "sum"),
        share=("share_amt", "sum"),
        consume=("consume_amt", "sum"),
        transfer=("transfer_amt", "sum"),
        balance=("tBalance", "sum"),
        recorded_users=("user_id", "nunique"),
    )
    daily = daily.sort_index()

    # 某些用户没有记录是正常的；整个日期缺失则不能直接补成零。
    expected_index = pd.date_range(daily.index.min(), train_end, freq="D")
    missing_dates = expected_index.difference(daily.index)
    if len(missing_dates):
        raise ValueError(
            "缺少整天数据，不能直接当成零："
            + ", ".join(d.strftime("%Y%m%d") for d in missing_dates)
        )

    daily = daily.reindex(expected_index)
    daily.index.name = "report_date"

    # 申购包含收益：这里只校验，不再追加收益。
    purchase_diff = (
        daily["purchase"] - daily["direct_purchase"] - daily["share"]
    ).abs()
    if purchase_diff.max() > 0:
        print("警告：部分日期的总申购不等于直接申购加收益，请核对。")

    daily = join_rate_table(
        daily,
        data_dir / "mfd_day_share_interest.csv",
        prefix="yield",
        train_end=train_end,
    )
    daily = join_rate_table(
        daily, data_dir / "mfd_bank_shibor.csv", prefix="shibor", train_end=train_end
    )

    return daily.astype(float)


def join_rate_table(daily, path, prefix, train_end=TRAIN_END):
    if not path.exists():
        print(f"未找到 {path.name}，跳过该组利率特征。")
        return daily

    rates = pd.read_csv(path, dtype={"mfd_date": str})
    rates["mfd_date"] = parse_dates(rates["mfd_date"])
    rates = rates.loc[rates["mfd_date"] <= train_end].copy()

    if rates["mfd_date"].duplicated().any():
        raise ValueError(f"{path.name} 存在重复日期。")

    rates = rates.set_index("mfd_date").sort_index()
    rates = rates.apply(pd.to_numeric, errors="raise")
    rates.columns = [f"{prefix}_{c}" for c in rates.columns]

    # 在完整日历上向前填充，只用以前发布的值。
    # 不使用 bfill，避免把未来值填到过去。
    full_index = rates.index.union(daily.index).sort_values()
    rates = rates.reindex(full_index).ffill().reindex(daily.index)

    return daily.join(rates)


# 训练样本
def make_training_samples(daily, task=None):
    """
    每个历史预测时点生成 30 个样本。
    样本包含 origin 和 label_date，供回测严格截断。

    这些样本共享历史，不能理解为独立的新观测。
    task 为 None 时使用全部特征并生成两个任务的标签；否则只生成该任务的样本和标签。
    """
    feature_blocks = []
    label_blocks = []
    metadata_blocks = []

    origins = daily.index[LOOKBACK - 1 : len(daily) - HORIZON]

    for origin in origins:
        features = make_forecast_features(daily, origin, task)
        truth = daily.loc[features.index, TARGETS]

        labels = pd.DataFrame(index=features.index)
        for target in TARGETS if task is None else [task]:
            # 学习相对于周周期基线的对数修正。
            labels[target] = np.log1p(truth[target]) - np.log1p(
                features[f"{target}_baseline"]
            )

        metadata = pd.DataFrame(
            {
                "origin": origin,
                "label_date": features.index,
            },
            index=features.index,
        )

        feature_blocks.append(features)
        label_blocks.append(labels)
        metadata_blocks.append(metadata)

    if not feature_blocks:
        raise ValueError("数据不足，无法构造训练样本。")

    X = pd.concat(feature_blocks, ignore_index=True)
    y = pd.concat(label_blocks, ignore_index=True)
    metadata = pd.concat(metadata_blocks, ignore_index=True)

    return X, y, metadata
