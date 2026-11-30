"""原理层诊断：误差到底来自哪里。

回答三个问题（不训练模型，全部基于已有回测明细与原始数据统计）：
A. 误差是否随 horizon 累积恶化？（无条件外推 vs 条件基线）
B. 误差是否有"月内位置"系统性偏差？（Prophet 只有周/年季节项，缺少月内周期）
C. 季节效应是乘性还是加性？（Prophet 默认加性，周振幅随水平变化会被平均掉）

另外做一次 log 空间 Prophet 对照，量化"尺度/乘性假设"能解释多少差距。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULT_DIR = HERE / "results"
sys.path.insert(0, str(ROOT))

from data_processing import TARGETS, TRAIN_END, load_daily_data  # noqa: E402

MODELS = ["hybridts", "prophet_only", "project_lgbm", "weekday_base"]


def load_detail():
    detail = pd.read_csv(RESULT_DIR / "backtest_detail.csv", encoding="utf-8-sig")
    detail["report_date"] = pd.to_datetime(detail["report_date"])
    detail["horizon"] = detail.groupby("origin").cumcount() + 1
    return detail


def relative_error(detail, model, target):
    actual = detail[f"actual_{target}"].to_numpy(dtype=float)
    pred = detail[f"{model}_{target}"].to_numpy(dtype=float)
    return (pred - actual) / actual


def by_horizon(detail):
    rows = []
    buckets = [(1, 7), (8, 15), (16, 22), (23, 30)]
    for model in MODELS:
        for target in TARGETS:
            err = np.abs(relative_error(detail, model, target))
            for lo, hi in buckets:
                mask = detail["horizon"].between(lo, hi).to_numpy()
                rows.append(
                    {"model": model, "target": target, "horizon_bucket": f"{lo}-{hi}",
                     "mape": float(err[mask].mean())}
                )
    return pd.DataFrame(rows)


def by_month_position(detail):
    rows = []
    day = detail["report_date"].dt.day
    bins = pd.cut(day, [0, 5, 10, 15, 20, 25, 31], labels=["1-5", "6-10", "11-15", "16-20", "21-25", "26-30"])
    for model in MODELS:
        for target in TARGETS:
            err = relative_error(detail, model, target)
            for label, sub in pd.DataFrame({"bin": bins, "err": err}).groupby("bin", observed=True):
                rows.append(
                    {"model": model, "target": target, "day_of_month": str(label),
                     "mean_signed_relerr": float(sub["err"].mean()),
                     "mape": float(sub["err"].abs().mean())}
                )
    return pd.DataFrame(rows)


def series_structure(daily):
    """乘性/加性证据：周振幅与月内振幅相对水平的比例是否随时间稳定。"""
    out = []
    log_y = {t: np.log(daily[t]) for t in TARGETS}

    for target in TARGETS:
        # 按季度看：周内效应（相对月均值）的振幅
        for label, block in daily[target].groupby(daily.index.to_period("Q")):
            if len(block) < 60:
                continue
            profile = block.groupby(block.index.dayofweek).mean()
            amp = (profile.max() - profile.min()) / block.mean()
            out.append({"target": target, "period": str(label), "stat": "weekly_amp_ratio",
                        "level_mean": float(block.mean()), "value": float(amp)})

        # 月内效应：日 1-10 与 21-31 的均值比
        for label, block in daily[target].groupby(daily.index.to_period("Q")):
            if len(block) < 60:
                continue
            first = block[block.index.day <= 10].mean()
            last = block[block.index.day >= 21].mean()
            out.append({"target": target, "period": str(label), "stat": "first10_over_last11",
                        "level_mean": float(block.mean()), "value": float(first / last)})

        # R² 分解：只用星期哑变量 vs 星期+月内日哑变量（log 空间）
        y = log_y[target].to_numpy()
        base = np.ones(len(y))
        weekday = np.column_stack([base] + [(daily.index.dayofweek == w).astype(float) for w in range(1, 7)])
        day = np.column_stack([base] + [(daily.index.day == d).astype(float) for d in range(2, 32)])

        def r2(mat):
            coef, *_ = np.linalg.lstsq(mat, y, rcond=None)
            resid = y - mat @ coef
            return 1 - resid.var() / y.var()

        out.append({"target": target, "period": "full", "stat": "r2_weekday_only",
                    "level_mean": float(daily[target].mean()), "value": float(r2(weekday))})
        out.append({"target": target, "period": "full", "stat": "r2_weekday_plus_dayofmonth",
                    "level_mean": float(daily[target].mean()), "value": float(r2(np.column_stack([weekday, day]))) })

    return pd.DataFrame(out)


def bias_decomposition(detail):
    """把误差拆成"整体水平偏置"与"偏置以外的波动"。"""
    rows = []
    for model in MODELS:
        for target in TARGETS:
            actual = detail[f"actual_{target}"].to_numpy(dtype=float)
            pred = detail[f"{model}_{target}"].to_numpy(dtype=float)
            rel = (pred - actual) / actual
            # 若允许整体乘一个最优常数（即水平完全正确），剩余误差是多少
            ratio = np.mean(pred / actual)
            adjusted = np.abs(pred / ratio - actual) / actual
            rows.append(
                {
                    "model": model,
                    "target": target,
                    "mape": float(np.abs(rel).mean()),
                    "mean_signed_relerr": float(rel.mean()),
                    "mape_if_level_fixed": float(adjusted.mean()),
                }
            )
    return pd.DataFrame(rows)


def prophet_in_log_space(origins=None):
    """直接用 Prophet（关闭年度季节性）在 log1p 空间拟合，量化尺度/乘性假设的影响。"""
    from prophet import Prophet

    origins = origins or [pd.Timestamp("2014-05-31"), pd.Timestamp("2014-06-30"), pd.Timestamp("2014-07-31")]
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    rows = []
    for origin in origins:
        idx = pd.date_range(origin + pd.Timedelta(days=1), periods=30, freq="D")
        truth = daily.loc[idx, TARGETS]
        window = {}
        for target in TARGETS:
            train = pd.DataFrame({"ds": daily.loc[:origin].index,
                                  "y": np.log1p(daily.loc[:origin, target].to_numpy())})
            model = Prophet(yearly_seasonality=False, weekly_seasonality=True,
                            daily_seasonality=False, changepoint_prior_scale=0.05)
            model.fit(train)
            fc = model.predict(pd.DataFrame({"ds": idx}))["yhat"].to_numpy()
            pred = np.maximum(np.expm1(fc), 0.0)
            rel = np.abs(pred - truth[target].to_numpy()) / truth[target].to_numpy()
            window[target] = float(rel.mean())
            rows.append({"origin": origin.strftime("%Y-%m-%d"), "target": target,
                         "prophet_logspace_mape": float(rel.mean())})
            print(f"  {origin:%Y-%m-%d} {target} log-space Prophet MAPE = {rel.mean():.4f}", flush=True)
        rows.append({
            "origin": origin.strftime("%Y-%m-%d"), "target": "weighted",
            "prophet_logspace_mape": 0.45 * window["purchase"] + 0.55 * window["redeem"],
        })
        print(f"  {origin:%Y-%m-%d} weighted proxy = {0.45 * window['purchase'] + 0.55 * window['redeem']:.4f}", flush=True)
    return pd.DataFrame(rows)


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    detail = load_detail()

    print("=== A. MAPE 随 horizon 变化（30 天预测窗口内分段）===")
    h = by_horizon(detail)
    h.to_csv(RESULT_DIR / "diag_by_horizon.csv", index=False, encoding="utf-8-sig")
    print(h.pivot_table(index=["target", "horizon_bucket"], columns="model", values="mape")
          .reindex(columns=MODELS).to_string(float_format="%.4f"))

    print("\n=== B. 误差的月内位置偏差（signed = (pred-actual)/actual 的均值）===")
    m = by_month_position(detail)
    m.to_csv(RESULT_DIR / "diag_by_month_position.csv", index=False, encoding="utf-8-sig")
    signed = m.pivot_table(index=["target", "day_of_month"], columns="model", values="mean_signed_relerr")
    print(signed.reindex(columns=MODELS).to_string(float_format="%+.4f"))
    spread = signed.reindex(columns=MODELS).groupby(level=0).agg(lambda s: s.max() - s.min())
    print("\n各模型月内偏差的极差（越大说明存在未被建模的月内结构）：")
    print(spread.to_string(float_format="%.4f"))

    print("\n=== C. 序列结构：加性 or 乘性 ===")
    s = series_structure(daily)
    s.to_csv(RESULT_DIR / "diag_series_structure.csv", index=False, encoding="utf-8-sig")
    piv = s[s["stat"].isin(["weekly_amp_ratio", "first10_over_last11"])]
    print(piv.pivot_table(index=["target", "period"], columns="stat", values="value")
          .to_string(float_format="%.4f"))
    r2 = s[s["stat"].str.startswith("r2_")]
    print("\nlog 空间方差解释率：")
    print(r2.pivot_table(index="target", columns="stat", values="value").to_string(float_format="%.4f"))

    print("\n=== D. 误差分解：整体水平偏置 vs 其它 ===")
    b = bias_decomposition(detail)
    b.to_csv(RESULT_DIR / "diag_bias.csv", index=False, encoding="utf-8-sig")
    print(b.to_string(index=False, float_format="%+.4f"))

    print("\n=== E. log 空间 Prophet 对照（量化乘性/尺度假设）===")
    logp = prophet_in_log_space()
    logp.to_csv(RESULT_DIR / "diag_prophet_logspace.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
