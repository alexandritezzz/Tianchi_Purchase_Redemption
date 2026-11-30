"""误差归因与序列结构诊断：判断 STL+ARIMA 的差距来自哪里。

读取 01_backtest.py 的产物，不改动任何已有文件；图与表写入 results/。
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULT_DIR = HERE / "results"
RESULT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

from data_processing import TARGETS, TRAIN_END, load_daily_data  # noqa: E402

MAIN_MODELS = [
    "weekday_baseline",
    "project_lgbm",
    "stl7_arima",
    "stl7_arima_dom",
    "stl7_sarimax_hol",
    "mstl7_30_arima",
]


def load_detail():
    detail = pd.read_csv(
        RESULT_DIR / "backtest_detail.csv", parse_dates=["report_date"]
    ).set_index("report_date")
    return detail


def horizon_blocks(detail):
    frame = detail.copy()
    frame["horizon"] = frame.groupby("origin").cumcount() + 1
    frame["bucket"] = pd.cut(
        frame["horizon"], bins=[0, 7, 14, 21, 30], labels=["1-7", "8-14", "15-21", "22-30"]
    )
    frame["position"] = pd.cut(
        frame.index.day, bins=[0, 10, 20, 31], labels=["day1-10", "day11-20", "day21-31"]
    )

    rows = []
    for model in MAIN_MODELS:
        for target in TARGETS:
            actual = frame[f"actual_{target}"].to_numpy(dtype=float)
            pred = frame[f"{model}_{target}"].to_numpy(dtype=float)
            rel = (pred - actual) / actual

            for label, group in frame.assign(rel=rel).groupby("bucket", observed=True):
                rows.append(
                    {
                        "model": model,
                        "target": target,
                        "group_type": "horizon",
                        "group": str(label),
                        "mape": float(group["rel"].abs().mean()),
                        "signed_bias": float(group["rel"].mean()),
                    }
                )

            for label, group in frame.assign(rel=rel).groupby("position", observed=True):
                rows.append(
                    {
                        "model": model,
                        "target": target,
                        "group_type": "month_position",
                        "group": str(label),
                        "mape": float(group["rel"].abs().mean()),
                        "signed_bias": float(group["rel"].mean()),
                    }
                )

            abs_bias = float(rel.mean())
            rows.append(
                {
                    "model": model,
                    "target": target,
                    "group_type": "bias",
                    "group": "all",
                    "mape": float(np.abs(rel).mean()),
                    "signed_bias": abs_bias,
                    # 扣掉整窗同号偏置后剩余的误差，用于区分“水平错”与“形状错”
                    "mape_after_removing_bias": float(np.abs(rel - abs_bias).mean()),
                }
            )

    return pd.DataFrame(rows)


def additive_r2(y, blocks):
    """加性哑变量模型（含截距）的解释力，避免交叉分组造成的虚假高 R²。"""
    values = y.to_numpy(dtype=float)
    design = [np.ones((len(values), 1))]
    for block in blocks:
        dummies = pd.get_dummies(pd.Series(np.asarray(block)), drop_first=True, dtype=float)
        design.append(dummies.to_numpy())
    design = np.column_stack(design)
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    resid = values - design @ coef
    return 1 - float(resid.var() / values.var())


def series_structure(daily):
    """log 空间方差分解、周振幅漂移、STL 强度与残差白噪声检验。"""
    rows = []
    for target in TARGETS:
        y = np.log1p(daily[target])

        weekday_r2 = additive_r2(y, [y.index.dayofweek])
        dom_r2 = additive_r2(y, [y.index.day])
        both_r2 = additive_r2(y, [y.index.dayofweek, y.index.day])
        trend_r2 = float(np.corrcoef(y.to_numpy(dtype=float), np.arange(len(y)))[0, 1] ** 2)

        stl = STL(y, period=7, robust=True).fit()
        var_resid = float(stl.resid.var())
        trend_strength = max(0.0, 1 - var_resid / float((stl.trend + stl.resid).var()))
        season_strength = max(
            0.0, 1 - var_resid / float((stl.seasonal + stl.resid).var())
        )

        # 周振幅随水平漂移 → 加性假设是否成立
        weekly = y.groupby(y.index.dayofweek).mean()
        quarter_amp = {}
        for quarter, block in y.groupby(y.index.to_period("Q")):
            mean_by_weekday = block.groupby(block.index.dayofweek).mean()
            quarter_amp[str(quarter)] = float(
                (mean_by_weekday.max() - mean_by_weekday.min()) / block.mean()
            )

        lb = acorr_ljungbox(stl.resid, lags=[14, 28], return_df=True)
        acf = pd.Series(stl.resid.to_numpy())
        acf_max = float(
            max(abs(acf.autocorr(lag)) for lag in range(1, 31))
        )

        rows.append(
            {
                "target": target,
                "weekday_r2": weekday_r2,
                "dom_r2": dom_r2,
                "weekday_plus_dom_r2": both_r2,
                "linear_trend_r2": trend_r2,
                "trend_strength": trend_strength,
                "seasonal_strength": season_strength,
                "weekly_amp_2013Q3": quarter_amp.get("2013Q3"),
                "weekly_amp_2014Q2": quarter_amp.get("2014Q2"),
                "weekly_amp_2014Q3": quarter_amp.get("2014Q3"),
                "ljungbox_p_lag14": float(lb["lb_pvalue"].iloc[0]),
                "ljungbox_p_lag28": float(lb["lb_pvalue"].iloc[1]),
                "resid_acf_max_lag30": acf_max,
                "weekday_mean_spread": float(weekly.max() - weekly.min()),
            }
        )
    return pd.DataFrame(rows)


def plot_stl(daily):
    fig, axes = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    for col, target in enumerate(TARGETS):
        y = np.log1p(daily[target])
        stl = STL(y, period=7, robust=True).fit()
        for row, (label, values) in enumerate(
            [
                ("log1p observed", y),
                ("trend", stl.trend),
                ("weekly seasonal", stl.seasonal),
                ("remainder", stl.resid),
            ]
        ):
            axes[row, col].plot(values.index, values.to_numpy(), linewidth=0.9)
            axes[row, col].set_ylabel(label, fontsize=8)
            axes[row, col].tick_params(labelsize=7)
        axes[0, col].set_title(f"{target}: STL(period=7, robust)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "fig_stl_decomposition.png", dpi=130)
    plt.close(fig)


def plot_backtest(detail, origin="2014-07-31"):
    block = detail.loc[detail["origin"] == origin]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, target in zip(axes, TARGETS):
        ax.plot(block.index, block[f"actual_{target}"].to_numpy() / 1e8, "o-", label="actual", linewidth=1.4)
        for model, style in [
            ("weekday_baseline", "--"),
            ("stl7_arima_dom", "-"),
            ("stl7_sarimax_hol", ":"),
        ]:
            ax.plot(
                block.index,
                block[f"{model}_{target}"].to_numpy() / 1e8,
                style,
                label=model,
                linewidth=1.2,
            )
        ax.set_ylabel(f"{target} (1e8 CNY cents)")
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_title(f"30-day backtest from {origin}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "fig_backtest_forecast.png", dpi=130)
    plt.close(fig)


def main():
    daily = load_daily_data(ROOT / "data", TRAIN_END)
    detail = load_detail()

    split = horizon_blocks(detail)
    split.to_csv(RESULT_DIR / "diag_error_split.csv", index=False, encoding="utf-8-sig")

    bias = split.loc[split["group_type"] == "bias"]
    print("=== 整窗带符号偏差（正=系统性高估）===")
    print(
        bias.pivot(index="model", columns="target", values=["signed_bias", "mape_after_removing_bias"])
        .reindex(MAIN_MODELS)
        .to_string(float_format="%.4f")
    )

    print("\n=== 误差随 horizon 变化（MAPE）===")
    horizon = split.loc[split["group_type"] == "horizon"]
    print(
        horizon.pivot_table(index="model", columns=["target", "group"], values="mape")
        .reindex(MAIN_MODELS)
        .to_string(float_format="%.4f")
    )

    print("\n=== 误差按月内位置（MAPE）===")
    position = split.loc[split["group_type"] == "month_position"]
    print(
        position.pivot_table(index="model", columns=["target", "group"], values="mape")
        .reindex(MAIN_MODELS)
        .to_string(float_format="%.4f")
    )

    structure = series_structure(daily)
    structure.to_csv(RESULT_DIR / "diag_series_structure.csv", index=False, encoding="utf-8-sig")
    print("\n=== 序列结构 ===")
    print(structure.set_index("target").T.to_string(float_format="%.4f"))

    plot_stl(daily)
    plot_backtest(detail)
    print(f"\n图已写入 {RESULT_DIR}")


if __name__ == "__main__":
    main()
