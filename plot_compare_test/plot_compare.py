# 不同 tc_comp_predict_table.csv 的买入/卖出金额曲线对比
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PLOT_DIR.parent
# 默认使用仓库内的参考提交；显式设置环境变量时兼容外部参考工程。
REFERENCE_DIR = os.environ.get("TIANCHI_REFERENCE_DIR")
REFERENCE_DIR = Path(REFERENCE_DIR).expanduser().resolve() if REFERENCE_DIR else None

SUBMISSION_FILE = "tc_comp_predict_table.csv"
REFERENCE_FILES = PLOT_DIR / "reference_submissions"

FILES = [
    (REFERENCE_DIR / "fund-flow-prediction-tianchi_162" / SUBMISSION_FILE
     if REFERENCE_DIR else REFERENCE_FILES / "reference_162.csv", "fund-flow-prediction-tianchi_162"),
    (REFERENCE_DIR / "Purchase-Redemption-Challenge-Baseline_167" / "results" / "v105_restore_22_purchase.csv"
     if REFERENCE_DIR else REFERENCE_FILES / "reference_167.csv", "real_167"),
    (PROJECT_DIR / "output_correction_migration_20261207" / SUBMISSION_FILE, "after_calibration"),
]

COLS = ["date", "purchase", "redeem"]


def load(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到对比文件 {path}。请检查仓库参考提交、结果归档或 TIANCHI_REFERENCE_DIR 配置。"
        )
    df = pd.read_csv(path, header=None, names=COLS)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.sort_values("date").reset_index(drop=True)


def main():
    frames = [(name, load(path)) for path, name in FILES]

    # 单位换算为亿元，便于阅读
    scale = 1e8
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for col, ax, title in [
        ("purchase", axes[0], "Purchase (buy)"),
        ("redeem", axes[1], "Redeem (sell)"),
    ]:
        for name, df in frames:
            ax.plot(df["date"], df[col] / scale, label=name, linewidth=1.2)
        ax.set_ylabel("amount (1e8)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlabel("date")
    fig.suptitle("Total purchase / redeem amount comparison")
    fig.tight_layout()
    out = PLOT_DIR / "compare.png"
    fig.savefig(out, dpi=130)
    print("saved:", out)

    # 简单统计，便于核对差异
    for name, df in frames:
        print(
            f"{name:35s} days={len(df)} "
            f"purchase_sum={df['purchase'].sum() / scale:.2f}e8 "
            f"redeem_sum={df['redeem'].sum() / scale:.2f}e8"
        )


if __name__ == "__main__":
    main()
