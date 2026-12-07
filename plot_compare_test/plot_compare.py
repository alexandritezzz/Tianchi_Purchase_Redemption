# 三份 tc_comp_predict_table.csv 的买入/卖出金额曲线对比
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PLOT_DIR.parent
# 对照工程默认与本项目相邻，也可用环境变量指定位置。
REFERENCE_DIR = Path(os.environ.get(
    "TIANCHI_REFERENCE_DIR", PROJECT_DIR.parent / "Tianchi_Purchase_Redeem"
)).expanduser()

SUBMISSION_FILE = "tc_comp_predict_table.csv"
BASELINE_167_RESULTS = REFERENCE_DIR / "Purchase-Redemption-Challenge-Baseline_167" / "results"
LONG_HOLIDAY_DIR = PROJECT_DIR / "long_holiday_center_distance_test"
PHASE_RUNS_DIR = PROJECT_DIR / "holiday_phase_calibration_test" / "runs"

FILES = [
    (REFERENCE_DIR / "fund-flow-prediction-tianchi_162" / SUBMISSION_FILE, "fund-flow-prediction-tianchi_162"),
    (BASELINE_167_RESULTS / "v105_restore_22_purchase.csv", "real_167"),
    # (PROJECT_DIR / "tc_comp_predict_table_avg_162_v105.csv", "162_167_avg"),
    # (r'calendar_reference_calibration_test/runs/reference_167_162/tc_comp_predict_table.csv', "after_calibration"),
    (r'calendar_reference_calibration_test\runs\to_160_clip_4\tc_comp_predict_table.csv', "after_calibration"),
    # 按需启用历史对照项。相似度图比较列表中的前两项。
    # (BASELINE_167_RESULTS / SUBMISSION_FILE, "167"),
    # (PROJECT_DIR / "output_20261204_012045" / SUBMISSION_FILE, "?_14_56_3to7"),
    # (PROJECT_DIR / "output_20261204_123030_127.7217" / SUBMISSION_FILE, "?_14_56_7to3_127.7217"),
    # (PROJECT_DIR / "holiday_center_distance_test" / SUBMISSION_FILE, "with_holiday_calendar"),
    # (LONG_HOLIDAY_DIR / SUBMISSION_FILE, "with_holiday_calendar_full"),
    # (LONG_HOLIDAY_DIR / "without_2013_national_day" / SUBMISSION_FILE, "with_holiday_calendar_full"),
    # (PHASE_RUNS_DIR / "default" / SUBMISSION_FILE, "with_holiday_calendar_calibrate"),
    # (PROJECT_DIR / "holiday_ridge_calibration_test" / SUBMISSION_FILE, "with_holiday_calendar_calibrate_ridge"),
]

COLS = ["date", "purchase", "redeem"]


def load(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到对比文件 {path}。若参考工程放在其他位置，请设置 TIANCHI_REFERENCE_DIR。"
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
    if(Path(out).exists()):
        Path(out).unlink()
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
