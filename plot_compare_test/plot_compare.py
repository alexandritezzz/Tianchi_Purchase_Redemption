# 三份 tc_comp_predict_table.csv 的买入/卖出金额曲线对比
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FILES = [
    (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redeem\fund-flow-prediction-tianchi_162\tc_comp_predict_table.csv", "fund-flow-prediction-tianchi_162"),
    (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redeem\Purchase-Redemption-Challenge-Baseline_167\results\tc_comp_predict_table.csv", "167"),
    # (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\output_20261130_131425_125.5967\tc_comp_predict_table.csv", "output_20261130 (125.5967)"),
    # (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\output_20261204_010814\tc_comp_predict_table.csv", "?_84"),
    # (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\output_20261204_011442\tc_comp_predict_table.csv", "?_84_6to4"),
    # (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\output_20261204_012045\tc_comp_predict_table.csv", "?_14_56_3to7"),
    (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\output_20261204_123030_127.7217\tc_comp_predict_table.csv", "?_14_56_7to3_127.7217"),
    (r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\holiday_center_distance_test\tc_comp_predict_table.csv", "with_holiday_calendar"),
]

COLS = ["date", "purchase", "redeem"]


def load(path):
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
    out = r"C:\Users\alexandrite\OneDrive\1_ML_EXP\Tianchi_Purchase_Redemption\plot_compare_test\compare.png"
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
