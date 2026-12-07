# 三份 tc_comp_predict_table.csv 的买入/卖出金额曲线对比
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.dates import DateFormatter
from matplotlib.ticker import PercentFormatter
from pandas import date_range

if __package__:
    from .plot_compare import FILES, load
else:
    from plot_compare import FILES, load


def main():
    frames = [(name, load(path)) for path, name in FILES]

    # 单位换算为亿元，便于阅读
    scale = 1e8
    fig, axes = plt.subplots(
        4, 1, figsize=(14, 10), sharex=True, layout="constrained",
        height_ratios=[4, 0.9, 4, 0.9],
    )
    pair = [df.set_index("date")[["purchase", "redeem"]] for _, df in frames[:2]]
    first, second = pair[0].align(pair[1], join="inner", axis=0)
    # 按申购和赎回分别放缩 162 与 167 的 30 个单日绝对差。
    daily_gap = (first - second).abs()
    min_gap = daily_gap.min()
    gap_range = daily_gap.max() - min_gap
    similarity = 1 - (daily_gap - min_gap).div(gap_range.where(gap_range.ne(0)))
    # 所有日期的差值相同时，所有可比较日期都并列记为 100%。
    similarity = similarity.mask(daily_gap.notna() & gap_range.eq(0), 1)
    palette = plt.get_cmap("YlGnBu")
    color_scale = Normalize(0, 1)
    for col, ax, bar_ax, title in [
        ("purchase", axes[0], axes[1], "Purchase (buy)"),
        ("redeem", axes[2], axes[3], "Redeem (sell)"),
    ]:
        for name, df in frames:
            ax.plot(df["date"], df[col] / scale, label=name, linewidth=1.2)
        ax.set_ylabel("amount (1e8)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

        daily = similarity[col].dropna()
        bar_ax.bar(daily.index, daily, width=0.82, color=palette(color_scale(daily)))
        bar_ax.set_ylim(0, 1.3)
        bar_ax.set_yticks([0, 0.5, 1])
        bar_ax.yaxis.set_major_formatter(PercentFormatter(1))
        bar_ax.set_ylabel("162 vs 167\nsimilarity", fontsize=9)
        bar_ax.set_axisbelow(True)
        bar_ax.grid(axis="y", alpha=0.25)
        bar_ax.tick_params(axis="y", labelsize=8)
        for day, score in daily.items():
            bar_ax.annotate(f"{score:.1%}", (day, score), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=6)

    dates = date_range(first.index.min(), first.index.max(), freq="7D")
    axes[-1].set_xticks(dates)
    axes[-1].xaxis.set_major_formatter(DateFormatter("%m-%d"))
    axes[-1].set_xlabel("date (2014)")
    fig.suptitle("Total purchase / redeem amount comparison")
    out = Path(__file__).resolve().with_name("compare_similarity_minmax_weekly.png")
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
