from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parent
BALANCE_FILE = OUTPUT_DIR.parent / "data" / "user_balance_table.csv"
AMOUNT_COLUMNS = ["total_purchase_amt", "total_redeem_amt"]
FEN_PER_MILLION_YUAN = 100_000_000
HOLIDAYS = [
    ("2013 Mid-Autumn", "2013-09-19", "2013-09-21"),
    ("2014 Dragon Boat", "2014-05-31", "2014-06-02"),
    ("2014 Labour Day", "2014-05-01", "2014-05-03"),
    ("2014 Qingming", "2014-04-05", "2014-04-07"),
]
LONG_HOLIDAYS = [
    ("2014 Spring Festival", "2014-01-31", "2014-02-06"),
    ("2013 National Day", "2013-10-01", "2013-10-07"),
]


def load_daily_amounts():
    columns = ["report_date", *AMOUNT_COLUMNS]
    balances = pd.read_csv(BALANCE_FILE, usecols=columns, dtype="int64")
    daily = balances.groupby("report_date")[AMOUNT_COLUMNS].sum()
    daily.index = pd.to_datetime(daily.index, format="%Y%m%d")
    return daily


def main():
    parser = ArgumentParser(description="Plot daily amounts around holiday breaks.")
    parser.add_argument("--days", type=int, choices=(7, 14), default=7)
    parser.add_argument("--long-holidays", action="store_true", help="Compare Spring Festival and National Day.")
    args = parser.parse_args()
    days = args.days
    holidays = LONG_HOLIDAYS if args.long_holidays else HOLIDAYS
    # 同一组假期的连续休息天数相同，共用一个阴影区域。
    _, first, last = holidays[0]
    break_days = (pd.Timestamp(last) - pd.Timestamp(first)).days + 1
    daily = load_daily_amounts()
    padding = pd.Timedelta(days=days)
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for name, first, last in holidays:
        start, end = pd.Timestamp(first), pd.Timestamp(last)
        dates = pd.date_range(start - padding, end + padding)
        amounts = daily.loc[dates]
        offsets = (dates - start).days
        label = f"{name} ({start:%m/%d}–{end:%m/%d})"
        for ax, column in zip(axes, AMOUNT_COLUMNS):
            ax.plot(offsets, amounts[column] / FEN_PER_MILLION_YUAN, label=label, linewidth=1.2)
        print(f"{name}: {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}, {len(dates)} days")

    for ax, title in zip(axes, ["Purchase (buy)", "Redeem (sell)"]):
        ax.axvspan(-0.5, break_days - 0.5, color="0.5", alpha=0.15, label="Holiday break")
        ax.set_ylabel("Amount (million CNY)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper center")

    axes[-1].set_xticks(range(-days, days + break_days))
    axes[-1].set_xlabel("Days from start of holiday break")
    fig.suptitle("Daily purchase and redeem amounts around holidays")
    fig.tight_layout()
    filename = "holiday_compare.png" if days == 7 else "holiday_compare_14d.png"
    if args.long_holidays:
        filename = f"long_holiday_compare_{days}d.png"
    output = OUTPUT_DIR / filename
    fig.savefig(output, dpi=130)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
