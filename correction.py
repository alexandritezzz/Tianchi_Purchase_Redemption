"""运行 LightGBM、四阶段校准和每日百分比修正，导出 9 月提交。"""

import argparse
import csv
from datetime import datetime
from decimal import Decimal
import json
from pathlib import Path
import re

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
COLUMNS = ["purchase", "redeem"]


def read_submission(path, dates):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    if (
        any(len(row) != 3 for row in rows)
        or [row[0] for row in rows] != dates.strftime("%Y%m%d").tolist()
        or any(re.fullmatch(r"[0-9]+", value) is None for row in rows for value in row[1:])
    ):
        raise ValueError(f"{path} 必须包含 9 月连续 30 天的无表头、非负整数分预测。")
    return pd.DataFrame(
        [(int(purchase), int(redeem)) for _, purchase, redeem in rows],
        index=dates,
        columns=COLUMNS,
    )


def apply_offsets(base, offsets):
    date_keys = base.index.strftime("%Y%m%d")
    if not isinstance(offsets, dict) or set(offsets) != set(date_keys):
        raise ValueError("offset_percent 必须覆盖 9 月全部 30 天。")
    for date, entry in offsets.items():
        if not isinstance(entry, dict) or set(entry) != set(COLUMNS):
            raise ValueError(f"{date} 必须分别设置申购、赎回的百分比。")
        for target, percent in entry.items():
            if (
                type(percent) not in (int, Decimal)
                or not Decimal(percent).is_finite()
                or percent < -100
            ):
                raise ValueError(f"{date} {target} 的百分比必须为有限数字且不小于 -100。")

    detail = base.add_prefix("base_")
    for target in COLUMNS:
        percentages = [Decimal(offsets[date][target]) for date in date_keys]
        detail[f"offset_percent_{target}"] = percentages
        detail[target] = [
            round(int(amount) * (1 + percent / 100))
            for amount, percent in zip(base[target], percentages)
        ]
    return detail


def run(config_path, run_dir, base_path=None):
    config = json.loads(config_path.read_text(encoding="utf-8"), parse_float=Decimal)
    dates = pd.date_range("2014-09-01", "2014-09-30", name="report_date")
    if base_path is None:
        from holiday_phase_calibration import run as run_phase

        base_path = run_phase(config_path.parent / config["phase_config"], run_dir / "phase")
    base = read_submission(Path(base_path), dates)
    detail = apply_offsets(base, config["offset_percent"])

    destination = run_dir / "tc_comp_predict_table.csv"
    path_data = {
        run_dir / "correction_config.json": config_path.read_text(encoding="utf-8"),
        destination: detail[COLUMNS].to_csv(header=False, date_format="%Y%m%d", lineterminator="\n"),
        run_dir / "september_predictions.tsv": detail.to_csv(sep="\t", lineterminator="\n"),
    }
    # 相同参数可重复运行，已存在的结果需要与本次生成内容完全一致。
    for path, content in path_data.items():
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"{path} 已存在且内容不同，请指定新的 --run-name。")
    run_dir.mkdir(parents=True, exist_ok=True)
    for path, content in path_data.items():
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="") as file:
                file.write(content)
    # 回读校验格式与全部金额，避免导出时改变取整结果。
    pd.testing.assert_frame_equal(read_submission(destination, dates), detail[COLUMNS])
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "correction_config.json")
    parser.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--base", type=Path, help="直接修正已有阶段提交，省略时重新训练并校准")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("--run-name 仅允许字母、数字、下划线和连字符。")
    print(run(args.config.resolve(), PROJECT_DIR / f"output_correction_{args.run_name}", args.base))


if __name__ == "__main__":
    main()
