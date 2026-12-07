"""从仓库数据包补齐 data/，已有 CSV 保持原样。"""

from pathlib import Path
import shutil
import zipfile


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
FILES = (
    "comp_predict_table.csv",
    "mfd_bank_shibor.csv",
    "mfd_day_share_interest.csv",
    "user_balance_table.csv",
    "user_profile_table.csv",
)


def main():
    with zipfile.ZipFile(PROJECT_DIR / "Purchase Redemption Data.zip") as archive:
        members = {Path(name).name: name for name in archive.namelist() if not name.endswith("/")}
        missing = set(FILES).difference(members)
        if missing:
            raise ValueError(f"数据包缺少文件：{sorted(missing)}")
        DATA_DIR.mkdir(exist_ok=True)
        for name in FILES:
            destination = DATA_DIR / name
            if destination.exists():
                print(f"保留已有文件：{name}")
                continue
            with archive.open(members[name]) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
            print(f"已解压：{name}")


if __name__ == "__main__":
    main()
