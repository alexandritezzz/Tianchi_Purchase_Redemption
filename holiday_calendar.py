"""三日小长假中心日历，供阶段校准使用。"""

import numpy as np
import pandas as pd
from chinese_calendar import is_workday


FEATURE = "short_holiday_center_distance"
RADIUS = 7
DAY = pd.Timedelta(days=1)
# 国务院办公厅 2013、2014 年放假通知中的三日连休，中心是第二个休息日。
HOLIDAYS = {
    pd.Timestamp("2013-09-20"): "2013中秋",
    pd.Timestamp("2014-04-06"): "2014清明",
    pd.Timestamp("2014-05-02"): "2014劳动节",
    pd.Timestamp("2014-06-01"): "2014端午",
    pd.Timestamp("2014-09-07"): "2014中秋",
}
PHASES = {"pre": "节前", "holiday": "假期中", "post": "节后", "outside": "范围外"}


def holiday_calendar(dates):
    """按绝对距离找最近中心。同距时取更早的中心。"""
    centers = pd.DatetimeIndex(sorted(HOLIDAYS))
    differences = (
        np.subtract.outer(dates.to_numpy(dtype="datetime64[D]"),
                          centers.to_numpy(dtype="datetime64[D]"))
        .astype(int)
    )
    nearest = np.abs(differences).argmin(axis=1)
    offset = differences[np.arange(len(dates)), nearest]
    in_range = np.abs(offset) <= RADIUS
    phase = np.select([~in_range, offset < -1, offset > 1], ["outside", "pre", "post"],
                      default="holiday")
    return pd.DataFrame(
        {
            FEATURE: np.where(in_range, offset, np.nan),
            "holiday": np.where(in_range, centers.map(HOLIDAYS).to_numpy()[nearest], ""),
            "phase": pd.Series(phase, index=dates).map(PHASES),
        },
        index=dates,
    )


def check_calendar():
    for center in HOLIDAYS:
        rest = pd.date_range(center - DAY, center + DAY)
        assert all(not is_workday(date.date()) for date in rest)
    dates = pd.to_datetime(["2014-09-05", "2014-09-06", "2014-09-07", "2014-09-08",
                            "2014-09-09", "2014-09-14", "2014-09-15", "2014-01-01"])
    np.testing.assert_equal(holiday_calendar(dates)[FEATURE].to_numpy(),
                            [-2, -1, 0, 1, 2, 7, np.nan, np.nan])


