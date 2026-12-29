"""Daily screen-on time and its change at the start of the intervention (Fig. 3 a).

    python soi/daily_use.py --screen screen.csv

screen.csv: one row per screen event with the columns user, day (study day, from 1), second (since midnight) and on
(1 = screen on, 0 = screen off); optional valid_days.csv with the columns user and day."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400


def minutes_per_day(screen: pd.DataFrame) -> pd.DataFrame:
    """The first "on" opens a period of use and the next "off" closes it; periods are divided at midnight."""
    rows = []
    for user, g in screen.sort_values(["user", "day", "second"], kind="stable").groupby("user"):
        total, start = np.zeros(int(g.day.max()) + 1), None
        for t, on in zip((g.day * DAY + g.second).tolist(), g.on.astype(bool)):
            if on:
                start = t if start is None else start
            elif start is not None:
                for d in range(int(start // DAY), int(t // DAY) + 1):
                    total[d] += min(t, (d + 1) * DAY) - max(start, d * DAY)
                start = None
        rows += [(user, d, total[d] / 60) for d in range(1, len(total))]
    return pd.DataFrame(rows, columns=["user", "day", "minutes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--screen", required=True)
    p.add_argument("--valid-days")
    p.add_argument("--work", default="work")
    a = p.parse_args()
    use = minutes_per_day(pd.read_csv(a.screen))
    if a.valid_days:
        use = use.merge(pd.read_csv(a.valid_days)[["user", "day"]], on=["user", "day"])
    table = use.groupby("day").minutes.agg(["mean", "size"]).rename(columns={"size": "users"}).reset_index()
    folder = Path(a.work) / "SOI" / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "daily_use.csv", index=False)
    print(table.round(1).to_string())
