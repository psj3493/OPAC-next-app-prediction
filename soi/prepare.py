"""SOI: samples from a table of app openings (docs/SOI.md describes the table; the data cannot be shared).

    python soi/prepare.py --openings openings.csv

Split as for the public data on days 1-14; the intervention period (days 15-35) is the second test part E."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from common import save_log                                             # noqa: E402
from opac.data import STAGES, build_dataset, build_log, sessions_by_gap  # noqa: E402

LAST_DAY_BEFORE = 14


def prepare(openings: pd.DataFrame, folder: Path):
    d = openings.dropna(subset=["app"]).sort_values(["user", "time"], kind="stable")
    d = d.drop_duplicates(["user", "time", "app"])
    user, _ = pd.factorize(d.user, sort=True)                       # the original identifiers are not stored
    app, names = pd.factorize(d.app, sort=True)
    records = pd.DataFrame(dict(user=user, time=d.time.to_numpy().astype(np.int64), app=app))
    records["during"] = d.day.to_numpy() > LAST_DAY_BEFORE
    records["session"] = sessions_by_gap(records, records.during != records.during.shift())
    log = build_log("SOI", records, len(names), user.max() + 1)
    data = build_dataset(log)
    first_day = np.zeros(log.n_users, np.int64)                     # day number (since 1970) of study day 1
    offset = records.time // 86400 - (d.day.to_numpy() - 1)
    assert offset.groupby(records.user).nunique().max() == 1, "the column day does not fit the column time"
    first_day[records.user] = offset
    folder.mkdir(parents=True, exist_ok=True)
    data.save(folder / "data.npz")
    save_log(log, folder / "log.npz")
    np.save(folder / "first_day.npy", first_day)
    (folder / "apps.json").write_text(json.dumps(list(names), ensure_ascii=False))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--openings", required=True)
    p.add_argument("--work", default="work")
    a = p.parse_args()
    data = prepare(pd.read_csv(a.openings), Path(a.work) / "SOI")
    print({s: int((data.stage == i).sum()) for i, s in enumerate(STAGES)}, "samples")
