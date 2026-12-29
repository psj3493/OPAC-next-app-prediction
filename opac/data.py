"""App-usage logs -> prediction samples with a chronological split per user.

Every sample is one moment at which a user has just opened an app; the target is the app opened next.
Consecutive openings of the same app are merged, so the next app always differs from the current one.

The sessions of each user are split in time order:

    P 50 %  training of the backbones            C 10 %  fitting the correction ("calibration")
    A 10 %  early stopping of the backbones      D 20 %  test
    B 10 %  choice of settings ("tuning")        E       SOI only: the intervention period, second test part

Samples are stored user by user in time order, so the earlier records of a sample are the rows of the
same user above it.
"""
from __future__ import annotations

import json
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = "PABCDE"
HISTORY = 20                                   # openings stored per sample, the current app included
GAP_EDGES = [0, 1, 3, 10, 30, 60, 300]         # seconds since the previous opening -> 8 classes
SESSION_GAP = 1800                             # seconds without use that end a session (Tsinghua, SOI)
MIN_SESSIONS = 10
SPLIT = (5, 6, 7, 8)                           # tenths of the sessions at which A, B, C and D start


@dataclass
class Dataset:
    name: str
    n_apps: int
    n_users: int
    user: np.ndarray           # (n,)
    stage: np.ndarray          # (n,) index into STAGES
    time: np.ndarray           # (n,) seconds
    inputs: np.ndarray         # (n, 20, 4) app + 1, gap class, hour, weekday; newest first; 0 = empty place
    seconds: np.ndarray        # (n, 20) seconds between each opening and the newest one
    next_app: np.ndarray       # (n,) target
    session_len: np.ndarray    # (n,) openings of the running session among the last 20
    is_record: np.ndarray | None = None        # row is added to the personal records after it has been seen
    is_query: np.ndarray | None = None         # row is predicted

    def __post_init__(self):
        # In the original logs every row is both. They differ only when the records are altered (alter.py).
        if self.is_record is None:
            self.is_record = np.ones(len(self.user), bool)
        if self.is_query is None:
            self.is_query = np.ones(len(self.user), bool)

    @property
    def current(self) -> np.ndarray:
        return self.inputs[:, 0, 0].astype(np.int64) - 1

    @property
    def previous(self) -> np.ndarray:
        """App opened before the current one, -1 if there is none."""
        return self.inputs[:, 1, 0].astype(np.int64) - 1

    @property
    def stages(self) -> str:
        return "".join(s for i, s in enumerate(STAGES) if (self.stage == i).any())

    def rows(self, stages: str) -> np.ndarray:
        """Rows to predict in the given stages, e.g. rows("PA")."""
        return np.flatnonzero(self.is_query & np.isin(self.stage, [STAGES.index(s) for s in stages]))

    def user_slices(self) -> dict[int, np.ndarray]:
        """Rows of every user in time order."""
        cut = np.flatnonzero(np.diff(self.user)) + 1
        return {int(self.user[r[0]]): r for r in np.split(np.arange(len(self.user)), cut)}

    def weights(self, rows: np.ndarray) -> np.ndarray:
        return user_weights(self.user[rows])

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path) -> "Dataset":
        with np.load(path) as z:
            f = {k: z[k] for k in z.files}
        return cls(str(f.pop("name")), int(f.pop("n_apps")), int(f.pop("n_users")), **f)


def user_weights(user: np.ndarray) -> np.ndarray:
    """Weights that sum to one and give every user the same total."""
    _, index, count = np.unique(user, return_inverse=True, return_counts=True)
    return 1.0 / count[index] / len(count)


# ---------------------------------------------------------------------------------------------- raw files

def read_lsapp(path) -> tuple[pd.DataFrame, int, int]:
    """lsapp.tsv, or the archive lsapp.tsv.gz of the authors (a gzipped tar). Only "Opened" events are used."""
    use = dict(sep="\t", dtype={"app_name": "category", "event_type": "category"},
               parse_dates=["timestamp"], keep_default_na=False)
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:gz") as tar:
            member = next(m for m in tar.getmembers() if Path(m.name).name == "lsapp.tsv")
            d = pd.read_csv(tar.extractfile(member), **use)
    else:
        d = pd.read_csv(path, **use)
    n_apps, n_users = len(d.app_name.cat.categories), int(d.user_id.max()) + 1
    records = pd.DataFrame(dict(
        user=d.user_id.to_numpy(), time=d.timestamp.to_numpy(dtype="datetime64[s]").astype("int64"),
        app=d.app_name.cat.codes.to_numpy().astype(int), session=d.session_id.to_numpy()))
    records = records[d.event_type.eq("Opened").to_numpy()].reset_index(drop=True)
    new = (records.user != records.user.shift()) | (records.session != records.session.shift())
    records["session"] = new.cumsum()
    return records, n_apps, n_users


def read_tsinghua(path) -> tuple[pd.DataFrame, int, int]:
    """App_usage_trace.txt, or the zip that contains it. Seconds with more than one app are dropped."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            member = next(n for n in z.namelist() if Path(n).name == "App_usage_trace.txt")
            with z.open(member) as f:
                d = pd.read_csv(f, sep=" ", header=None, names=["user", "stamp", "loc", "app", "bytes"])
    else:
        d = pd.read_csv(path, sep=" ", header=None, names=["user", "stamp", "loc", "app", "bytes"])
    d = d.sort_values(["user", "stamp"], kind="stable")
    q = d.groupby(["user", "stamp"], sort=False).app.agg(["first", "nunique"]).reset_index()
    q = q[q["nunique"] == 1]
    time = (pd.to_datetime(q.stamp, format="%Y%m%d%H%M%S").astype("int64") // 10**9).to_numpy()
    records = pd.DataFrame(dict(user=q.user.to_numpy(), time=time, app=q["first"].to_numpy().astype(int) - 1))
    records["session"] = sessions_by_gap(records)
    return records, 2000, 1000


def sessions_by_gap(records: pd.DataFrame, extra_break=None) -> pd.Series:
    new = (records.user != records.user.shift()) | (records.time.diff() > SESSION_GAP)
    return (new if extra_break is None else new | extra_break).cumsum()


# ---------------------------------------------------------------------------------------------- samples

@dataclass
class Log:
    """All openings of the users that are kept, user by user in time order, repeats merged."""
    name: str
    n_apps: int
    n_users: int
    user: np.ndarray
    time: np.ndarray
    app: np.ndarray
    session: np.ndarray
    stage: np.ndarray          # stage of the sample that starts here, -1 at the end of a session
    order: np.ndarray          # place in the original log (differs from the index only in altered logs)

    def take(self, index) -> "Log":
        return Log(self.name, self.n_apps, self.n_users, *(getattr(self, k)[index] for k in LOG_COLUMNS))

    def new_user(self) -> np.ndarray:
        return np.r_[True, self.user[1:] != self.user[:-1]]

    def first(self) -> np.ndarray:
        """Index of the first opening of the same user."""
        return np.maximum.accumulate(np.where(self.new_user(), np.arange(len(self.user)), 0))

    def features(self) -> np.ndarray:
        gap = np.where(self.new_user(), -1, np.diff(self.time, prepend=0))
        return event_features(self.app, gap, self.time)

    def popularity(self) -> np.ndarray:
        """Share of every app among the next apps of stage P, all users together."""
        count = np.bincount(self.app[np.flatnonzero(self.stage == 0) + 1], minlength=self.n_apps) + 1.0
        return count / count.sum()


LOG_COLUMNS = ("user", "time", "app", "session", "stage", "order")


def event_features(app, gap_seconds, time) -> np.ndarray:
    return np.stack([app + 1, np.searchsorted(GAP_EDGES, gap_seconds), time // 3600 % 24, time // 86400 % 7],
                    -1).astype(np.int16)


def build_log(name: str, records: pd.DataFrame, n_apps: int, n_users: int) -> Log:
    """records: one row per opening, user by user in time order, with columns user, time (s), app, session and,
    for a data set with a second test part, the boolean column `during` (a session must not cross its change)."""
    r = records.reset_index(drop=True)
    r = r[(r.session != r.session.shift()) | (r.app != r.app.shift())]
    user, time, app, session = (r[c].to_numpy().astype(np.int64) for c in ("user", "time", "app", "session"))
    during = r["during"].to_numpy(bool) if "during" in r else np.zeros(len(r), bool)
    query = np.flatnonzero(np.r_[session[1:] == session[:-1], False])       # the next app must follow in the session
    stage = np.full(len(r), -1, np.int8)
    for rows in np.split(query, np.flatnonzero(np.diff(user[query])) + 1):
        main = rows[~during[rows]]
        s = session[main]
        order = s[np.r_[True, s[1:] != s[:-1]]]                              # sessions of this user in time order
        if len(order) < MIN_SESSIONS:
            continue
        cuts = order[[c * len(order) // 10 for c in SPLIT]]
        stage[main] = np.searchsorted(cuts, s, side="right")
        stage[rows[during[rows]]] = STAGES.index("E")
    keep = np.isin(user, np.unique(user[stage >= 0]))
    n = int(keep.sum())
    return Log(name, n_apps, n_users, user[keep], time[keep], app[keep], session[keep], stage[keep],
               np.arange(n).astype(float))


def windows(log: Log, end: np.ndarray, history: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The `history` openings up to and including `end`: features, seconds to the newest one, session length."""
    past = end[:, None] - np.arange(history)
    known = past >= log.first()[end][:, None]
    past = np.where(known, past, 0)
    inputs = np.where(known[..., None], log.features()[past], 0).astype(np.int16)
    seconds = np.where(known, np.maximum(log.time[end][:, None] - log.time[past], 0), 0)
    same = known & (log.session[past] == log.session[end][:, None])
    return inputs, seconds, same[:, :HISTORY].sum(1)


def build_dataset(log: Log, history: int = HISTORY) -> Dataset:
    rows = np.flatnonzero(log.stage >= 0)
    inputs, seconds, length = windows(log, rows, history)
    return Dataset(log.name, log.n_apps, log.n_users, log.user[rows], log.stage[rows], log.time[rows], inputs, seconds,
                   log.app[rows + 1], length)


def load_config(name_or_path) -> dict:
    path = Path(name_or_path)
    if not path.suffix:
        path = Path(__file__).resolve().parent.parent / "configs" / f"{path.name.lower()}.json"
    return json.loads(path.read_text())
