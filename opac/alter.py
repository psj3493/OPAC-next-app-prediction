"""Altered personal records (robustness experiments) and users without records.

Only the records change: false apps are added, records are lost, or neighbours change places. The moments to
predict, with their true current app, time and next app, stay as they are in the original log.
"""
from __future__ import annotations

import numpy as np

from .data import HISTORY, LOG_COLUMNS, STAGES, Dataset, Log, event_features, windows

KINDS = ("clean", "noise", "missing", "zero", "swap")


def alter(log: Log, kind: str, rate: float = 0.0, seed: int = 0, popularity=None) -> Log:
    """noise    with probability `rate` a false app, drawn by popularity, is put between two neighbouring records
    missing  every record is lost with probability `rate`
    swap     the records of a session are paired up; the two apps of a pair change places with probability `rate`
    zero     all records before stage D are dropped"""
    rng = np.random.default_rng([seed, KINDS.index(kind), int(round(1000 * rate))])
    n = len(log.user)
    inside = np.r_[log.session[1:] == log.session[:-1], False]           # the next record is in the same session
    if kind == "clean":
        return log
    if kind == "noise":
        at = np.flatnonzero(inside & (rng.random(n) < rate))
        app = rng.choice(len(popularity), len(at), p=popularity)
        while (bad := (app == log.app[at]) | (app == log.app[at + 1])).any():
            app[bad] = rng.choice(len(popularity), bad.sum(), p=popularity)
        time = log.time[at] + (rng.random(len(at)) * (log.time[at + 1] - log.time[at])).astype(np.int64)
        new = dict(user=log.user[at], time=time, app=app, session=log.session[at], stage=log.stage[at], order=at + .5)
        columns = {k: np.concatenate([getattr(log, k), new[k]]) for k in LOG_COLUMNS}
        return Log(log.name, log.n_apps, log.n_users, **columns).take(np.argsort(columns["order"], kind="stable"))
    out = log
    if kind == "swap":
        start = np.r_[True, log.session[1:] != log.session[:-1]]
        first = np.maximum.accumulate(np.where(start, np.arange(n), 0))
        phase = rng.integers(0, 2, n)[first]
        at = np.flatnonzero(((np.arange(n) - first + phase) % 2 == 0) & inside)
        at = at[rng.random(len(at)) < rate]
        app = log.app.copy()
        app[at], app[at + 1] = log.app[at + 1], log.app[at]
        out = log.take(slice(None))
        out.app = app
    elif kind == "missing":
        out = log.take(rng.random(n) >= rate)
    elif kind == "zero":
        # a session end has no stage of its own and takes that of the record before it
        last = np.maximum.accumulate(np.where((log.stage >= 0) | log.new_user(), np.arange(n), 0))
        out = log.take(log.stage[last] >= STAGES.index("D"))
    return out.take(np.r_[True, (out.session[1:] != out.session[:-1]) | (out.app[1:] != out.app[:-1])])


def with_records(log: Log, records: Log, stages: str = "D", history: int = HISTORY) -> Dataset:
    """Data set whose personal records and inputs come from `records` and whose queries come from `log`.

    Records and queries are separate rows in the order in which they become visible. A query never sees an app
    that was opened after it; a record at its own position counts only if it holds the true current app."""
    pair = np.flatnonzero(np.r_[records.session[1:] == records.session[:-1], False])     # record followed by another
    r_in, r_sec, r_len = windows(records, pair, history)

    q = np.flatnonzero(np.isin(log.stage, [STAGES.index(s) for s in stages]))
    before = np.searchsorted(records.order, q)                           # records made before the query
    first = np.searchsorted(records.user, log.user[q])                   # first record of the same user
    own = np.zeros(len(q), bool)
    k = before < len(records.order)
    own[k] = (records.order[before[k]] == q[k]) & (records.app[before[k]] == log.app[q[k]])
    visible = np.searchsorted(pair + 1, before + own)
    visible = np.maximum(visible, np.searchsorted(records.user[pair], log.user[q]))

    past = before[:, None] - 1 - np.arange(history - 1)
    known = past >= first[:, None]
    past = np.where(known, past, 0)
    q_in, q_sec = np.zeros((len(q), history, 4), np.int16), np.zeros((len(q), history), np.int64)
    q_in[:, 1:] = np.where(known[..., None], records.features()[past], 0)
    q_sec[:, 1:] = np.where(known, np.maximum(log.time[q][:, None] - records.time[past], 0), 0)
    gap = np.where(before > first, log.time[q] - records.time[np.maximum(before - 1, 0)], -1)
    q_in[:, 0] = event_features(log.app[q], gap, log.time[q])
    q_len = 1 + (known & (records.session[past] == log.session[q][:, None]))[:, :HISTORY - 1].sum(1)

    user = np.concatenate([records.user[pair], log.user[q]])
    order = np.lexsort((np.concatenate([np.arange(len(pair)), visible - .5]), user))
    join = lambda a, b: np.concatenate([a, b])[order]
    query = join(np.zeros(len(pair), bool), np.ones(len(q), bool))
    return Dataset(log.name, log.n_apps, log.n_users, user[order], join(records.stage[pair], log.stage[q]),
                   join(records.time[pair], log.time[q]), join(r_in, q_in), join(r_sec, q_sec),
                   join(records.app[pair + 1], log.app[q + 1]), join(r_len, q_len), ~query, query)


def only_users(data: Dataset, keep: np.ndarray) -> Dataset:
    """The rows of the users marked True in `keep`."""
    m = keep[data.user]
    f = {k: v[m] if isinstance(v, np.ndarray) else v for k, v in data.__dict__.items()}
    return Dataset(**f)
