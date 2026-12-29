"""Simple rules: most recently used app (MRU), most frequently used app (MFU) and a personal 3-gram."""
from __future__ import annotations

import numpy as np

from opac.data import Dataset
from opac.metrics import score

BACKOFF_GRID = (.03, .1, .3, 1, 3, 10)


def mru(data: Dataset, rows) -> np.ndarray:
    """Hit@1 only: a result array with rank 1 for a hit and 99 for a miss."""
    out = np.full((len(rows), 4), np.nan)
    wanted = {int(r): i for i, r in enumerate(rows)}
    current, following = data.current.tolist(), data.next_app.tolist()
    for user_rows in data.user_slices().values():
        last: dict[int, float] = {}
        for t, i in enumerate(user_rows.tolist()):
            if i in wanted:
                others = [(when, app) for app, when in last.items() if app != current[i]]
                hit = bool(others) and max(others)[1] == following[i]
                out[wanted[i], 0] = 1 if hit else 99
            if data.is_record[i]:
                last[current[i]], last[following[i]] = t, t + .5
    return out


def popularity(data: Dataset) -> np.ndarray:
    count = np.bincount(data.next_app[(data.stage == 0) & data.is_record], minlength=data.n_apps) + 1.0
    return count / count.sum()


def ngram(data: Dataset, rows, weights=(1, 1, 1), order=3, overall=None) -> np.ndarray:
    """Personal n-gram. The counts after the last two apps fall back on those after the last app, these on the
    personal frequencies, and these on the popularity over all users. order=1 is MFU, order=3 the 3-gram."""
    overall = popularity(data) if overall is None else overall
    K = data.n_apps
    w0, w1, w2 = weights
    out = np.empty((len(rows), 4))
    wanted = {int(r): i for i, r in enumerate(rows)}
    previous, current, following = data.previous.tolist(), data.current.tolist(), data.next_app.tolist()
    for user_rows in data.user_slices().values():
        n0, n1, n2 = np.zeros(K), {}, {}
        for i in user_rows.tolist():
            a, b, c = previous[i], current[i], following[i]
            if i in wanted:
                p = n0 + w0 * K * overall / 10
                p[b] = 0
                p = p / p.sum()
                if order > 1:
                    row = n1.get(b)
                    p = w1 * p + (0 if row is None else row)
                    p = p / p.sum()
                if order > 2:
                    p = w2 * p
                    for app, count in n2.get((a, b), {}).items():
                        p[app] += count
                    p = p / p.sum()
                out[wanted[i]] = score(p[None], np.array([c]))[0]
            if data.is_record[i]:
                n0[c] += 1
                n1.setdefault(b, np.zeros(K))[c] += 1
                after = n2.setdefault((a, b), {})
                after[c] = after.get(c, 0) + 1
    return out


def tune_ngram(data: Dataset, stage="C", order=3, overall=None) -> tuple[float, ...]:
    """Back-off weights by the user-mean log loss, one at a time, two rounds."""
    rows = data.rows(stage)
    w = data.weights(rows)
    best = [1, 1, 1]
    for _ in range(2):
        for d in range(order):
            tried = {g: w @ ngram(data, rows, best[:d] + [g] + best[d + 1:], order, overall)[:, 2]
                     for g in BACKOFF_GRID}
            best[d] = min(tried, key=tried.get)
    return tuple(best)
