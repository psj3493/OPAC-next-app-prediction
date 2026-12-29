"""App visits as input windows of STAP.

A visit is a run of openings of the same app, also across sessions, and gives one open and one close token. The apps of a
window get random virtual numbers in the order of their first appearance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opac.data import Log

from .model import N_NUMBERS


@dataclass
class Visits:
    user: np.ndarray
    app: np.ndarray
    opened: np.ndarray             # time of the first opening of the run
    closed: np.ndarray             # time of its last opening
    rows: np.ndarray               # visit of every row of the data set

    def __post_init__(self):
        self.users = np.unique(self.user)
        self.start = np.searchsorted(self.user, self.users)

    def end(self, rows) -> np.ndarray:
        """For every user the end (exclusive) of the visits needed to predict these rows, the last target included."""
        end, visit = self.start.copy(), self.rows[rows]
        np.maximum.at(end, np.searchsorted(self.users, self.user[visit]), visit + 2)
        return end


def make_visits(log: Log) -> Visits:
    new = log.new_user() | np.r_[True, log.app[1:] != log.app[:-1]]
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(new)] - 1
    query = np.flatnonzero(log.stage >= 0)
    visit = np.cumsum(new) - 1
    assert (last[visit[query]] == query).all()                    # every prediction follows the last opening of a run
    return Visits(log.user[first], log.app[first], log.time[first], log.time[last], visit[query])


def training_windows(v: Visits, context: int, end) -> list[tuple[int, int]]:
    """Windows of at most context / 2 visits without overlap. As in the paper, those with too many apps are left out."""
    out = []
    for a, b in zip(v.start, end):
        for s in range(a, b, context // 2):
            e = min(b, s + context // 2)
            if e - s >= 2 and len(np.unique(v.app[s:e])) <= N_NUMBERS:
                out.append((s, e))
    return out


def prediction_windows(v: Visits, context: int, end) -> list[tuple[int, int, int]]:
    """(start, end, first visit that is scored). Consecutive windows overlap by half, and a window ends early when its
    virtual numbers are used up."""
    out = []
    for a, b in zip(v.start, end):
        start = scored = a
        while scored < b:
            stop = min(b, start + context // 2)
            first = np.sort(np.unique(v.app[start:stop], return_index=True)[1])
            if len(first) > N_NUMBERS:
                stop = start + first[N_NUMBERS]
            out.append((start, stop, scored))
            scored = stop
            start = max(start + 1, stop - context // 4)
            while len(np.unique(v.app[start:stop])) > N_NUMBERS - N_NUMBERS // 10:
                start += max(1, (stop - start) // 10)
    return out


@dataclass
class Window:
    number: np.ndarray             # virtual number of every token
    action: np.ndarray             # 1 = open, 0 = close
    minutes: np.ndarray
    hour: np.ndarray
    label: np.ndarray              # number of the next app if it has been seen in the window, otherwise -100
    seen: np.ndarray               # apps seen so far
    apps: np.ndarray               # apps in the order of their first appearance
    numbers: np.ndarray            # their virtual numbers


def encode(v: Visits, start: int, end: int, rng) -> Window:
    app = v.app[start:end]
    n = len(app)
    apps, first, index = np.unique(app, return_index=True, return_inverse=True)
    rank = np.empty(len(apps), int)
    rank[np.argsort(first)] = np.arange(len(apps))
    numbers = rng.permutation(N_NUMBERS)
    place = rank[index]
    number, seen = numbers[place], np.maximum.accumulate(place) + 1
    label = np.full(n, -100)
    label[:-1] = np.where(place[1:] < seen[:-1], number[1:], -100)
    time = np.stack([v.opened[start:end], v.closed[start:end]], 1).ravel()
    return Window(np.repeat(number, 2), np.tile([1, 0], n), (time - time[0]) / 60, time % 86400 / 3600,
                  np.repeat(label, 2), np.repeat(seen, 2), apps[np.argsort(rank)], numbers[:len(apps)])
