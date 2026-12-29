"""The two personal record keepers of OPAC. Both only count and store; nothing in them is trained.

HabitProfile  Online Personal Habit Profile (Section 3.2.1)
MemoryBank    Contextual Memory Bank (Section 3.2.2)
"""
from __future__ import annotations

from collections import deque

import numpy as np

COUNT_OFFSET = 0.25      # keeps apps without records above zero, Eq. (2)
SHARE_WEIGHT = 2.0       # beta, weight of the overall share in the switch model, Eq. (3)
TRAINING_SHARE = 0.1     # part of the overall share that comes from the training period
NEVER = -5000.0          # position of apps that have never been open


class HabitProfile:
    """Records of one user: openings n(v), switches m(v), sequences of three k(v), last position tau(v).

    window: number of latest switches used by the switch model, None = all recorded switches (paper).
    """

    def __init__(self, n_apps: int, window: int | None = None):
        self.n_apps = n_apps
        self.t = 0                                         # number of recorded openings
        self.behind = 0                                    # openings since the last record (only in swap.py)
        self.count = np.zeros(n_apps)
        self.training_share = np.zeros(n_apps)
        self.position = np.full(n_apps, NEVER)
        self.triple: dict[tuple[int, int], dict[int, int]] = {}
        self.window = window
        self.switch: dict[int, dict[int, int]] = {}        # current app -> next app -> switches in the window
        self.window_count = self.count if window is None else np.zeros(n_apps)
        self.recent: deque = deque()

    def add(self, previous: int, current: int, following: int) -> None:
        """Record that `following` was opened after `previous`, `current`."""
        self.count[following] += 1
        row = self.switch.setdefault(current, {})
        row[following] = row.get(following, 0) + 1
        if self.window is not None:
            self.window_count[following] += 1
            self.recent.append((current, following))
            if len(self.recent) > self.window:
                c, y = self.recent.popleft()
                self.window_count[y] -= 1
                self.switch[c][y] -= 1
        self.position[current] = self.t + 0.5
        self.position[following] = self.t + 1
        self.t += 1
        after = self.triple.setdefault((previous, current), {})
        after[following] = after.get(following, 0) + 1

    def end_training(self) -> None:
        """Fix the shares of the training period; call once after the records of stage P."""
        self.training_share = self.count / max(self.count.sum(), 1)

    def log_count(self) -> np.ndarray:
        return np.log(self.count + COUNT_OFFSET)

    def switch_model(self, current: int) -> np.ndarray:
        """r(v), Eq. (3)."""
        seen = self.t if self.window is None else len(self.recent)
        share = TRAINING_SHARE * self.training_share
        if seen:
            share = share + (1 - TRAINING_SHARE) * self.window_count / seen
        share = np.array(share)
        share[current] = 0
        total = share.sum()
        share = share / total if total > 0 else np.full(self.n_apps, 1 / self.n_apps)
        row = np.zeros(self.n_apps)
        after = self.switch.get(current)
        if after:
            row[list(after)] = list(after.values())
        row[current] = 0
        return (row + SHARE_WEIGHT * share) / (row.sum() + SHARE_WEIGHT)

    def recency(self, apps: np.ndarray) -> np.ndarray:
        """l(v), Eq. (5)."""
        return np.log1p(self.t + self.behind - self.position[apps])

    def triple_counts(self, previous: int, current: int, apps: np.ndarray) -> tuple[np.ndarray, float]:
        """k(v) of the given apps and the sum of k over all apps."""
        after = self.triple.get((previous, current))
        if not after:
            return np.zeros(len(apps)), 0.0
        return np.array([after.get(a, 0) for a in apps.tolist()], float), float(sum(after.values()))


class MemoryBank:
    """Past moments of one user: hidden state, next app, its backbone probability, current app and hour, Eq. (7)."""

    def __init__(self, dim: int):
        self.n = 0
        self.hidden = np.zeros((64, dim), np.float32)
        self.next_app = np.zeros(64, np.int64)
        self.prob = np.zeros(64)
        self.current = np.zeros(64, np.int64)
        self.hour = np.zeros(64, np.int64)

    def add(self, hidden, next_app, prob, current, hour) -> None:
        if self.n == len(self.next_app):
            for k in ("hidden", "next_app", "prob", "current", "hour"):
                v = getattr(self, k)
                setattr(self, k, np.concatenate([v, np.zeros_like(v)]))
        i = self.n
        self.hidden[i], self.next_app[i], self.prob[i], self.current[i], self.hour[i] = (
            hidden, next_app, prob, current, hour)
        self.n += 1

    def search(self, hidden, current: int, k: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Positions and similarities of the k most similar moments whose next app is not the current app, Eq. (8)."""
        usable = np.flatnonzero(self.next_app[:self.n] != current)
        sim = self.hidden[usable] @ hidden
        top = np.argsort(-sim, kind="stable")[:k]
        return usable[top], sim[top].astype(float)
