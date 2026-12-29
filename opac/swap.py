"""Records of other users in place of the user's own (Section 4.3.3, Appendix C.3).

Only the records that feed OPAC are exchanged. The backbone, its input and the predicted moments stay the user's own. At
the k-th moment after the training period, another user supplies as many records as the user has: the last ones of that
user's training period and the first k - 1 later ones, which also fill the memory bank."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .records import HabitProfile

SIMILAR, RANDOM, MIXED, OLDER = ("records of the most similar user", "records of a random user", "records of many users",
                                 "own records without the last 20")
KINDS = (OLDER, SIMILAR, RANDOM, MIXED)
SKIP = 20                  # length of the longest input of the backbones
LEAST_DONORS = 5


@dataclass
class Records:
    training: dict[int, np.ndarray]      # user -> rows of the data set that stand for the records of the training period
    later: dict[int, np.ndarray]         # user -> rows that stand for the later records, in order
    skip: int = 0                        # the most recent openings that are left out

    def replay(self, data: Dataset, rows, window=None):
        """Like evidence.replay, with these records."""
        wanted = np.full(len(data.user), -1)
        wanted[rows] = np.arange(len(rows))
        previous, current, following = data.previous, data.current, data.next_app
        for user, user_rows in data.user_slices().items():
            own_later = user_rows[data.stage[user_rows] > 0]
            if not (wanted[own_later] >= 0).any():
                continue
            source = np.r_[self.training[user], self.later[user]].astype(int)
            before = list(zip(previous[source].tolist(), current[source].tolist(), following[source].tolist()))
            n_training = len(self.training[user])
            profile, seen, end = HabitProfile(data.n_apps, window), 0, max(n_training - self.skip, 0)
            for moment, i in enumerate(own_later.tolist(), n_training):
                if wanted[i] < 0:
                    continue
                limit = min(max(moment - self.skip, 0), len(before))
                while seen < limit:
                    profile.add(*before[seen])
                    seen += 1
                    if seen == end:
                        profile.end_training()
                profile.behind = min(moment, len(before)) - limit
                yield int(wanted[i]), i, profile


class Donors:
    """Chooses whose records each user gets, from the numbers of records and the training period only."""

    def __init__(self, data: Dataset):
        self.data = data
        slices = data.user_slices()
        self.training = {u: r[data.stage[r] == 0] for u, r in slices.items()}
        self.later = {u: r[data.stage[r] > 0] for u, r in slices.items()}
        self.users = np.array(sorted(slices))
        self.n_training, self.n_later = np.zeros(data.n_users, int), np.zeros(data.n_users, int)
        for u in slices:
            self.n_training[u], self.n_later[u] = len(self.training[u]), len(self.later[u])
        count = np.zeros((data.n_users, data.n_apps))
        rows = data.rows("P")
        np.add.at(count, (data.user[rows], data.next_app[rows]), 1)
        self.share = count / count.sum(1, keepdims=True).clip(1)
        self.possible, self.enough = {}, np.zeros(data.n_users, bool)
        for u in self.users:
            others = self.users[self.users != u]
            p, h = self.n_training, self.n_later
            able = others[(p[others] >= p[u]) & (h[others] >= h[u])]
            self.enough[u] = len(able) >= LEAST_DONORS             # the other users are left out of all results
            if not self.enough[u]:
                part = np.minimum(p[others] / max(p[u], 1), h[others] / h[u])
                able = others[np.argsort(-part, kind="stable")[:LEAST_DONORS]]
            self.possible[u] = able

    def overlap(self, user, others) -> np.ndarray:
        """Eq. (C.5)."""
        return np.minimum(self.share[others], self.share[user]).sum(1)

    def most_similar(self, user) -> int:
        """Largest overlap of the shares of app use, among users with at most twice as many records."""
        able, total = self.possible[user], self.n_training + self.n_later
        near = able[total[able] <= 2 * total[user]]
        if len(near) < LEAST_DONORS:
            near = able[np.argsort(abs(total[able] - total[user]), kind="stable")[:LEAST_DONORS]]
        return int(near[np.argmax(self.overlap(user, near))])

    def of(self, user, donor) -> tuple[np.ndarray, np.ndarray]:
        n = self.n_training[user]
        return self.training[donor][-n:] if n else np.zeros(0, int), self.later[donor][:self.n_later[user]]

    def mixture(self, user, rng) -> tuple[np.ndarray, np.ndarray]:
        """Every record comes from a random other user, the k-th later one from that user's k-th later record."""
        others = self.users[self.users != user]
        trained = others[self.n_training[others] > 0]
        first = [rng.choice(self.training[d]) for d in rng.choice(trained, self.n_training[user])]
        by_length = others[np.argsort(self.n_later[others], kind="stable")]
        start = np.searchsorted(self.n_later[by_length], np.arange(self.n_later[user]), side="right")
        later = [self.later[by_length[rng.integers(s, len(by_length))]][k] for k, s in enumerate(start)
                 if s < len(by_length)]
        return np.array(first, int), np.array(later, int)

    def records(self, kind: str, seed: int = 1) -> Records:
        if kind == OLDER:
            return Records(self.training, self.later, SKIP)
        if kind == SIMILAR:
            pairs = {u: self.of(u, self.most_similar(u)) for u in self.users}
        elif kind == RANDOM:
            rng = np.random.default_rng(1000 + seed)
            pairs = {u: self.of(u, int(rng.choice(self.possible[u]))) for u in self.users}
        else:
            rng = np.random.default_rng(2000 + seed)
            pairs = {u: self.mixture(u, rng) for u in self.users}
        return Records({u: p for u, (p, _) in pairs.items()}, {u: h for u, (_, h) in pairs.items()})


def swapped(model, kind: str, donors: Donors, seed: int = 1, refit=True):
    """An OPAC like `model` with other records; refit=False keeps the weights that were fitted on own records."""
    from .pipeline import OPAC
    cache = {k: v for k, v in model.cache.items() if k[0] == "log_probs"}             # the backbone does not change
    other = OPAC(model.data, model.backbone, model.s, cache, donors.records(kind, seed))
    if refit:
        return other.fit("C")
    other.base_params, other.correction = model.base_params, model.correction
    return other
