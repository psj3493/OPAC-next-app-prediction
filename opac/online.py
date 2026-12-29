"""OPAC for one user, one moment at a time (Algorithm 1).

    state = OnlineOPAC(model, dim)                # model: a fitted pipeline.OPAC, or one loaded from a file
    for past, current, following in training_log: state.record(past, current, following)
    state.end_training()
    prob = state.predict(moment)                  # probabilities of all apps
    state.update(next_app)                        # after the next app has been opened

The probabilities equal those of the batch code in evidence.py (tests/test_opac.py). Nothing is trained here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evidence import (N_CANDIDATES, N_SIMILAR, Evidence, base_distribution, find_candidates, memory_cues,
                       without_candidates)
from .records import HabitProfile, MemoryBank


@dataclass
class Moment:
    log_backbone: np.ndarray       # (apps,) log probabilities of the frozen backbone
    hidden: np.ndarray             # (dim,) hidden state of the backbone, unit length
    previous: int                  # app opened before the current one, -1 if there is none
    current: int
    hour: int
    gap: int                       # class of the time since the last opening, see data.GAP_EDGES
    session_len: int               # openings of the running session among the last 20


class OnlineOPAC:
    def __init__(self, model, dim: int, n_apps: int):
        self.base_params, self.correction = model.base_params, model.correction
        self.n_similar = getattr(model.s, "n_similar", N_SIMILAR)
        self.n_candidates = getattr(model.s, "n_candidates", N_CANDIDATES)
        self.profile = HabitProfile(n_apps, model.s.window)
        self.bank = MemoryBank(dim)
        self.moment: Moment | None = None

    def record(self, previous: int, current: int, following: int) -> None:
        """Records of the training period: they enter the habit profile only."""
        self.profile.add(previous, current, following)

    def end_training(self) -> None:
        self.profile.end_training()

    def evidence(self, m: Moment) -> tuple[Evidence, np.ndarray]:
        profile, bank = self.profile, self.bank
        log_backbone = m.log_backbone[None]
        log_count, switch = profile.log_count()[None], profile.switch_model(m.current)[None]
        base = base_distribution(log_backbone, log_count, switch, self.base_params)

        found, sim = bank.search(m.hidden, m.current, self.n_similar)
        k, n = self.n_similar, len(found)
        label, similarity, valid = np.zeros((1, k), np.int64), np.zeros((1, k)), np.zeros((1, k), bool)
        label[0, :n], similarity[0, :n], valid[0, :n] = bank.next_app[found], sim, True
        details = np.zeros((3, 1, k))
        details[0, 0, :n] = bank.prob[found]
        details[1, 0, :n] = bank.current[found] == m.current
        details[2, 0, :n] = bank.hour[found] // 4 == m.hour // 4

        ids, ok = find_candidates(base, np.array([m.current]), label, valid, self.n_candidates)
        apps = ids[0]
        memory, vote = memory_cues(ids, label, similarity, valid, details)
        triple, triple_sum = profile.triple_counts(m.previous, m.current, apps)
        unused = np.zeros(1)
        return Evidence(
            user=unused, target=unused, ids=ids, ok=ok, base=np.maximum(base[:, apps].astype(float), 1e-12),
            backbone=log_backbone[:, apps], switch=switch[:, apps], log_count=log_count[:, apps],
            recency=profile.recency(apps)[None], triple=triple[None], triple_sum=np.array([triple_sum]),
            memory=memory, vote=vote, top_prob=base.max(1),
            entropy=-(base * np.log(base.clip(1e-30))).sum(1), session_len=np.array([m.session_len]),
            gap=np.array([float(m.gap)]), rest_target=unused, rest_rank=unused, rest_square=unused,
            rest_top=unused), base

    def predict(self, moment: Moment) -> np.ndarray:
        """Steps 1-3 of Algorithm 1; Eq. (14) divides the remaining probability among the other apps."""
        self.moment = moment
        e, base = self.evidence(moment)
        p = self.correction.predict(e)[0]
        out = without_candidates(base, e.ids, e.ok)[0] * p[-1]
        used = e.ok[0]
        out[e.ids[0][used]] = p[:-1][used]
        return out

    def update(self, next_app: int) -> None:
        """Online update, Eq. (15): count and store."""
        m = self.moment
        self.profile.add(m.previous, m.current, next_app)
        self.bank.add(m.hidden, next_app, np.exp(m.log_backbone[next_app]), m.current, m.hour)
        self.moment = None
