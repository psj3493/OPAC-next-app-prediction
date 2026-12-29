"""Personal evidence for many samples at once (Sections 3.2 and 3.3).

The functions replay the log of every user in time order, so each row only sees records made before it.
`online.py` computes the same numbers one moment at a time; the tests compare the two.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from .data import Dataset
from .records import HabitProfile

CHUNK = 2048
N_CANDIDATES = 20
N_SIMILAR = 20
TEMPERATURES = (0.03, 0.1)     # eta, Eq. (9)
MIX_SHARES = (0.1, 0.3)        # rho, Eq. (10)


def chunks(n: int, size: int = CHUNK):
    return [slice(a, min(n, a + size)) for a in range(0, n, size)]


# -------------------------------------------------------------------------------- Online Personal Habit Profile

def replay(data: Dataset, rows: np.ndarray, window: int | None = None, updating: bool = True, records=None):
    """Yield (position in rows, row, profile) with the records available at each row.

    updating=False gives the ablation "w/o Online update": the records stop at the start of the row's stage.
    records: a swap.Records object if the records do not come from the user.
    """
    if records is not None:
        yield from records.replay(data, rows, window)
        return
    wanted = np.full(len(data.user), -1)
    wanted[rows] = np.arange(len(rows))
    previous, current, following = data.previous.tolist(), data.current.tolist(), data.next_app.tolist()
    for user_rows in data.user_slices().values():
        if not (wanted[user_rows] >= 0).any():
            continue
        profile = HabitProfile(data.n_apps, window)
        stage = data.stage[user_rows]
        start = np.searchsorted(stage, stage, side="left")          # first row of the same stage
        seen, training = 0, int((stage == 0).sum())
        for j, i in enumerate(user_rows.tolist()):
            if wanted[i] < 0:
                continue
            limit = j if updating else int(start[j])
            while seen < limit:
                k = int(user_rows[seen])
                if data.is_record[k]:
                    profile.add(previous[k], current[k], following[k])
                seen += 1
                if seen == training:
                    profile.end_training()
            yield int(wanted[i]), i, profile


def habit_statistics(data: Dataset, rows, window=None, updating=True, records=None) -> tuple[np.ndarray, np.ndarray]:
    """log(n + 0.25) and the switch model r for all apps, (len(rows), apps) each. Half precision saves memory."""
    log_count = np.empty((len(rows), data.n_apps), np.float16)
    switch = np.empty((len(rows), data.n_apps), np.float16)
    current = data.current
    for p, i, profile in replay(data, rows, window, updating, records):
        log_count[p] = profile.log_count()
        switch[p] = profile.switch_model(int(current[i]))
    return log_count, switch


# ---------------------------------------------------------------------------------------- Contextual Memory Bank

@dataclass
class Similar:
    """The most similar past moments of each row, best first."""
    row: np.ndarray            # (n, k) rows of the data set
    similarity: np.ndarray     # (n, k)
    valid: np.ndarray          # (n, k)

    def first(self, k: int) -> "Similar":
        return Similar(self.row[:, :k], self.similarity[:, :k], self.valid[:, :k])


def _empty_similar(n, k):
    return Similar(np.zeros((n, k), int), np.zeros((n, k)), np.zeros((n, k), bool))


def retrieve(data: Dataset, hidden: np.ndarray, rows: np.ndarray, k: int = N_SIMILAR, updating=True,
             records=None) -> Similar:
    """Eq. (8). hidden: unit-length states of all rows of the data set. The bank starts after stage P."""
    out = _empty_similar(len(rows), k)
    current, following = data.current, data.next_app
    for user, user_rows in data.user_slices().items():
        later = user_rows[data.stage[user_rows] > 0]
        if records is None:
            bank = later[data.is_record[later]]
        else:
            bank = records.later[user]
        where = np.flatnonzero((rows >= user_rows[0]) & (rows <= user_rows[-1]))
        for part in np.array_split(where, max(1, -(-len(where) // 128))):
            if not len(part):
                continue
            q = rows[part]
            if records is None:
                memory = bank[bank < q.max()]
            else:                                              # as many moments as the user has had so far
                available = q - later[0] - records.skip
                memory = bank[:max(available.max(), 0)]
            if not len(memory):
                continue
            allowed = following[memory][None] != current[q][:, None]
            if records is not None:
                allowed &= np.arange(len(memory))[None] < available[:, None]
            elif updating:
                allowed &= memory[None] < q[:, None]
            else:
                allowed &= data.stage[memory][None] < data.stage[q][:, None]
            sim = np.where(allowed, hidden[q] @ hidden[memory].T, -np.inf)
            m = min(k, len(memory))
            top = np.argsort(-sim, 1, kind="stable")[:, :m]
            value = np.take_along_axis(sim, top, 1)
            valid = np.isfinite(value)
            out.row[part, :m], out.valid[part, :m] = memory[top], valid
            out.similarity[part, :m] = np.where(valid, value, 0)
    return out


def retrieve_latest(data: Dataset, rows: np.ndarray, k: int = N_SIMILAR) -> Similar:
    """For the ablation without a neural backbone: the latest moments with the same current app (similarity 1),
    filled up with the latest other moments (similarity 0)."""
    out = _empty_similar(len(rows), k)
    current, following = data.current, data.next_app
    where = np.full(len(data.user), -1)
    where[rows] = np.arange(len(rows))
    for user_rows in data.user_slices().values():
        bank = user_rows[data.stage[user_rows] > 0]
        cur, nxt = current[bank], following[bank]
        for t in np.flatnonzero(where[bank] >= 0):
            allowed = nxt[:t] != cur[t]
            same = np.flatnonzero(allowed & (cur[:t] == cur[t]))[::-1][:k]
            rest = np.flatnonzero(allowed & (cur[:t] != cur[t]))[::-1][:k - len(same)]
            j, p = np.r_[same, rest], where[bank[t]]
            out.row[p, :len(j)], out.valid[p, :len(j)] = bank[j], True
            out.similarity[p, :len(same)] = 1
    return out


# ------------------------------------------------------------------------------------------ candidates and cues

@dataclass
class Evidence:
    """Everything the last stage needs. n rows, W places for candidates."""
    user: np.ndarray
    target: np.ndarray
    ids: np.ndarray            # (n, W) candidate apps, Eq. (11)
    ok: np.ndarray             # (n, W) place is used
    base: np.ndarray           # (n, W) personalised base probability, Eq. (4)
    backbone: np.ndarray       # (n, W) log probability of the backbone
    switch: np.ndarray         # (n, W) r
    log_count: np.ndarray      # (n, W) log(n + 0.25)
    recency: np.ndarray        # (n, W) l, Eq. (5)
    triple: np.ndarray         # (n, W) k
    triple_sum: np.ndarray     # (n,)
    memory: np.ndarray         # (n, W, 10) u, Eq. (10)
    vote: np.ndarray           # (n, W, len(TEMPERATURES)) p_mem, Eq. (9)
    top_prob: np.ndarray       # (n,) highest base probability
    entropy: np.ndarray        # (n,) entropy of the base distribution
    session_len: np.ndarray
    gap: np.ndarray
    # base distribution of the apps that are not candidates, scaled to sum to one: enough for exact metrics
    rest_target: np.ndarray    # (n,) probability of the target among them
    rest_rank: np.ndarray      # (n,) number of them above the target
    rest_square: np.ndarray    # (n,) sum of squares
    rest_top: np.ndarray       # (n, 10) highest ones

    @property
    def rest(self) -> np.ndarray:
        """Base probability of all apps that are not candidates."""
        return np.maximum(1 - (self.base * self.ok).sum(1), 1e-9)

    @property
    def choice(self) -> np.ndarray:
        """Place of the target; W = it is not a candidate."""
        hit = (self.ids == self.target[:, None]) & self.ok
        return np.where(hit.any(1), hit.argmax(1), self.ids.shape[1])

    def take(self, index) -> "Evidence":
        return Evidence(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


def base_distribution(log_backbone, log_count, switch, params) -> np.ndarray:
    """Eqs. (2) and (4) for a block of rows; params = (gamma1, gamma2, alpha)."""
    g1, g2, alpha = params
    z = g1 * log_backbone.astype(np.float64) + g2 * log_count.astype(np.float64)
    q = np.exp(z - z.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return ((1 - alpha) * q + alpha * switch.astype(np.float64)).astype(np.float32)


def find_candidates(base, current, label, valid, n_candidates) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (11): the most probable apps first, then further apps opened at the similar moments.

    label, valid: (m, k) next apps of the similar moments. Returns ids and used places, (m, n_candidates + k)."""
    m, k = label.shape
    r = np.arange(m)
    allowed = base.copy()
    allowed[r, current] = -1
    top = np.argpartition(-allowed, n_candidates, axis=1)[:, :n_candidates]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(allowed, top, 1), 1), 1)
    earlier = np.tri(k, k, -1, dtype=bool)
    repeated = ((label[:, :, None] == label[:, None]) & valid[:, None] & earlier).any(2)
    new = valid & ~repeated & ~(label[:, :, None] == top[:, None]).any(2)
    return (np.concatenate([top, np.where(new, label, 0)], 1),
            np.concatenate([np.ones((m, n_candidates), bool), new], 1))


def without_candidates(base, ids, ok) -> np.ndarray:
    """Base distribution of the apps that are not candidates, scaled to sum to one."""
    m, W = ids.shape
    rest = base.astype(float)
    rest[np.repeat(np.arange(m), W).reshape(m, W)[ok], ids[ok]] = 0
    return rest / rest.sum(1, keepdims=True).clip(1e-30)


def memory_cues(ids, label, similarity, valid, details) -> tuple[np.ndarray, np.ndarray]:
    """The ten cues u(v) of Eq. (10) and the votes of Eq. (9) for every candidate.

    details: for every similar moment the backbone probability of its next app, whether the current app was the
    same, and whether it fell into the same 4-h part of the day; each (m, k)."""
    supports = (label[:, :, None] == ids[:, None]) & valid[:, :, None]
    count = supports.sum(1)
    some = count > 0
    mean = lambda v: np.einsum("nm,nmc->nc", v, supports) / np.maximum(count, 1)
    available = valid.sum(1)[:, None]
    u = np.stack([
        some,                                                                         # v opened at a similar moment
        np.log1p(count), count / np.maximum(available, 1),                            # number and share of them
        np.where(some, np.where(supports, similarity[:, :, None], -1).max(1), 0),     # highest similarity
        mean(similarity),                                                             # mean similarity
        *[mean(d) for d in details],
        np.where(some, np.log1p(supports.argmax(1)), 0),                              # rank of the most similar one
        np.log1p(available) * some,                                                   # similar moments available
    ], -1)
    votes = []
    for temperature in TEMPERATURES:
        e = np.where(valid, similarity / temperature, -np.inf)
        e = np.where(valid, np.exp(e - np.where(valid.any(1), e.max(1), 0)[:, None]), 0)
        e /= np.maximum(e.sum(1, keepdims=True), 1e-12)
        votes.append(np.einsum("nm,nmc->nc", e, supports))
    return u, np.stack(votes, -1)


def build_evidence(data: Dataset, rows, log_backbone, hit_prob, statistics, params, similar: Similar,
                   n_candidates=N_CANDIDATES, use_votes=True, window=None, updating=True, records=None) -> Evidence:
    """log_backbone: (len(rows), apps) log probabilities of the backbone, sliceable by block.
    hit_prob: probability that the backbone gave to the app opened next, for every row of the data set."""
    log_count, switch = statistics
    n, k = len(rows), similar.row.shape[1]
    W = n_candidates + k
    current, target = data.current, data.next_app[rows]
    label = data.next_app[similar.row]
    f32 = np.float32
    e = Evidence(
        user=data.user[rows], target=target, ids=np.zeros((n, W), np.int64), ok=np.zeros((n, W), bool),
        base=np.zeros((n, W)), backbone=np.zeros((n, W), f32), switch=np.zeros((n, W), f32),
        log_count=np.zeros((n, W), f32), recency=np.zeros((n, W), f32), triple=np.zeros((n, W), f32),
        triple_sum=np.zeros(n, f32), memory=np.zeros((n, W, 10), f32),
        vote=np.zeros((n, W, len(TEMPERATURES)), f32), top_prob=np.zeros(n), entropy=np.zeros(n),
        session_len=data.session_len[rows], gap=data.inputs[rows, 0, 1].astype(float),
        rest_target=np.zeros(n), rest_rank=np.zeros(n, int), rest_square=np.zeros(n), rest_top=np.zeros((n, 10)))

    hour = data.inputs[:, 0, 2]
    J = similar.row
    for z in chunks(n):
        lb, lc, sw = np.asarray(log_backbone[z]), log_count[z], switch[z]
        base = base_distribution(lb, lc, sw, params)
        q, y, r = rows[z], target[z], np.arange(len(base))
        valid = similar.valid[z] if use_votes else np.zeros_like(similar.valid[z])
        e.ids[z], e.ok[z] = ids, ok = find_candidates(base, current[q], label[z], valid, n_candidates)

        pick = lambda v: np.take_along_axis(v, ids, 1)
        e.base[z] = np.maximum(pick(base).astype(float), 1e-12)
        e.backbone[z], e.switch[z], e.log_count[z] = pick(lb), pick(sw), pick(lc)
        e.top_prob[z] = base.max(1)
        e.entropy[z] = -(base * np.log(base.clip(1e-30))).sum(1)

        others = without_candidates(base, ids, ok)
        p = others[r, y]
        e.rest_target[z], e.rest_rank[z] = p, (others > p[:, None]).sum(1)
        e.rest_square[z] = (others * others).sum(1)
        ten = min(10, others.shape[1])
        e.rest_top[z, :ten] = -np.sort(-np.partition(others, -ten, axis=1)[:, -ten:], 1)

        details = (hit_prob[J[z]], (current[J[z]] == current[q][:, None]).astype(float),
                   (hour[J[z]] // 4 == hour[q][:, None] // 4).astype(float))
        e.memory[z], e.vote[z] = memory_cues(ids, label[z], similar.similarity[z], similar.valid[z], details)

    previous = data.previous
    for p, i, profile in replay(data, rows, window, updating, records):
        e.recency[p] = profile.recency(e.ids[p])
        e.triple[p], e.triple_sum[p] = profile.triple_counts(int(previous[i]), int(current[i]), e.ids[p])
    return e
