"""Log-based evaluation of alert timing (Table 7, Appendix D.4). No alert is sent and nothing is trained.

    python soi/alerts.py --data SOI --categories categories.csv [--alerts 9] [--gap 1800]

A candidate moment is the opening of an app that is not a target app (social networking, video, game). A method gives
the probability that the next app is a target app. An alert is placed if it reaches a threshold and the last alert was
at least `gap` seconds ago. The threshold is set per user and day from the previous days only, so that about `alerts`
alerts a day result. An alert is correct if the next app opened is a target app."""
from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from common import arguments, load_backbone, load_data, load_log, settings     # noqa: E402
from opac.data import SESSION_GAP                                              # noqa: E402
from opac.evidence import base_distribution, chunks                            # noqa: E402
from opac.pipeline import OPAC                                                 # noqa: E402
from opac.stats import bootstrap_weights, holm                                 # noqa: E402

TARGETS = ("SNS/community", "video", "game")
DAY, HOUR = 86400, 3600
FIRST_TEST_DAY, FIRST_DAY, LAST_DAY = 13, 14, 34      # counted from 0; evaluated are study days 15 to 35
MODELS = ("OPAC", "w/o online update", "kNN-LM with personal records", "Backbone")
RULES = ("last other app was a target app", "most recent use of a target app", "target apps after the current app",
         "target apps at this hour", "random moments")
SCHEDULES = ("fixed times", "first moment in each 2-h window")
TEMPERATURES, SHARES = (.01, .03, .1, .3, 1.), tuple(np.arange(.05, 1, .05).round(2))


# ------------------------------------------------------------------------------------------- scores of the moments

def knn_with_records(model: OPAC, stage, target, chosen=None):
    """Personalised base probability of OPAC mixed with the votes of the similar moments; settings chosen on C."""
    data, rows = model.data, model.data.rows(stage)
    near, (lc, sw), lb = model.similar(stage), model.statistics(stage), model.log_backbone(stage)
    label = data.next_app[near.row]

    def votes(t):
        e = np.where(near.valid, np.exp((near.similarity - 1) / t), 0)
        return e / e.sum(1, keepdims=True).clip(1e-12)

    def base(column):
        return np.concatenate([column(base_distribution(lb[z], lc[z], sw[z], model.base_params), z)
                               for z in chunks(len(rows))])

    has = near.valid.any(1)
    if chosen is None:
        y, w = data.next_app[rows], data.weights(rows)
        p = base(lambda b, z: b[np.arange(len(b)), y[z]])
        loss = {(t, s): -w @ np.log(((1 - s * has) * p + s * (votes(t) * (label == y[:, None])).sum(1)).clip(1e-30))
                for t in TEMPERATURES for s in SHARES}
        return min(loss, key=loss.get)
    t, s = chosen
    return (1 - s * has) * base(lambda b, z: b[:, target].sum(1)) + s * (votes(t) * target[label]).sum(1)


def target_probability(a, data, target) -> dict[str, np.ndarray]:
    """Probability that the next app is a target app, for the rows of D and E."""
    backbone, cache, out = load_backbone(a, data), {}, {}
    for name, updating in (("OPAC", True), ("w/o online update", False)):
        model = OPAC(data, backbone, settings(a, updating=updating), cache).fit("C")
        out[name] = [np.concatenate([p[:, target].sum(1) for _, p in model.distributions(s)]) for s in "DE"]
        if updating:
            chosen = knn_with_records(model, "C", target)
            out[MODELS[2]] = [knn_with_records(model, s, target, chosen) for s in "DE"]
            out["Backbone"] = [np.exp(model.log_backbone(s))[:, target].sum(1) for s in "DE"]
    order = np.argsort(np.concatenate([data.rows(s) for s in "DE"]))
    return {k: np.concatenate(v)[order] for k, v in out.items()}


def rule_scores(data, target, rows, rng) -> dict[str, np.ndarray]:
    """Scores of the simple rules; each uses only earlier records of the user. Equal scores get a random order."""
    s = {r: np.zeros(len(data.user)) for r in RULES}
    current, following, hour = data.current, data.next_app, data.inputs[:, 0, 2]
    for user_rows in data.user_slices().values():
        n_app, k_app, n_hour, k_hour = np.zeros(len(target)), np.zeros(len(target)), np.zeros(24), np.zeros(24)
        n = k = 0
        last_target, last_use = -1e4, {}
        for t, i in enumerate(user_rows.tolist(), 1):
            c, y, h = int(current[i]), int(following[i]), int(hour[i])
            if target[c]:
                last_target = t
            others = [(when, app) for app, when in last_use.items() if app != c]
            overall = (k + 1) / (n + 4)
            s[RULES[0]][i] = bool(others) and target[max(others)[1]]
            s[RULES[1]][i] = last_target - t
            s[RULES[2]][i] = (k_app[c] + 2 * overall) / (n_app[c] + 2)
            s[RULES[3]][i] = (k_hour[h] + 10 * overall) / (n_hour[h] + 10)
            hit = bool(target[y])
            n_app[c] += 1
            k_app[c] += hit
            n_hour[h] += 1
            k_hour[h] += hit
            n, k = n + 1, k + hit
            last_use[c], last_use[y] = t, t + .5
    return {r: v[rows] + rng.random(len(rows)) * (1 if r == "random moments" else 1e-6) for r, v in s.items()}


# ----------------------------------------------------------------------------------------------- placing the alerts

def place(time, score, threshold, gap):
    """Moments at which alerts go out."""
    index = np.flatnonzero(score >= threshold)
    t, out, j = time[index].tolist(), [], 0
    while j < len(t):
        out.append(j)
        j = bisect.bisect_left(t, t[j] + gap, j + 1)
    return index[out]


def find_threshold(time, score, wanted, gap):
    """Threshold with the number of alerts closest to `wanted`; the number falls as the threshold rises."""
    values = np.unique(score)
    number = lambda i: len(place(time, score, values[i], gap))
    low, high = 0, len(values) - 1
    if number(low) <= wanted:
        return values[low]
    if number(high) >= wanted:
        return values[high]
    while high - low > 1:
        middle = (low + high) // 2
        if number(middle) >= wanted:
            low = middle
        else:
            high = middle
    return values[low] if abs(number(low) - wanted) <= abs(number(high) - wanted) else values[high]


class User:
    """Candidate moments of one user. Times count from midnight of study day 1; a day runs from 4 AM to 4 AM."""

    def __init__(self, open_time, open_target, moment_time, current_target, next_target):
        self.open_time, self.open_target = open_time, open_target
        in_hours = (moment_time - 8 * HOUR) % DAY < 18 * HOUR
        keep = ~current_target & in_hours
        self.keep, self.time, self.hit = keep, moment_time[keep], next_target[keep]
        self.day = (self.time - 4 * HOUR) // DAY
        self.days = np.unique(self.day)
        self.evaluated = self.days[(self.days >= FIRST_DAY) & (self.days <= LAST_DAY)]

    def tally(self, day, hit):
        inside = np.isin(day, self.evaluated)
        return inside.sum(), hit[inside].sum(), len(self.evaluated)

    def by_score(self, score, alerts, gap):
        score, chosen = score[self.keep], []
        for d in self.days[self.days >= FIRST_TEST_DAY]:
            past = (self.day < d) & (self.day >= d - 7)
            days = np.unique(self.day[past])
            if len(days) > 1 and days[0] == self.days[0]:             # the first test day is not a whole day
                past &= self.day != self.days[0]
                days = days[1:]
            if len(days):
                threshold = find_threshold(self.time[past], score[past], alerts * len(days), gap)
                now = np.flatnonzero(self.day == d)
                chosen.append(now[place(self.time[now], score[now], threshold, gap)])
        c = np.concatenate(chosen) if chosen else np.zeros(0, int)
        return self.tally(self.day[c], self.hit[c])

    def fixed_times(self):
        """08:00, 10:00, ..., 00:00, whether or not the phone is in use."""
        t = (self.days[:, None] * DAY + 8 * HOUR + np.arange(9) * 2 * HOUR).ravel()
        nxt = np.searchsorted(self.open_time, t, side="right")
        known = nxt < len(self.open_time)
        nxt, last = np.minimum(nxt, len(self.open_time) - 1), np.maximum(nxt - 1, 0)
        already = (nxt > 0) & self.open_target[last] & (t - self.open_time[last] <= SESSION_GAP)
        hit = known & self.open_target[nxt] & (self.open_time[nxt] - t <= SESSION_GAP) & ~already
        return self.tally((t - 4 * HOUR) // DAY, hit)

    def first_in_window(self):
        window = (self.time - 8 * HOUR) % DAY // (2 * HOUR) + 100 * self.day
        first = np.flatnonzero(np.r_[True, window[1:] != window[:-1]]) if len(window) else np.zeros(0, int)
        return self.tally(self.day[first], self.hit[first])


def main():
    a = arguments(__doc__, model=False, categories=dict(required=True), alerts=dict(type=int, default=9),
                  gap=dict(type=int, default=1800), models=dict(nargs="+"), seeds=dict(nargs="+", type=int))
    data, log, first_day = load_data(a), load_log(a), np.load(a.folder / "first_day.npy")
    table = pd.read_csv(a.categories).set_index("app").category
    target = np.array([table.get(x) in TARGETS for x in json.loads((a.folder / "apps.json").read_text())])
    rows = data.rows("DE")
    models, seeds = a.models or list(a.config["backbones"]), a.seeds or a.config["seeds"]
    users = {}
    for u in np.unique(data.user[rows]):
        o, m = log.user == u, data.user[rows] == u
        users[u] = m, User(log.time[o] - first_day[u] * DAY, target[log.app[o]], data.time[rows[m]] - first_day[u] * DAY,
                           target[data.current[rows[m]]], target[data.next_app[rows[m]]])

    def alerts_of(score):
        return np.array([x.by_score(score[m], a.alerts, a.gap) for m, x in users.values()], float)

    counts = {}
    rng = np.random.default_rng(2026)
    for _ in range(3):
        for r, v in rule_scores(data, target, rows, rng).items():
            counts.setdefault((r, ""), []).append(alerts_of(v))
    counts[SCHEDULES[0], ""] = [np.array([x.fixed_times() for _, x in users.values()], float)]
    counts[SCHEDULES[1], ""] = [np.array([x.first_in_window() for _, x in users.values()], float)]
    for a.model in models:
        for a.seed in seeds:
            for m, v in target_probability(a, data, target).items():
                counts.setdefault((m, a.model), []).append(alerts_of(v))
            print("done", a.model, a.seed, flush=True)

    with np.errstate(all="ignore"):
        precision = {k: np.nanmean([100 * c[:, 1] / c[:, 0] for c in v], 0) for k, v in counts.items()}
    out = pd.DataFrame([dict(method=m, backbone=b, precision=np.nanmean(precision[m, b]),
                             alerts_per_day=np.nanmean([c[:, 0] / c[:, 2] for c in v]),
                             correct_per_day=np.nanmean([c[:, 1] / c[:, 2] for c in v])) for (m, b), v in counts.items()])
    tests = []
    for (m, b), v in precision.items():
        for own in (b,) if b else models:
            if m != "OPAC":
                d = precision["OPAC", own] - v
                d = d[np.isfinite(d)]
                draws = bootstrap_weights(len(d), seed=2026) @ d
                tests.append(dict(other=m, backbone=own, diff=d.mean(), low=np.quantile(draws, .025),
                                  high=np.quantile(draws, .975), users=len(d), p=min(1, 2 * min(
                                      (1 + (draws <= 0).sum()) / 10001, (1 + (draws >= 0).sum()) / 10001))))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p)
    folder = a.folder / "tables"
    folder.mkdir(exist_ok=True)
    out.to_csv(folder / "alerts.csv", index=False)
    tests.to_csv(folder / "alerts_tests.csv", index=False)
    print(out.groupby("method", sort=False)[["precision", "alerts_per_day", "correct_per_day"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
