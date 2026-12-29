"""App-chain distance: how much the app switches of a user change over time (Figs. 2 and 3).

    python analysis/chains.py --data LSApp    --source lsapp.tsv.gz
    python analysis/chains.py --data Tsinghua --source Tsinghua_App_Usage_Dataset.zip
    python analysis/chains.py --data SOI      --categories categories.csv         (after soi/prepare.py)

Distance: Jensen-Shannon divergence (base 2) between two samples of the same number of switches, minus the level that
two separate halves of the same day or week reach; averaged over many draws. 0 = no more change than within one day or
week. For SOI the distance is also split between the app categories with Shapley values: a switch within a category
counts fully for it, a switch between two categories half for each. All output are means over users."""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "experiments")]

from common import arguments, load_log                                      # noqa: E402
from opac.data import read_lsapp, read_tsinghua                             # noqa: E402
from opac.stats import bootstrap_weights, holm                              # noqa: E402

DAY = 86400
DRAWS = 100


def divergence_terms(p, q):
    """Contribution of every switch to the Jensen-Shannon divergence; they add up to it."""
    m = (p + q) / 2
    f = lambda v: np.where(v > 0, v * np.log2(np.where(v > 0, v, 1) / np.where(m > 0, m, 1)), 0)
    return (f(p) + f(q)) / 2


def halves(rows, block, size, rng):
    """Two disjoint halves of the days or sessions of a period with at least `size` switches each."""
    blocks = np.unique(block[rows])
    if len(rows) < 2 * size or len(blocks) < 2:
        return None
    for _ in range(20):
        first = np.isin(block[rows], rng.permutation(blocks)[:len(blocks) // 2])
        if first.sum() >= size and (~first).sum() >= size:
            pair = rows[first], rows[~first]
            return pair if rng.random() < .5 else pair[::-1]
    return None


def distances(switch, block, periods, size, rng, draws=DRAWS, summarise=None):
    """switch: (n, 2) app before and after; periods: rows of every period.
    Returns {(i, j): distance above the level within the periods}; `summarise` maps the terms to a number or vector."""
    summarise = summarise or total
    kinds, code = np.unique(switch, axis=0, return_inverse=True)
    code = code.ravel()
    sample = lambda rows: np.bincount(code[rng.choice(rows, size, replace=False)], minlength=len(kinds)) / size
    n = len(periods)
    between, within = {}, [[] for _ in range(n)]
    for _ in range(draws):
        pairs = [halves(rows, block, size, rng) for rows in periods]
        s = [None if h is None else (sample(h[0]), sample(h[1])) for h in pairs]
        for i in range(n):
            if s[i] is None:
                continue
            within[i].append(summarise(divergence_terms(*s[i]), kinds))
            for j in range(i + 1, n):
                if s[j] is not None:
                    between.setdefault((i, j), []).append(summarise(divergence_terms(s[i][0], s[j][0]), kinds))
    level = [np.mean(w, 0) if len(w) >= draws // 2 else None for w in within]
    return {(i, j): np.mean(v, 0) - (level[i] + level[j]) / 2 for (i, j), v in between.items()
            if len(v) >= draws // 2 and level[i] is not None and level[j] is not None}


def switches(records: pd.DataFrame, new_day_breaks: bool) -> pd.DataFrame:
    """Consecutive openings of different apps within a session."""
    r = records.reset_index(drop=True)
    new = (r.user != r.user.shift()) | (r.session != r.session.shift())
    if new_day_breaks:
        new |= r.day != r.day.shift()
    r["run"] = new.cumsum()
    r = r[new | (r.app != r.app.shift())]
    r = r.assign(after=r.app.shift(-1))
    return r[r.run == r.run.shift(-1)].astype({"after": int})


def total(terms, _):
    return terms.sum()


def public_user(job):
    g, step, n_windows, size, seed = job
    t = g.time.to_numpy()
    windows = [np.flatnonzero((t >= w * step) & (t < w * step + DAY)) for w in range(n_windows)]
    usable = [w for w in range(n_windows) if len(windows[w]) >= 2 * size]
    d = distances(g[["app", "after"]].to_numpy(), g.session.to_numpy(), [windows[w] for w in usable], size,
                  np.random.default_rng(seed), summarise=total)
    per_day = DAY // step
    out = [[] for _ in range(n_windows - per_day)]
    for (i, j), v in d.items():
        apart = usable[j] - usable[i]
        if apart >= per_day:                                              # the two days must not overlap
            out[apart - per_day].append(1000 * v)
    return [np.mean(v) if v else np.nan for v in out]


def interval(v):
    v = v[np.isfinite(v)]
    draws = bootstrap_weights(len(v), seed=2026) @ v
    p = min(1, 2 * min((1 + (draws <= 0).sum()) / (len(draws) + 1), (1 + (draws >= 0).sum()) / (len(draws) + 1)))
    return dict(mean=v.mean(), low=np.quantile(draws, .025), high=np.quantile(draws, .975), p=p, users=len(v))


def public(a):
    """All pairs of days of a user by the time between them; the same users at every point."""
    lsapp = a.data == "LSApp"
    records = (read_lsapp if lsapp else read_tsinghua)(a.source)[0]
    start = records.time // DAY * DAY
    records["time"] -= start.groupby(records.user).transform("min") if lsapp else start.min()
    records["day"] = records.time // DAY
    step = DAY if lsapp else DAY // 2
    s = switches(records, new_day_breaks=lsapp)
    n = int(s.time.max() // DAY) + 1 if lsapp else 13
    with Pool(a.processes) as pool:
        table = np.array(pool.map(public_user, [(g, step, n, a.switches or 20, i)
                                                for i, (_, g) in enumerate(s.groupby("user"))], chunksize=2))
    complete = np.cumprod(np.isfinite(table), 1).sum(0)
    last = int(np.max(np.flatnonzero(complete >= 10), initial=-1)) + 1
    x = table[np.isfinite(table[:, :last]).all(1), :last]
    out = pd.DataFrame([dict(days_apart=1 + j * step / DAY, **interval(x[:, j])) for j in range(last)])
    out["p_holm"] = holm(out.p)
    days = out.days_apart.to_numpy()
    print("change per day:", interval(np.polyfit(days, x.T, 1)[0]))
    return {"chains": out}


def soi_user(job):
    app, after, week, day, category, n_categories, size, seed = job

    def by_category(terms, kinds):
        both = [np.bincount(category[kinds[:, k]], weights=terms, minlength=n_categories) for k in (0, 1)]
        return (both[0] + both[1]) / 2

    d = distances(np.column_stack([app, after]), day, [np.flatnonzero(week == w) for w in range(5)], size,
                  np.random.default_rng(seed), draws=200, summarise=by_category)
    return np.stack([1000 * d.get((0, w), np.full(n_categories, np.nan)) for w in range(1, 5)])


def soi(a):
    """Distance of weeks 2 to 5 from week 1, split between the app categories."""
    log = load_log(a)
    first_day = np.load(a.folder / "first_day.npy")
    r = pd.DataFrame(dict(user=log.user, app=log.app, session=log.session, time=log.time,
                          day=log.time // DAY - first_day[log.user]))
    s = switches(r, new_day_breaks=False)
    names = json.loads((a.folder / "apps.json").read_text())
    table = pd.read_csv(a.categories).set_index("app").category
    label, category = np.unique([table.get(x, "other") for x in names], return_inverse=True)
    jobs = [(g.app.to_numpy(), g.after.to_numpy(), g.day.to_numpy() // 7, g.day.to_numpy(), category, len(label),
             a.switches or 200, i) for i, (_, g) in enumerate(s.groupby("user"))]
    with Pool(a.processes) as pool:
        x = np.stack(pool.map(soi_user, jobs, chunksize=2))                # users x weeks x categories
    rows, spread = [], []
    for w in range(4):
        v = x[np.isfinite(x[:, w, 0]), w]
        rows += [dict(week=w + 2, category=label[c], **interval(v[:, c])) for c in range(len(label))]
        t = v.sum(1)
        spread.append(dict(week=w + 2, **interval(t), **{f"q{q}": np.quantile(t, q / 100) for q in (10, 25, 50, 75, 90)}))
    return {"chains": pd.DataFrame(spread), "chains_by_category": pd.DataFrame(rows)}


if __name__ == "__main__":
    a = arguments(__doc__, model=False, source={}, categories={}, switches=dict(type=int),
                  processes=dict(type=int, default=4))
    folder = a.folder / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in (soi if a.data == "SOI" else public)(a).items():
        t.to_csv(folder / f"{name}.csv", index=False)
        print(name, "\n", t.round(3).to_string())
