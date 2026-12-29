"""Results during the intervention by week and by the change in app chains (Fig. 7, Section 4.6.1, Appendix C.4).

    python soi/weeks.py                  after run_opac.py --ablation, run_corrections.py, run_updating.py and
                                         run_predictors.py for SOI

Change of a week: Jensen-Shannon divergence between the app switches of a user in week 1 and in that week, minus the
averages of the user and of the week; the user-weeks are then divided into three equal groups. Only the lowest and the
highest group are written, because the middle one would reveal values of single users together with the weekly table.
The trend over all user-weeks is the slope of the loss on the change, given the logarithm of the number of predictions,
with a test that shuffles the weeks of every user."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "analysis")]

from chains import divergence_terms, switches                 # noqa: E402
from common import load_data, load_log, load_results          # noqa: E402
from opac.data import load_config                             # noqa: E402
from opac.stats import holm                                   # noqa: E402

WEEKS = (3, 4, 5)
SWITCHES, DRAWS, MIN_PREDICTIONS = 400, 50, 10
FILES = {"opac_variants": ("Backbone", "OPAC", "w/o online update"),
         "corrections": ("kNN-LM", "Adaptive kNN-MT", "Robust kNN-MT", "RELAY"),
         "updating": ("Retraining twice, scratch",)}
PREDICTORS = ("APPM", "HiNextApp", "SeqMF", "3-gram")           # no backbone; in the table by week only


def change_from_week1(log, first_day) -> np.ndarray:
    """users x weeks 3 to 5; missing if a week has too few switches."""
    r = pd.DataFrame(dict(user=log.user, app=log.app, session=log.session, day=log.time // 86400 - first_day[log.user]))
    out = np.full((log.n_users, len(WEEKS)), np.nan)
    for i, (user, g) in enumerate(switches(r, False).groupby("user")):
        rng = np.random.default_rng(i)
        kinds, code = np.unique(g[["app", "after"]].to_numpy(), axis=0, return_inverse=True)
        rows = [np.flatnonzero(g.day.to_numpy() // 7 == w) for w in range(5)]
        if min(map(len, rows)) < SWITCHES:
            continue
        for _ in range(DRAWS):
            s = [np.bincount(code.ravel()[rng.choice(v, SWITCHES, replace=False)], minlength=len(kinds)) / SWITCHES
                 for v in rows]
            out[user] = np.nan_to_num(out[user]) + [divergence_terms(s[0], s[w - 1]).sum() / DRAWS for w in WEEKS]
    return out


def user_means(value, user, group, n_users, n_groups, least=1) -> np.ndarray:
    place = user * n_groups + group
    n = np.bincount(place, minlength=n_users * n_groups)
    total = np.bincount(place, weights=value, minlength=n_users * n_groups)
    return np.where(n >= least, total / np.maximum(n, 1), np.nan).reshape(n_users, n_groups)


def centre(v):
    """Without the averages of the users and of the weeks."""
    return v - v.mean(1, keepdims=True) - v.mean(0) + v.mean()


def slope(x, y, z) -> float:
    """Rise of y per 0.1 of x at equal z, all centred."""
    x, y, z = (centre(v).ravel() for v in (x, y, z))
    return np.linalg.lstsq(np.c_[x, z], y, rcond=None)[0][0] / 10


def trend(x, y, z, draws, shuffles) -> tuple[float, float, float, float]:
    """Slope, 95% interval over users, and p value from shuffling the weeks of every user."""
    s = slope(x, y, z)
    boot = [slope(x[i], y[i], z[i]) for i in draws]
    c = centre(x)
    chance = [abs(slope(np.take_along_axis(c, q, 1), y, z)) >= abs(s) for q in shuffles]
    return s, np.quantile(boot, .025), np.quantile(boot, .975), (1 + sum(chance)) / (len(chance) + 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default="work")
    a = p.parse_args()
    a.data, a.folder = "SOI", Path(a.work) / "SOI"
    config, data, log = load_config("SOI"), load_data(a), load_log(a)
    first_day = np.load(a.folder / "first_day.npy")
    day = lambda s: data.time[data.rows(s)] // 86400 - first_day[data.user[data.rows(s)]]
    week, user = day("E") // 7 - 2, data.user[data.rows("E")]
    weekly, before = {}, {}
    for file, methods in FILES.items():
        for model in config["backbones"]:
            for seed in config["seeds"]:
                run = f"{model}_{seed}" + ("_scratch" if file == "updating" else "")
                results, _ = load_results(a.folder / "results" / file, run)
                for m in methods:
                    r = results[f"{m}|E"][:, 2]
                    weekly.setdefault((m, model), []).append(user_means(r, user, week, data.n_users, 3))
                    d = results[f"{m.replace('twice', 'once')}|D"][:, 2]
                    before.setdefault((m, model), []).append(
                        user_means(d, data.user[data.rows("D")], 0 * d.astype(int), data.n_users, 1))
    for m in PREDICTORS:
        for file in sorted((a.folder / "results" / "predictors").glob(f"{m}_*.npz")):
            results, _ = load_results(file.parent, file.stem)
            weekly.setdefault((m, "none"), []).append(user_means(results[f"{m}|E"][:, 2], user, week, data.n_users, 3))
            d = results[f"{m}|D"][:, 2]
            before.setdefault((m, "none"), []).append(
                user_means(d, data.user[data.rows("D")], 0 * d.astype(int), data.n_users, 1))
    weekly = {k: np.mean(v, 0) for k, v in weekly.items()}
    before = {k: np.mean(v, 0) for k, v in before.items()}
    tables = a.folder / "tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame([dict(method=m, backbone=b, period=name, log_loss=np.nanmean(v)) for (m, b), w in weekly.items()
                  for name, v in [("before", before[m, b])] + [(f"week {k}", w[:, i]) for i, k in enumerate(WEEKS)]]
                 ).to_csv(tables / "by_week.csv", index=False)

    change = change_from_week1(log, first_day)
    n_scored = np.bincount(user * 3 + week, minlength=3 * data.n_users).reshape(-1, 3).astype(float)
    counts = np.where(n_scored >= MIN_PREDICTIONS, n_scored, np.nan)
    keep = np.isfinite(change).all(1) & np.isfinite(counts).all(1)
    x = centre(change[keep])
    group = np.digitize(x, np.quantile(x, [1 / 3, 2 / 3]))
    n = int(keep.sum())
    rng = np.random.default_rng(2026)
    draws, shuffles = rng.integers(0, n, (5000, n)), [rng.random((n, 3)).argsort(1) for _ in range(2000)]
    size = np.log(counts[keep])

    def level(y, g, index=slice(None)):
        d, m = np.where(group == g, centre(y), 0).sum(1), (group == g).sum(1)
        return y.mean() + d[index].sum(-1) / m[index].sum(-1)

    rows, tests = [], []
    ours = np.mean([v[keep] for (k, _), v in weekly.items() if k == "OPAC"], 0)
    for m in dict.fromkeys(k for k, b in weekly if b != "none"):
        by_model = {b: v[keep] for (k, b), v in weekly.items() if k == m}
        rows += [dict(method=m, backbone=b, change=name, log_loss=level(y, g)) for b, y in by_model.items()
                 for g, name in ((0, "little"), (2, "much"))]
        y = np.mean(list(by_model.values()), 0)
        d = level(y, 2, draws) - level(y, 0, draws)
        tests.append(dict(method=m, rise=level(y, 2) - level(y, 0), low=np.quantile(d, .025), high=np.quantile(d, .975),
                          p=min(1, 2 * min((1 + (d <= 0).sum()) / 5001, (1 + (d >= 0).sum()) / 5001)), users=n))
        tests[-1].update(zip(("slope", "slope_low", "slope_high", "slope_p"), trend(x, y, size, draws[:2000], shuffles)))
        if m != "OPAC":
            tests[-1].update(zip(("more_than_OPAC", "more_low", "more_high", "more_p"),
                                 trend(x, y - ours, size, draws[:2000], shuffles)))
    tests = pd.DataFrame(tests)
    tests["p_holm"], tests["slope_p_holm"] = holm(tests.p), holm(tests.slope_p)
    others = tests.method != "OPAC"
    tests.loc[others, "more_p_holm"] = holm(tests.more_p[others])
    pd.DataFrame(rows).to_csv(tables / "by_change.csv", index=False)
    tests.to_csv(tables / "by_change_tests.csv", index=False)
    print(tests.round(4).to_string())


if __name__ == "__main__":
    main()
