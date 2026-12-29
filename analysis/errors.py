"""Systematic prediction error of a backbone per user and app (Fig. 4, Tables 3, C.3, C.4 and C.6, Appendix C.2).

    python analysis/errors.py --data LSApp --models GRU LSTM --seeds 1 2 3 [--corrections | --variants | --records]

--corrections compares the other corrections (Table C.4), --variants the linear mixture and the variants of OPAC
(Table C.6), --records the records of other users (Table 3).

The error of an app is its share among the next apps of a user minus its mean predicted probability, in percentage
points. The earlier period is B and C, the later one D and E; the backbone was trained on neither. If the error were
random, the product of the errors of both periods would be zero on average, Eq. (C.1). "left" is the share of this product
that remains after a correction, "own error" the error of the method itself in the later period, Eq. (C.4)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "experiments")]

from common import arguments, load_backbone, load_data, settings, test_stages   # noqa: E402
from opac.data import STAGES                                                    # noqa: E402
from opac.combiners import LinearMixture                                        # noqa: E402
from opac.correction import PERSONAL                                            # noqa: E402
from opac.evidence import chunks                                                # noqa: E402
from opac.pipeline import OPAC, SOURCES, average, base_only                     # noqa: E402
from opac.stats import bootstrap_weights, holm                                  # noqa: E402
from opac.swap import KINDS, Donors, swapped                                    # noqa: E402

CHANCE_DRAWS = 20
EDGES = [-np.inf, -10, -5, -2, -.5, .5, 2, 5, 10, np.inf]


class SharedCorrection:
    """One correction for all users: softmax(a * log p + b(v)) with one scale and one offset per app."""

    STRENGTHS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)

    def __init__(self, data, backbone):
        self.data, self.backbone = data, backbone
        self.log_probs = {s: backbone.log_probs(data.rows(s)).astype(np.float16) for s in "BC"}
        l2 = min(self.STRENGTHS, key=lambda s: self.loss(self.solve("B", s), "C"))
        self.x = self.solve("BC", l2)
        del self.log_probs

    def prob(self, x, rows, log_probs=None):
        log_probs = self.backbone.log_probs(rows) if log_probs is None else log_probs
        z = np.float32(x[0]) * log_probs + x[1:].astype(np.float32)
        z[np.arange(len(rows)), self.data.current[rows]] = -np.inf
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def loss(self, x, stage):
        rows = self.data.rows(stage)
        hit = np.concatenate([self.prob(x, rows[z])[np.arange(len(rows[z])), self.data.next_app[rows[z]]]
                              for z in chunks(len(rows))])
        return -self.data.weights(rows) @ np.log(hit.clip(1e-30))

    def solve(self, stages, l2):
        rows = self.data.rows(stages)
        w, K = self.data.weights(rows), self.data.n_apps
        stage = self.data.stage[rows]
        blocks = []                                           # (rows, their weights, log probabilities)
        for s in stages:
            part, weight = self.data.rows(s), w[stage == STAGES.index(s)]
            blocks += [(part[z], weight[z], self.log_probs[s][z].astype(np.float32)) for z in chunks(len(part))]

        def objective(x):
            f, g = l2 * x[1:] @ x[1:], np.r_[0, 2 * l2 * x[1:]]
            for r, weight, lb in blocks:
                y, i = self.data.next_app[r], np.arange(len(r))
                p = self.prob(x, r, lb)
                f -= weight @ np.log(p[i, y].clip(1e-30))
                e = p * weight[:, None]
                e[i, y] -= weight
                g[0] += (e * np.maximum(lb, -60)).sum()
                g[1:] += e.sum(0)
            return f, g

        return minimize(objective, np.r_[1., np.zeros(K)], jac=True, method="L-BFGS-B",
                        bounds=[(.05, 5)] + [(-8, 8)] * K, options=dict(maxiter=60, ftol=1e-7)).x


class Period:
    """Sums over the moments of one period for every user and app."""

    def __init__(self, data, stages):
        self.data, self.stages = data, stages
        shape = (data.n_users, data.n_apps)
        self.n, self.opened = np.zeros(data.n_users), np.zeros(shape, np.float32)
        rows = data.rows(stages)
        np.add.at(self.n, data.user[rows], 1)
        np.add.at(self.opened, (data.user[rows], data.next_app[rows]), 1)
        self.predicted, self.square = {}, {}

    def add(self, name, distributions):
        """distributions: stage -> iterator of (places, probabilities)."""
        total, square = np.zeros_like(self.opened), np.zeros(len(self.n))
        for s in self.stages:
            rows = self.data.rows(s)
            for place, p in distributions(s):
                place, p = (np.asarray(v) for v in (place, p))
                r = rows[place]
                order = np.argsort(self.data.user[r], kind="stable")
                u, start = np.unique(self.data.user[r][order], return_index=True)
                total[u] += np.add.reduceat(p[order], start)
                np.add.at(square, self.data.user[r],
                          (p * p).sum(1) - 2 * p[np.arange(len(r)), self.data.next_app[r]] + 1)
        self.predicted[name], self.square[name] = total, square

    def error(self, name):
        return 100 * (self.opened - self.predicted[name]) / np.maximum(self.n, 1)[:, None]

    def within(self, name):
        """Unbiased estimate of the summed squared systematic error, Eq. (C.2): products of different moments only."""
        d = ((self.opened - self.predicted[name]).astype(float) ** 2).sum(1) - self.square[name]
        return 1e4 * d / np.maximum(self.n * (self.n - 1), 1)


def without_common_part(error, keep):
    """Subtract for every app the mean error of the other users."""
    total = error[keep].sum(0)
    return error - (total - error) / max(keep.sum() - 1, 1)


def same_direction(first, second, opened, expected):
    """Share of the apps with at least five actual or expected openings whose error has the same sign in both periods."""
    large = np.maximum(opened, expected) >= 5
    agree = ((np.sign(first) == np.sign(second)) & large).sum(1) / np.maximum(large.sum(1), 1)
    return np.where(large.any(1), 100 * agree, np.nan)


def by_chance(backbone, early, late):
    """The same quantities if the next apps were drawn from the probabilities of the backbone itself."""
    data, rng = early.data, np.random.default_rng(7)
    drawn = [np.zeros((CHANCE_DRAWS, data.n_users, data.n_apps), np.uint16) for _ in range(2)]
    for count, period in zip(drawn, (early, late)):
        rows = data.rows(period.stages)
        for z in chunks(len(rows)):
            total = np.cumsum(np.exp(backbone.log_probs(rows[z])), 1)
            for d in range(CHANCE_DRAWS):
                app = (rng.random((len(total), 1)) * total[:, -1:] > total).sum(1).clip(0, data.n_apps - 1)
                np.add.at(count[d], (data.user[rows[z]], app), 1)
    direction, product = [], []
    for one, two in zip(*drawn):
        first, second = (100 * (c - p.predicted["Backbone"]) / np.maximum(p.n, 1)[:, None]
                         for c, p in ((one, early), (two, late)))
        direction.append(same_direction(first, second, one, early.predicted["Backbone"]))
        product.append((first * second).sum(1))
    direction = np.array(direction)
    known = np.isfinite(direction)
    mean = np.where(known, direction, 0).sum(0) / np.maximum(known.sum(0), 1)
    return np.where(known.any(0), mean, np.nan), np.mean(product, 0)


def analyse(data, backbone, corrections, least=20, only_trained_apps=False, allowed=None):
    """One backbone: values per user, and the later error in groups of the earlier one.

    least: openings that a user needs in each period; allowed: users that are kept (default all)."""
    early, late = Period(data, "BC"), Period(data, test_stages(data))
    alone = lambda s: ((np.arange(z.start, z.stop), np.exp(backbone.log_probs(data.rows(s)[z])))
                       for z in chunks(len(data.rows(s))))
    shared = SharedCorrection(data, backbone)
    common = lambda s: ((np.arange(z.start, z.stop), shared.prob(shared.x, data.rows(s)[z]))
                        for z in chunks(len(data.rows(s))))
    for period in (early, late):
        period.add("Backbone", alone)
        period.add("One correction for all users", common)
    for name, make in corrections.items():
        late.add(name, make())
    keep = (early.n >= least) & (late.n >= least) & (True if allowed is None else allowed)
    apps = np.ones((data.n_users, data.n_apps), bool)
    if only_trained_apps:
        trained = data.rows("P")
        apps[:] = False
        apps[data.user[trained], data.next_app[trained]] = True
    first = {n: early.error(n) * apps for n in early.predicted}
    second = {n: late.error(n) * apps for n in late.predicted}
    one = "One correction for all users"
    value = {"repeated error": (first["Backbone"] * second["Backbone"]).sum(1),
             "error of the user": (without_common_part(first[one], keep) * without_common_part(second[one], keep)).sum(1),
             "within early": early.within("Backbone"), "within late": late.within("Backbone")}
    for n in second:
        if n != "Backbone":
            value[f"left: {n}"] = (first["Backbone"] * second[n]).sum(1)
        value[f"own: {n}"] = late.within(n)
    value["same direction"] = same_direction(first["Backbone"], second["Backbone"], early.opened,
                                             early.predicted["Backbone"])
    value["same direction by chance"], value["repeated error by chance"] = by_chance(backbone, early, late)

    used = (early.opened > 0) | (early.predicted["Backbone"] >= .5)
    groups = {}
    for n in ("Backbone", one, "OPAC"):
        per_group = np.full((data.n_users, len(EDGES) - 1), np.nan)
        for j in range(len(EDGES) - 1):
            m = (first["Backbone"] > EDGES[j]) & (first["Backbone"] <= EDGES[j + 1]) & used
            count = m.sum(1)
            per_group[:, j] = np.where(count > 0, (second[n] * m).sum(1) / np.maximum(count, 1), np.nan)
        groups[n] = np.where(keep[:, None], per_group, np.nan)
    return {k: np.where(keep, v, np.nan) for k, v in value.items()}, groups


def interval(f, *values, seed=2026):
    """f of the user means with a 95% bootstrap interval and a two-sided p value against zero."""
    v = np.stack(values, 1)
    v = v[np.isfinite(v).all(1)]
    draws = f(*(bootstrap_weights(len(v), seed=seed) @ v).T)
    p = 2 * min((1 + (draws <= 0).sum()) / (len(draws) + 1), (1 + (draws >= 0).sum()) / (len(draws) + 1))
    return dict(value=f(*v.mean(0)), low=np.nanquantile(draws, .025), high=np.nanquantile(draws, .975), p=min(1, p),
                users=len(v))


def variants(data, backbone, a, model):
    """The linear mixture and the ablation variants of OPAC: name -> maker of its distributions."""
    fitted = model.evidence("C")
    mixture = LinearMixture().fit(fitted)
    without_base = LinearMixture([s for s in SOURCES if s != "base"]).fit(fitted)
    out = {n: lambda p=p: lambda s: model.distributions(s, p) for n, p in (
        ("linear mixture", mixture.predict), ("linear mixture without base", without_base.predict),
        ("base probability only", base_only), ("w/o (c)", lambda e: average(e, SOURCES)))}
    changes = {"w/o (a)": dict(drop=PERSONAL, use_counts=False, use_switches=False),
               "w/o (b)": dict(use_votes=False, drop=("memory",)), "w/o online update": dict(updating=False)}
    for n, c in changes.items():
        out[n] = lambda c=c: OPAC(data, backbone, settings(a, **c), model.cache).fit("C").distributions
    return out


def main():
    a = arguments(__doc__, model=False, models=dict(nargs="+"), seeds=dict(nargs="+", type=int, default=[1, 2, 3]),
                  corrections=dict(action="store_true", help="the other corrections (Table C.4)"),
                  variants=dict(action="store_true", help="linear mixture and variants of OPAC (Table C.6)"),
                  records=dict(action="store_true", help="records of other users (Table 3)"),
                  least=dict(type=int, default=20, help="openings needed in each period"),
                  only_trained_apps=dict(action="store_true", help="only apps that the user opened in stage P"),
                  device=dict(default="cpu"))
    data = load_data(a)
    values, groups = {}, {}
    donors = Donors(data) if a.records else None
    for a.model in a.models or a.config["backbones"]:
        for a.seed in a.seeds:
            a.run = f"{a.model}_{a.seed}"
            backbone = load_backbone(a, data)
            model = OPAC(data, backbone, settings(a)).fit("C")
            makers = {"OPAC": lambda: model.distributions}
            if a.variants:
                makers |= variants(data, backbone, a, model)
            if a.records:
                makers |= {k: lambda k=k: swapped(model, k, donors, a.seed).distributions for k in KINDS}
            if a.corrections:
                from corrections.common import Frozen
                from corrections.methods import METHODS, fit
                frozen = Frozen(data, backbone, a.device)
                for m in METHODS:
                    makers[m] = lambda m=m: (lambda p: lambda s: ((i.cpu(), q.cpu()) for i, q in p(s)))(
                        fit(m, frozen, a.config["corrections"][a.model].get(m, {})))
            v, g = analyse(data, backbone, makers, a.least, a.only_trained_apps, donors and donors.enough)
            for k, x in v.items():
                values.setdefault(a.model, {}).setdefault(k, []).append(x)
            for k, x in g.items():
                groups.setdefault(k, {}).setdefault(a.model, []).append(x)
            print("done", a.data, a.run, flush=True)

    values = {m: {k: np.mean(x, 0) for k, x in v.items()} for m, v in values.items()}
    values["mean"] = {k: np.mean([v[k] for v in values.values()], 0) for k in next(iter(values.values()))}
    ratio = lambda x, y: 100 * x / y
    rows = []
    for m, v in values.items():
        rows.append(dict(backbone=m, quantity="error of the user", **interval(lambda x: x, v["error of the user"])))
        rows.append(dict(backbone=m, quantity="same direction, %", **interval(lambda x: x, v["same direction"])))
        rows.append(dict(backbone=m, quantity="same direction by chance, %",
                         **interval(lambda x: x, v["same direction by chance"])))
        rows.append(dict(backbone=m, quantity="repeated error by chance",
                         **interval(lambda x: x, v["repeated error by chance"])))
        rows.append(dict(backbone=m, quantity="persistence, %", **interval(
            lambda x, y, z: 100 * x / np.sqrt(np.maximum(y * z, 1e-9)), v["repeated error"], v["within early"],
            v["within late"])))
        for k in v:
            if k.startswith("left: "):
                rows.append(dict(backbone=m, quantity=k + ", %", **interval(ratio, v[k], v["repeated error"])))
                if k != "left: OPAC":
                    rows.append(dict(backbone=m, quantity=k[6:] + " minus OPAC",
                                     **interval(lambda x: x, v[k] - v["left: OPAC"])))
        root = lambda x: np.sqrt(np.maximum(x, 0))
        own = {k[5:]: x for k, x in v.items() if k.startswith("own: ")}
        for k, x in own.items():
            rows.append(dict(backbone=m, quantity=f"own error: {k}, pp", **interval(root, x)))
            if k != "OPAC":
                rows.append(dict(backbone=m, quantity=f"own error squared: {k} minus OPAC",
                                 **interval(lambda x: x, x - own["OPAC"])))
    table = pd.DataFrame(rows)
    single = table.backbone != "mean"
    table.loc[single, "p_holm"] = table[single].groupby("quantity").p.transform(lambda p: holm(p.to_numpy()))

    bins = []
    for n, by_model in groups.items():
        with warnings.catch_warnings():                                 # users without any app in a group
            warnings.simplefilter("ignore", RuntimeWarning)
            x = np.nanmean([np.nanmean(v, 0) for v in by_model.values()], 0)
        for j in range(x.shape[1]):
            v = x[np.isfinite(x[:, j]), j]
            if len(v) >= 10:                                        # smaller groups are not reported
                q = interval(lambda z: z, v)
                bins.append(dict(method=n, low_edge=EDGES[j], high_edge=EDGES[j + 1], mean=q["value"], low=q["low"],
                                 high=q["high"], q25=np.quantile(v, .25), q75=np.quantile(v, .75), users=len(v)))
    folder = a.folder / "tables"
    folder.mkdir(exist_ok=True)
    parts = [n for n in ("corrections", "variants", "records", "only_trained_apps") if getattr(a, n)]
    name = "_".join(["errors", *parts] + ([f"least{a.least}"] if a.least != 20 else []))
    table.to_csv(folder / f"{name}.csv", index=False)
    if name == "errors":
        pd.DataFrame(bins).to_csv(folder / "errors_by_group.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
