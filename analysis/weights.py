"""What the learned weights rely on (Section 4.4.3, Figs. 6 and E.1).

    python analysis/weights.py --data LSApp [--models ...] [--seeds ...]             sizes of the four usage patterns
    python analysis/weights.py --data LSApp --help-per-user                          Shapley split per user (Fig. E.1)
    python analysis/weights.py --data SOI --periods                                  weights fitted again per week

Size of a pattern: root mean square difference between the candidates of one moment of its weights times evidence.
The base probability mixes three sources, so its weight is divided: the backbone part counts as "backbone" (Base), the
part from the opening counts as usual favorites and the part from the switch records as usual order."""
from __future__ import annotations

import sys
from itertools import product
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "experiments")]

from common import arguments, load_backbone, load_data, settings        # noqa: E402
from opac.correction import Correction, cues, offsets, softmax          # noqa: E402
from opac.data import user_weights                                      # noqa: E402
from opac.evidence import chunks                                        # noqa: E402
from opac.pipeline import OPAC                                          # noqa: E402

PATTERNS = ("usual order", "going back", "usual favorites", "similar moments")
PERIODS = {"before": (12, 14), "week 3": (19, 21), "week 4": (26, 28), "week 5": (33, 35)}      # study days
MIN_PREDICTIONS = 30


def raw_weights(c: Correction) -> dict[str, float]:
    return dict(zip(c.names, c.weights[:-1] / c.std))


def base_factor(w) -> float:
    """Total weight of log p~: the two cues that compare with it subtract it."""
    return w["log_base"] + 1 - w["triple_vs_base"] - w["switch_vs_base"]


class Spread:
    """Differences between the candidates in the reference data, and how log p~ responds to its two parts."""

    def __init__(self, e, params):
        x, self.names = cues(e)
        extra = np.stack([e.backbone, np.log(np.exp(e.log_count.astype(float)) + .75)], -1)
        weight, d = user_weights(e.user), x.shape[2] + 2
        self.params, self.cov = params, np.zeros((d, d))
        for z in chunks(len(x)):
            ok = e.ok[z][..., None]
            v = np.concatenate([x[z], extra[z]], -1).astype(float) * ok
            n = ok.sum(1)
            v -= v.sum(1, keepdims=True) / n[:, None] * ok
            self.cov += np.einsum("ncp,ncq,n->pq", v, v, weight[z] / n[:, 0], optimize=True)
        from_switches = np.clip(params[2] * e.switch / e.base, 0, 1)
        mean = lambda v: float(weight @ ((v * e.ok).sum(1) / e.ok.sum(1)))
        self.response = [[mean(part * f) for f in (1.0, e.base, e.top_prob[:, None])]
                         for part in (1 - from_switches, from_switches)]

    def sizes(self, c: Correction) -> dict[str, float]:
        w, (g1, g2, _) = raw_weights(c), self.params
        place = {n: i for i, n in enumerate(self.names)}
        place["backbone"], place["openings"] = len(self.names), len(self.names) + 1
        opening, switch = (base_factor(w) * r[0] + w["base"] * r[1] + w["top_x_log_base"] * r[2] for r in self.response)

        def size(weights):
            v = np.zeros(len(self.cov))
            for name, value in weights.items():
                v[place[name]] = value
            return float(np.sqrt(v @ self.cov @ v))

        signed = lambda name, value: np.sign(value) * size({name: value})
        return {"backbone_size": signed("backbone", opening * g1),
                "usual favorites": signed("openings", opening * g2 + w["log_count"]),
                "usual order": size({"log_switch": w["log_switch"] + w["switch_vs_base"] + switch,
                                     "log_triple": w["log_triple"] + w["triple_vs_base"]}),
                "going back": signed("recency", -w["recency"]),            # few openings ago = strong evidence
                "similar moments": size({n: v for n, v in w.items() if n.startswith(("memory_", "vote_"))})}


def help_per_user(model: OPAC, stage="D") -> pd.DataFrame:
    """Shapley split of log P(opened app) among the four patterns, mean per user; backbone and constants are fixed."""
    data, c, e = model.data, model.correction, model.evidence(stage)
    w, (g1, g2, alpha) = raw_weights(c), model.base_params
    x, names = cues(e)
    at = {n: x[..., i].astype(float) for i, n in enumerate(names)}
    standard = Correction.design(x, e.ok, c.mean, c.std)
    memory = [i for i, n in enumerate(names) if n.startswith(("memory_", "vote_"))]
    n, W = e.ok.shape
    out = np.full((n, 4), np.nan)
    log_backbone, (log_count, switch) = model.log_backbone(stage), model.statistics(stage)
    current, target = data.current[data.rows(stage)], e.choice
    three, four = list(product((0, 1), repeat=3)), list(product((0, 1), repeat=4))
    for z in chunks(n, 512):
        r = np.arange(len(e.user[z]))
        lb, lc, sw = (v[z].astype(float) for v in (log_backbone, log_count, switch))
        value = {}
        for backbone, openings, order in three:              # weight times log p~ if only some sources are there
            s = g1 * lb * backbone + g2 * lc * openings
            s[r, current[z]] = -1000
            p = softmax(s)[0]
            p = (1 - alpha) * p + alpha * sw if order else p
            p = np.take_along_axis(p, e.ids[z], 1).clip(1e-12)
            value[backbone, openings, order] = (
                (base_factor(w) + w["top_x_log_base"] * e.top_prob[z][:, None]) * np.log(p) + w["base"] * p)
        source = np.zeros((3, len(r), W))
        for i in range(3):
            for s in three:
                if s[i]:
                    less = s[:i] + (0,) + s[i + 1:]
                    source[i] += (value[s] - value[less]) * (1 / 3, 1 / 6, 1 / 3)[sum(less)]
        part = {"usual favorites": source[1] + w["log_count"] * at["log_count"][z],
                "usual order": source[2] + (w["log_switch"] + w["switch_vs_base"]) * at["log_switch"][z]
                + (w["log_triple"] + w["triple_vs_base"]) * at["log_triple"][z],
                "going back": w["recency"] * at["recency"][z],
                "similar moments": standard[z][..., memory].astype(float) @ c.weights[memory]}
        total = offsets(e.take(z))[:, :W] + standard[z].astype(float) @ c.weights
        fixed = total - sum(part.values())
        hit, j = target[z] < W, np.minimum(target[z], W - 1)
        log_p = {}
        for s in four:
            k = fixed + sum(part[p] for p, use in zip(PATTERNS, s) if use)
            log_p[s] = softmax(np.where(e.ok[z], k, -1e8))[1][r, j]
        for i in range(4):
            h = np.zeros(len(r))
            for s in four:
                if s[i]:
                    less = s[:i] + (0,) + s[i + 1:]
                    h += (log_p[s] - log_p[less]) * factorial(sum(less)) * factorial(3 - sum(less)) / 24
            out[z, i] = np.where(hit, h, np.nan)
    return pd.DataFrame(out, columns=PATTERNS).groupby(e.user).mean()


def by_period(model: OPAC, first_day: np.ndarray) -> list[dict]:
    """Weights fitted again on three days before the intervention and three days in each of weeks 3 to 5, with the
    base probability and the scaling of the cues as in the frozen OPAC."""
    data, parts, users = model.data, {}, None
    for name, (first, last) in PERIODS.items():
        chosen = []
        for stage in "CD" if name == "before" else "E":
            rows = data.rows(stage)
            day = data.time[rows] // 86400 - first_day[data.user[rows]] + 1
            chosen.append(model.evidence(stage).take((day >= first) & (day <= last)))
        parts[name] = chosen
        u, n = np.unique(np.concatenate([e.user for e in chosen]), return_counts=True)
        users = set(u[n >= MIN_PREDICTIONS]) & (users if users is not None else set(u))
    joined = {}
    for name, chosen in parts.items():
        e = type(chosen[0])(**{k: np.concatenate([getattr(c, k) for c in chosen]) for k in chosen[0].__dict__})
        joined[name] = e.take(np.isin(e.user, list(users)))
    spread, c = Spread(joined["before"], model.base_params), model.correction
    return [dict(period=name, users=len(users),
                 **spread.sizes(Correction.fit(e, l2=model.s.l2, scaling=(c.mean, c.std)))) for name, e in joined.items()]


if __name__ == "__main__":
    a = arguments(__doc__, model=False, models=dict(nargs="+"), seeds=dict(nargs="+", type=int, default=[1, 2, 3]),
                  help_per_user=dict(action="store_true"), periods=dict(action="store_true"))
    data, sizes, helped = load_data(a), [], []
    for a.model in a.models or a.config["backbones"]:
        for a.seed in a.seeds:
            model = OPAC(data, load_backbone(a, data), settings(a)).fit("C")
            who = dict(data=a.data, backbone=a.model, seed=a.seed)
            if a.periods:
                sizes += [{**who, **r} for r in by_period(model, np.load(a.folder / "first_day.npy"))]
            elif a.help_per_user:
                helped.append(help_per_user(model))
            else:
                sizes.append({**who, "period": "all",
                              **Spread(model.evidence("C"), model.base_params).sizes(model.correction)})
            print("done", a.data, a.model, a.seed, flush=True)
    folder = a.folder / "tables"
    folder.mkdir(exist_ok=True)
    if helped:
        h = sum(helped) / len(helped)                                     # one row per user, never written to disk
        best = h.idxmax(axis=1).value_counts(normalize=True)
        table = pd.DataFrame({"mean": h.mean(), "q25": h.quantile(.25), "q75": h.quantile(.75),
                              "rise_pct": 100 * (np.exp(h.mean()) - 1), "best_for_pct": 100 * best}).fillna(0)
        table.assign(users=len(h)).rename_axis("pattern").to_csv(folder / "weights_help.csv")
    else:
        t = pd.DataFrame(sizes)
        table = t.groupby(["data", "period", "backbone"], sort=False).mean(numeric_only=True).drop(columns="seed")
        table.reset_index().to_csv(folder / f"weights{'_by_period' if a.periods else ''}.csv", index=False)
    print(table.round(3).to_string())
