"""Data figures of the paper from the tables in work/<DATA>/tables/.

    python figures/make_figures.py [--work work] [--out figures/out] [--only errors weights]

A figure is drawn for the data sets whose tables exist. Which script writes which table: docs/EXPERIMENTS.md."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from style import BROWN, GREEN, RED, SLATE, TEAL, TITLE, name_panels, panels, save

DATA = ("LSApp", "Tsinghua", "SOI")
MARK = {"LSApp": (TEAL, "o"), "Tsinghua": (BROWN, "s"), "SOI": (GREEN, "^")}


class Tables:
    def __init__(self, work):
        self.work = Path(work)

    def __call__(self, name, data):
        path = self.work / data / "tables" / f"{name}.csv"
        return pd.read_csv(path) if path.exists() else None

    def of(self, name, data=DATA) -> dict[str, pd.DataFrame]:
        return {d: t for d in data if (t := self(name, d)) is not None}


def chains_public(tables, out):
    """Fig. 2 b, c: app-chain distance by the number of days between two days."""
    t = tables.of("chains", ("LSApp", "Tsinghua"))
    fig, ax = panels(len(t), 5.4)
    for a, (d, x) in zip(ax, t.items()):
        a.fill_between(x.days_apart, x.low, x.high, color=MARK[d][0], alpha=.18, lw=0)
        a.plot(x.days_apart, x["mean"], color=MARK[d][0], marker=MARK[d][1])
        a.set(xlabel="Days apart", ylim=(0, None))
        a.grid(True)
    ax[0].set_ylabel(r"App-chain distance ($\times10^{-3}$)")
    name_panels(ax, map(TITLE.get, t))
    save(fig, out)


def soi_change(tables, out):
    """Fig. 3: daily use, app-chain distance from week 1, and its division between app categories."""
    use, spread, part = (tables(n, "SOI") for n in ("daily_use", "chains", "chains_by_category"))
    fig, ax = panels(3, 7.5, 2.9, width_ratios=[1.3, 1, 1.2])
    for days, color, marker, label in ((use[use.day <= 14], TEAL, "o", "Before"), (use[use.day > 14], BROWN, "s", "During")):
        ax[0].plot(days.day, days["mean"], color=color, marker=marker, ms=3, label=label)
    ax[0].axvline(14.5, color="k", lw=.8, ls="--")
    ax[0].set(xlabel="Study day", ylabel="Daily use (min)")
    ax[0].legend()
    for r in spread.itertuples():
        c = TEAL if r.week == 2 else BROWN
        ax[1].bxp([dict(med=r.q50, q1=r.q25, q3=r.q75, whislo=r.q10, whishi=r.q90, mean=r.mean, fliers=[])],
                  positions=[r.week], widths=.5, showmeans=True, showfliers=False, boxprops=dict(color=c),
                  whiskerprops=dict(color=c), capprops=dict(color=c), medianprops=dict(color=c),
                  meanprops=dict(marker="D", mfc=c, mec=c, ms=3.6))
    ax[1].axvline(2.5, color="k", lw=.8, ls="--")
    ax[1].set(xlabel="Study week", ylabel=r"App-chain distance from week 1 ($\times10^{-3}$)")
    for a in ax[:2]:
        a.grid(True)
    z = part[part.category != "other"].pivot(index="category", columns="week", values="mean").sort_values(5, ascending=False)
    image = ax[2].imshow(z, aspect="auto", cmap="YlGnBu", vmin=0)
    ax[2].set_xticks(range(z.shape[1]), z.columns)
    ax[2].set_yticks(range(len(z)), z.index, fontsize=7.5)
    for (i, j), v in np.ndenumerate(z.to_numpy()):
        ax[2].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="w" if v > .6 * z.max(axis=None) else "k")
    ax[2].set_xlabel("Study week")
    fig.colorbar(image, ax=ax[2], shrink=.8)
    name_panels(ax, ("Daily use", "Distance", "Division by category"))
    save(fig, out)


def errors(tables, out):
    """Fig. 4: later error of an app by its earlier error."""
    t = tables.of("errors_by_group")
    fig, ax = panels(len(t), 2.5 * len(t), 2.9, sharey=True)
    style = {"Backbone": (SLATE, "s"), "One correction for all users": (BROWN, "^"), "OPAC": (TEAL, "o")}
    number = lambda v: f"{v:g}".replace("-", "\u2212")
    for a, (d, x) in zip(ax, t.items()):
        groups = sorted(set(zip(x.low_edge, x.high_edge)))
        for i, (m, (c, k)) in enumerate(style.items()):
            y = x[x.method == m].sort_values("low_edge")
            at = np.array([groups.index(g) for g in zip(y.low_edge, y.high_edge)]) + (i - 1) * .12
            if m == "Backbone":
                a.fill_between(at, y.q25, y.q75, color=c, alpha=.16, lw=0)
            a.errorbar(at, y["mean"], [y["mean"] - y.low, y.high - y["mean"]], color=c, marker=k, capsize=1.5, elinewidth=.8,
                       label=m)
        a.axhline(0, color="k", lw=.7, ls="--")
        a.set_xticks(range(len(groups)), [f"<{number(q)}" if np.isinf(p) else f">{number(p)}" if np.isinf(q)
                                          else f"{number(p)} to {number(q)}" for p, q in groups], rotation=45, fontsize=7)
        a.set_xlabel("Earlier error of the backbone (pp)")
        a.grid(axis="y")
    ax[0].set_ylabel("Later error (pp)")
    ax[0].legend(loc="upper left", fontsize=7)
    name_panels(ax, map(TITLE.get, t))
    save(fig, out)


def weeks(tables, out):
    """Fig. 7: log loss in SOI by week and by the change in app chains; markers = means, bars = range of backbones."""
    lines = (("OPAC", ["OPAC"], TEAL, "o"), ("w/o Online update", ["w/o online update"], BROWN, "s"),
             ("Retraining (twice)", ["Retraining twice, scratch"], GREEN, "v"), ("Backbone", ["Backbone"], SLATE, "^"),
             ("kNN methods", ["kNN-LM", "Adaptive kNN-MT", "Robust kNN-MT"], RED, "d"))
    fig, ax = panels(2, 7.2, 3.1, sharey=True, width_ratios=[1.8, 1])
    for a, name, column, ticks, label in (
            (ax[0], "by_week", "period", ["before", "week 3", "week 4", "week 5"], "Study week"),
            (ax[1], "by_change", "change", ["little", "much"], "App-chain change in the week")):
        t = tables(name, "SOI")
        for j, (n, methods, c, k) in enumerate(lines):
            g = t[t.method.isin(methods)].groupby(column).log_loss.agg(["mean", "min", "max"]).loc[ticks]
            a.errorbar(np.arange(len(ticks)) + (j - 2) * .06, g["mean"], [g["mean"] - g["min"], g["max"] - g["mean"]],
                       color=c, marker=k, capsize=2, elinewidth=.8, label=n)
        a.set_xticks(range(len(ticks)), [x.replace("week ", "").capitalize() for x in ticks])
        a.set_xlabel(label)
        a.grid(axis="y")
    ax[0].axvline(.5, color="k", lw=.8, ls="--")
    ax[0].set_ylabel("Log loss")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    name_panels(ax, ("By week", "By amount of change"))
    save(fig, out)


def sensitivity(tables, out):
    """Fig. 5: settings of OPAC on development data, and longer inputs of the backbones."""
    parts = (("n_similar", ["5", "10", "20", "40"], "Similar moments"),
             ("n_candidates", ["5", "10", "20", "30"], "Candidates"),
             ("l2", ["5e-06", "1.5e-05", "5e-05", "0.00015", "0.0005"], r"L2 strength ($\times10^{-5}$)"),
             ("users", ["0.05", "0.1", "0.25", "0.5", "1"], "Users for the weights (%)"))
    defaults = {"n_similar": "20", "n_candidates": "20", "l2": "5e-05", "users": "1"}
    t, long, main = tables.of("sensitivity"), tables.of("long"), tables.of("opac")
    fig, ax = panels(5 if long else 4, 9.5, 2.6)
    for a, (setting, values, label) in zip(ax, parts):
        for d, x in t.items():
            x = x.astype({"value": str})
            loss = {f"{float(v):g}": y for v, y in x[x.setting == setting][["value", "LogLoss"]].to_numpy()}
            loss[defaults[setting]] = x[x.setting == "default"].LogLoss.iloc[0]
            a.plot(range(len(values)), [loss[v] for v in values], color=MARK[d][0], marker=MARK[d][1], label=TITLE[d])
        scale = {"l2": 1e5, "users": 100}.get(setting)
        a.set_xticks(range(len(values)), [f"{float(v) * scale:g}" if scale else v for v in values])
        a.axvline(values.index(defaults[setting]), color="k", lw=.7, ls=":")
        a.set_xlabel(label)
        a.grid(True)
    for d, x in long.items():
        tuned = main[d][(main[d].stage == "D") & ~main[d].backbone.fillna("").str.startswith("OPAC better")]
        for m, face, line in (("Backbone", "white", "--"), ("OPAC", MARK[d][0], "-")):
            y = [tuned[tuned.method == m].LogLoss.mean(), *x[x.method == m].sort_values("rate").LogLoss]
            ax[4].plot(range(len(y)), y, color=MARK[d][0], marker=MARK[d][1], mfc=face, ls=line)
        ax[4].set_xticks(range(4), ["Tuned", "50", "100", "200"])
        ax[4].set_xlabel("Input length (openings)")
        ax[4].grid(True)
    ax[0].set_ylabel("Log loss")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save(fig, out)


PATTERNS = (("usual order", "Usual order"), ("going back", "Going back"), ("usual favorites", "Usual favorites"),
            ("similar moments", "Similar moments"))


def weights(tables, out):
    """Fig. 6: size of the usage patterns relative to the backbone part (Base = 1)."""
    t = tables.of("weights", ("LSApp", "Tsinghua"))
    if (soi := tables("weights_by_period", "SOI")) is not None:
        t["SOI"] = soi
    fig, ax = panels(len(t), 7.2, 3, sharey=True)
    colors = (TEAL, "#E2BFA3", "#CC8A5C", BROWN)
    for a, (d, x) in zip(ax, t.items()):
        periods = list(dict.fromkeys(x.period))
        for j, (p, c) in enumerate(zip(periods, colors)):
            g = x[x.period == p]
            for y, (k, _) in enumerate(PATTERNS):
                at = y + (j - (len(periods) - 1) / 2) * .2
                each = g[k] / g.backbone_size
                a.plot(each, [at] * len(each), color=c, marker="o", ms=2.6, mfc="white", lw=1)
                a.plot(g[k].mean() / g.backbone_size.mean(), at, color=c, marker="o", ms=6, mec="k", mew=.6, ls="",
                       label=p.capitalize() if y == 0 and len(periods) > 1 else None)
        a.axvline(1, color="k", lw=.8, ls="--")
        a.set_yticks(range(4), [n for _, n in PATTERNS])
        a.set_xlabel("Weight relative to Base")
        a.grid(axis="x")
        if len(periods) > 1:
            a.legend(fontsize=7)
    ax[0].invert_yaxis()
    name_panels(ax, map(TITLE.get, t))
    save(fig, out)


def new_users(tables, out):
    """Fig. C.1: Hit@1 by the number of personal records, users who start without any."""
    t = tables.of("unseen_by_records", ("LSApp", "Tsinghua"))
    fig, ax = panels(len(t), 6.4, sharey=True)
    for a, (d, x) in zip(ax, t.items()):
        for m, c, k in (("OPAC", TEAL, "o"), ("MRU", BROWN, "s"), ("Backbone", SLATE, "^")):
            y = x[x.method == m]
            a.plot(y.records.str.replace("-", "\u2013"), y["Hit@1"], color=c, marker=k, label=m)
        a.set_xlabel("Personal usage records so far")
        a.grid(True)
    ax[0].set_ylabel("Hit@1 (%)")
    ax[0].legend()
    name_panels(ax, map(TITLE.get, t))
    save(fig, out)


def pattern_help(tables, out):
    """Fig. E.1: rise in the probability of the opened app by usage pattern, and the most helpful pattern."""
    t = tables.of("weights_help")
    colors = ("#74AFC1", "#DDA77F", "#C5C9CE", "#A9C49B")
    fig, ax = panels(len(t) + 1, 2.4 * (len(t) + 1), 3)
    rise = lambda v: 100 * (np.exp(v) - 1)
    for i, (d, x) in enumerate(t.items()):
        x, bottom = x.set_index("pattern"), 0
        for y, ((k, name), c) in enumerate(zip(PATTERNS, colors)):
            r = x.loc[k]
            ax[i].barh(y, rise(r["mean"]), .56, color=c, edgecolor="k", lw=.6)
            ax[i].plot(rise(np.array([r.q25, r.q75])), [y, y], color="k", lw=1.1)
            ax[-1].bar(i, r.best_for_pct, .62, bottom=bottom, color=c, edgecolor="k", lw=.6, label=name if i == 0 else None)
            bottom += r.best_for_pct
        ax[i].set_yticks(range(4), [n for _, n in PATTERNS] if i == 0 else [""] * 4)
        ax[i].invert_yaxis()
        ax[i].set_xlabel("Rise in probability (%)")
        ax[i].grid(axis="x")
    ax[-1].set_xticks(range(len(t)), t)
    ax[-1].set_ylabel("Users (%)")
    ax[-1].set_ylim(0, 150)
    ax[-1].legend(ncol=2, fontsize=6.5)
    name_panels(ax, [*map(TITLE.get, t), "Most helpful pattern"])
    save(fig, out)


FIGURES = {"chains_public": (chains_public, "chains", "LSApp"), "soi_change": (soi_change, "chains", "SOI"),
           "errors": (errors, "errors_by_group", None), "weeks": (weeks, "by_week", "SOI"),
           "sensitivity": (sensitivity, "sensitivity", None), "weights": (weights, "weights", None),
           "new_users": (new_users, "unseen_by_records", None), "pattern_help": (pattern_help, "weights_help", None)}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default="work")
    p.add_argument("--out", default="figures/out")
    p.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    a = p.parse_args()
    tables = Tables(a.work)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name in a.only:
        draw, needed, data = FIGURES[name]
        if tables.of(needed, (data,) if data else DATA):
            draw(tables, Path(a.out) / name)
        else:
            print("no tables for", name)
