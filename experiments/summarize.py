"""Tables from the result files: means, spread over the backbones, and tests against OPAC.

    python experiments/summarize.py --data LSApp

Every value is first averaged over the samples of a user, then over the seeds, then over the users. Tests: paired
bootstrap over users with 10,000 resamples, Holm-corrected over the backbones. Written to work/<DATA>/tables/."""
import re

import numpy as np
import pandas as pd

from common import arguments, load_results
from opac.metrics import METRICS, per_user
from opac.stats import bootstrap_weights, compare, holm, is_better
from opac.swap import OLDER, SIMILAR

MAIN = ("opac", "opac_variants", "corrections", "predictors", "updating", "transfer")


def collect(folder):
    """(method, stage) -> {backbone: [{metric: value per user}, ...]} and the users of every stage."""
    values, users = {}, {}
    for f in sorted(folder.glob("*.npz")):
        name = re.match(r"(.+?)_(\d+)", f.stem)
        backbone = name[1] if name and folder.name != "predictors" else ""
        results, user = load_results(folder, f.stem)
        for key, r in results.items():
            method, stage = key.split("|")
            u = user[stage]
            if stage in users and not np.array_equal(users[stage], np.unique(u)):
                print("skipped, other users:", f.name, key)
                continue
            users[stage] = np.unique(u)
            by_backbone = values.setdefault((method, stage), {})
            by_backbone.setdefault("" if backbone == "none" else backbone, []).append(per_user(r, u))
    return {k: {b: {m: np.mean([s[m] for s in v], 0) for m in METRICS} for b, v in d.items()} for k, d in values.items()}


def table(values, reference):
    """One row per method, stage and backbone, with the comparison OPAC minus method."""
    rows = []
    for (method, stage), by_backbone in values.items():
        ours = reference.get(("OPAC", stage), {})
        weights = None
        for backbone, v in by_backbone.items():
            rows.append(dict(method=method, stage=stage, backbone=backbone, **{m: x.mean() for m, x in v.items()}))
        if method == "OPAC" and values is reference:
            continue
        pairs = [(b, by_backbone.get(b, by_backbone.get(""))) for b in ours]
        for m in METRICS:
            tests = []
            for b, v in pairs:
                if v is not None and np.isfinite(v[m]).all():
                    weights = bootstrap_weights(len(v[m])) if weights is None else weights
                    tests.append(compare(ours[b][m], v[m], weights))
            if tests:
                p = holm([t["p"] for t in tests])
                better = [is_better(m, t["diff"]) for t in tests]
                rows.append(dict(method=method, stage=stage, backbone=f"OPAC better/worse, {m}",
                                 **{m: float(sum(t["diff"] for t in tests) / len(tests))},
                                 better=sum(b and q < .05 for b, q in zip(better, p)),
                                 worse=sum(not b and q < .05 for b, q in zip(better, p)), tests=len(tests)))
    return pd.DataFrame(rows)


def short(t):
    """Mean and standard deviation over the backbones."""
    t = t[~t.backbone.str.startswith("OPAC better")]
    g = t.groupby(["stage", "method"], sort=False)[list(METRICS)]
    return g.mean().join(g.std().add_suffix(" sd")).join(g.size().rename("backbones"))


def sensitivity(folder):
    rows = []
    for (method, _), by_backbone in collect(folder).items():
        setting, _, value = method.split(",")[0].partition("=")
        rows += [dict(setting=setting, value=value, backbone=b, **{m: x.mean() for m, x in v.items()})
                 for b, v in by_backbone.items()]
    return pd.DataFrame(rows).groupby(["setting", "value"], sort=False)[list(METRICS)].mean().reset_index()


def altered(folder):
    rows = []
    for f in sorted(folder.glob("*.npz")):
        model, seed, kind, rate = re.match(r"(.+?)_(\d+)_?([a-z]*)([\d.]+)$", f.stem).groups()
        results, user = load_results(folder, f.stem)
        rows += [dict(backbone=model, seed=seed, kind=kind or "length", rate=float(rate), method=k.split("|")[0],
                      **{m: x.mean() for m, x in per_user(r, user["D"]).items()}) for k, r in results.items()]
    return pd.DataFrame(rows).groupby(["kind", "rate", "method"], sort=False)[list(METRICS)].mean().reset_index()


def gain_kept(values):
    """Table 3: part of the gain of OPAC over the backbone that remains with other records, and the test of the user's
    own older records against those of the most similar user."""
    rows = []
    for (method, stage), v in values.items():
        if method in ("Backbone", "OPAC"):
            continue
        for m in ("Hit@1", "LogLoss"):
            alone, ours, x = (np.mean([b[m] for b in values[k, stage].values()], 0).mean()
                              for k in ("Backbone", "OPAC", method))
            rows.append(dict(method=method, stage=stage, metric=m, value=x, kept_pct=100 * (x - alone) / (ours - alone)))
    for stage in dict.fromkeys(s for _, s in values):
        if (OLDER, stage) in values and (SIMILAR, stage) in values:
            one, two = values[OLDER, stage], values[SIMILAR, stage]
            weights = bootstrap_weights(len(next(iter(one.values()))["LogLoss"]))
            for m in ("Hit@1", "LogLoss"):
                tests = [compare(one[b][m], two[b][m], weights) for b in one]
                p = holm([t["p"] for t in tests])
                rows.append(dict(method=f"{OLDER} against {SIMILAR}", stage=stage, metric=m,
                                 value=np.mean([t["diff"] for t in tests]),
                                 better=sum(is_better(m, t["diff"]) and q < .05 for t, q in zip(tests, p)),
                                 tests=len(tests)))
    return pd.DataFrame(rows)


def unseen(folder):
    """Table C.2, and Hit@1 by the number of personal records for users who start without any (Fig. C.1)."""
    parts = {}
    for f in sorted(folder.glob("*_fold*.npz")):
        results, user = load_results(folder, f.stem)
        run = f.stem.split("_fold")[0]
        for key, r in results.items():
            method, condition = key.split("|")
            parts.setdefault((run, method, condition), []).append((r, user[condition], user["records," + condition]))
    rows, by_records = [], []
    edges, names = [0, 10, 20, 50, 100, np.inf], ("0-9", "10-19", "20-49", "50-99", "100+")
    for (run, method, condition), v in parts.items():
        r, u, n = (np.concatenate(x) for x in zip(*v))
        rows.append(dict(method=method, condition=condition, **{m: x.mean() for m, x in per_user(r, u).items()}))
        if condition == "zero,D":
            for low, high, name in zip(edges, edges[1:], names):
                k = (n >= low) & (n < high)
                if k.any():
                    by_records.append(dict(method=method, records=name, users=len(np.unique(u[k])),
                                           **{"Hit@1": per_user(r[k], u[k])["Hit@1"].mean()}))
    mean = lambda x, keys: pd.DataFrame(x).groupby(keys, sort=False).mean().reset_index()
    return mean(rows, ["condition", "method"]), mean(by_records, ["records", "method"])


if __name__ == "__main__":
    a = arguments(__doc__, model=False)
    source, out = a.folder / "results", a.folder / "tables"
    out.mkdir(exist_ok=True)
    reference = collect(source / "opac")
    for name in (*MAIN, *sorted(f.name for f in source.glob("opac_window*"))):
        if (source / name).exists():
            t = table(reference if name == "opac" else collect(source / name), reference)
            t.to_csv(out / f"{name}.csv", index=False)
            print(f"\n## {name}\n", short(t)[["Hit@1", "Hit@5", "LogLoss", "backbones"]].round(3).to_string())
    if (source / "record_swap").exists():                          # its own OPAC row: some users are left out
        values = collect(source / "record_swap")
        table(values, values).to_csv(out / "record_swap.csv", index=False)
        t = gain_kept(values)
        t.to_csv(out / "record_swap_kept.csv", index=False)
        print("\n## record_swap\n", t.round(3).to_string())
    for name, make in (("sensitivity", sensitivity), ("records", altered), ("long", altered)):
        if (source / name).exists():
            t = make(source / name)
            t.to_csv(out / f"{name}.csv", index=False)
            print(f"\n## {name}\n", t.round(3).to_string())
    if (source / "unseen").exists():
        for name, t in zip(("unseen", "unseen_by_records"), unseen(source / "unseen")):
            t.to_csv(out / f"{name}.csv", index=False)
            print(f"\n## {name}\n", t.round(3).to_string())
