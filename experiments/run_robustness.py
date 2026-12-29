"""Robustness analyses on the public data sets.

    ... --part records      false, missing and swapped records in the test period (Table D.2)
    ... --part transfer     weights fitted on other backbones or the other data set (Table E.2; run_opac.py first)
    ... --part long         backbones with inputs of 50, 100 and 200 openings (Fig. 5 e)
    ... --part unseen       five-fold cross-validation over users (Table C.2, Fig. C.1)
    ... --part situations   gain by session position, popularity, first use, number of records and apps

Example: python experiments/run_robustness.py --data LSApp --model GRU --seed 1 --part records"""

import numpy as np

from common import arguments, backbone_folder, load_backbone, load_data, load_log, save_results, settings, test_stages
from opac import training
from opac.alter import alter, only_users, with_records
from opac.data import build_dataset
from opac.metrics import per_user
from opac.pipeline import OPAC, BackboneOutput, score_dense
from predictors import rules

RECORDS = [("clean", 0)] + [("noise", r) for r in (.05, .1, .15, .2)] + [("missing", r) for r in (.1, .2, .3)] \
    + [("swap", r) for r in (.1, .2, .3, .5)]
LONG = (50, 100, 200)


def output_of(net, info, data, folder, device) -> BackboneOutput:
    training.save(net, info, data, folder, device)
    return BackboneOutput(data, folder)


def both(model, stage="D") -> dict:
    return {f"Backbone|{stage}": score_dense(model.data, model.data.rows(stage), model.log_backbone(stage)),
            f"OPAC|{stage}": model.score(stage)}


def with_parameters(model, data, backbone) -> OPAC:
    """The fitted weights of `model` on other records."""
    other = OPAC(data, backbone, model.s)
    other.base_params, other.correction = model.base_params, model.correction
    return other


def altered_records(a):
    data, log = load_data(a), load_log(a)
    fitted = OPAC(data, load_backbone(a, data), settings(a)).fit("C")
    net, info = training.load(data, backbone_folder(a), a.device)
    for kind, rate in RECORDS:
        changed = with_records(log, alter(log, kind, rate, a.seed, log.popularity()))
        out = output_of(net, info, changed, a.folder / "scratch" / f"{a.run}_records", a.device)
        results = both(with_parameters(fitted, changed, out))
        rows = changed.rows("D")
        results["MRU|D"] = rules.mru(changed, rows)
        save_results(a, "records", f"{a.run}_{kind}{100 * rate:g}", results, {"D": changed.user[rows]})


def transferred_weights(a):
    data = load_data(a)
    model = OPAC(data, load_backbone(a, data), settings(a))
    user = {"D": data.user[data.rows("D")]}
    sources = {f"weights of {m}": backbone_folder(a, m) for m in a.config["backbones"]}
    other = "Tsinghua" if a.data == "LSApp" else "LSApp"
    sources[f"weights from {other}"] = a.folder.parent / other / "backbones" / a.run
    results = {}
    for name, folder in sources.items():
        if (folder / "opac.json").exists():
            results[f"{name}|D"] = model.load(folder / "opac.json").score("D")
        else:
            print("missing:", folder / "opac.json")
    save_results(a, "transfer", a.run, results, user)


def long_inputs(a):
    log = load_log(a)
    for length in LONG:
        data = build_dataset(log, length)
        s = {**a.config["backbones"][a.model], "length": length}
        folder = backbone_folder(a, tag=f"_long{length}")
        net, info = training.train(data, a.model, s, a.seed, a.device, max_epochs=a.max_epochs)
        model = OPAC(data, output_of(net, info, data, folder, a.device), settings(a)).fit("C")
        save_results(a, "long", f"{a.run}_{length}", both(model), {"D": data.user[data.rows("D")]})


def unseen_users(a):
    """Backbone and weights never see the scored users. "own": with their earlier records; "zero": without any."""
    data, log = load_data(a), load_log(a)
    fold = np.random.default_rng(2026).permutation(data.n_users) % 5
    empty = with_records(log, alter(log, "zero"))
    stages = test_stages(data)
    for f in a.folds:
        held = fold == f
        net, info = training.train(data, a.model, a.config["backbones"][a.model], a.seed, a.device,
                                   max_epochs=a.max_epochs, keep_users=~held)
        folder = a.folder / "scratch" / f"{a.run}_fold{f}"
        seen = only_users(data, ~held)
        fitted = OPAC(seen, output_of(net, info, seen, folder, a.device), settings(a)).fit("C")
        overall = rules.popularity(seen)
        w = rules.tune_ngram(seen, overall=overall)
        results, user = {}, {}
        for name, source, st in (("own", data, stages), ("zero", empty, "D")):
            new = only_users(source, held)
            model = with_parameters(fitted, new, output_of(net, info, new, folder, a.device))
            for s in st:
                rows, key = new.rows(s), f"{name},{s}"
                r = both(model, s)
                r[f"MRU|{s}"], r[f"3-gram|{s}"] = rules.mru(new, rows), rules.ngram(new, rows, w, overall=overall)
                results |= {f"{k.split('|')[0]}|{key}": v for k, v in r.items()}
                user[key] = new.user[rows]
                before = np.concatenate([np.cumsum(new.is_record[u]) - new.is_record[u]
                                         for u in new.user_slices().values()])
                user[f"records,{key}"] = before[rows]                   # personal records so far (Fig. C.1)
        save_results(a, "unseen", f"{a.run}_fold{f}", results, user)


def situations(a):
    data = load_data(a)
    rows = data.rows("D")
    user, target = data.user[rows], data.next_app[rows]
    count = np.bincount(data.next_app[data.rows("P")], minlength=data.n_apps)
    order = np.argsort(-count, kind="stable")
    below = (np.cumsum(count[order]) - count[order]) / count.sum()
    tier = np.empty(data.n_apps, int)
    tier[order] = np.where(below < .5, 0, np.where(below < .8, 1, 2))
    first_use, n_records, n_apps = np.zeros(len(data.user), bool), np.zeros(data.n_users), np.zeros(data.n_users)
    current = data.current
    for u, user_rows in data.user_slices().items():
        seen = set()
        for i in user_rows.tolist():
            seen.add(int(current[i]))
            first_use[i] = int(data.next_app[i]) not in seen
            seen.add(int(data.next_app[i]))
        before = user_rows[data.stage[user_rows] < 4]
        n_records[u], n_apps[u] = len(before), len(np.unique(np.r_[current[before], data.next_app[before]]))
    scored = np.unique(user)
    third = lambda v: np.searchsorted(np.quantile(v[scored], [1 / 3, 2 / 3]), v)[user]
    groups = {"session position": (np.searchsorted([3, 6, 19], data.session_len[rows]), ("1-3", "4-6", "7-19", "20+")),
              "popularity of the opened app": (tier[target], ("top 50%", "50-80%", "rest")),
              "first use of the app": (first_use[rows].astype(int), ("used before", "new")),
              "records before D": (third(n_records), ("few", "medium", "many")),
              "number of apps": (third(n_apps), ("few", "medium", "many"))}
    r = both(OPAC(data, load_backbone(a, data), settings(a)).fit("C"))
    for name, (group, labels) in groups.items():
        for j, label in enumerate(labels):
            k = group == j
            if k.any():
                m = {n.split("|")[0]: per_user(v[k], user[k]) for n, v in r.items()}
                print(f"{name:30s} {label:12s} users {len(np.unique(user[k])):4d}  " + "  ".join(
                    f"{n} Hit@1 {v['Hit@1'].mean():.2f} log loss {v['LogLoss'].mean():.3f}" for n, v in m.items()))


PARTS = {"records": altered_records, "transfer": transferred_weights, "long": long_inputs, "unseen": unseen_users,
         "situations": situations}

if __name__ == "__main__":
    a = arguments(__doc__, part=dict(required=True, choices=PARTS), max_epochs=dict(type=int, default=100),
                  folds=dict(type=int, nargs="+", default=range(5)))
    PARTS[a.part](a)
