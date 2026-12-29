"""Step 3: OPAC on a frozen backbone, with the ablation study (Tables 2, 5, C.5 and D.1).

    python experiments/run_opac.py --data LSApp --model GRU --seed 1 [--ablation] [--combiners]"""
from common import (arguments, backbone_folder, by_stage, load_backbone, load_data, save_results, settings,
                    test_stages)
from opac.combiners import LinearMixture, tune
from opac.correction import score_candidates
from opac.pipeline import OPAC, SOURCES, PopularityOutput, ablations, score_dense


def other_combiners(model, stages, kinds=("neural network", "boosting")):
    """The same evidence combined by a linear mixture, a neural network or boosted trees."""
    fit, tuning, info = model.evidence("C"), None, {}
    makers = {"linear mixture": LinearMixture(),
              "linear mixture without base": LinearMixture([s for s in SOURCES if s != "base"])}
    for kind in kinds:
        if tuning is None:
            other = OPAC(model.data, model.backbone, model.s, model.cache).fit_base("B")
            tuning = other.evidence("B")
        makers[kind], info[kind] = tune(kind, tuning)
    makers = {k: m.fit(fit) for k, m in makers.items()}
    return {k: {s: score_candidates(model.evidence(s), m.predict(model.evidence(s))) for s in stages}
            for k, m in makers.items()}, info


if __name__ == "__main__":
    a = arguments(__doc__, ablation=dict(action="store_true"), combiners=dict(action="store_true"),
                  window=dict(type=int, default=None, help="latest switches only; default: all recorded switches"))
    data, stages, info = load_data(a), None, {}
    stages = test_stages(data)
    user = {s: data.user[data.rows(s)] for s in stages}
    if a.model == "none":                                   # ablation "w/o neural backbone"
        model = OPAC(data, PopularityOutput(data), settings(a, window=a.window)).fit("C")
        results = {"w/o neural backbone": {s: model.score(s) for s in stages}}
        save_results(a, "opac", "none", by_stage(results), user)
        raise SystemExit
    backbone, cache = load_backbone(a, data), {}
    model = OPAC(data, backbone, settings(a, window=a.window), cache).fit("C")
    model.save(backbone_folder(a) / ("opac.json" if a.window is None else f"opac_{a.window}.json"))
    results = {"Backbone": {s: score_dense(data, data.rows(s), model.log_backbone(s)) for s in stages},
               "OPAC": {s: model.score(s) for s in stages}}
    if a.ablation:
        results |= ablations(data, backbone, evaluate=stages, cache=cache)
    if a.combiners:
        more, info = other_combiners(model, stages)
        results |= more
    name = "opac" if a.window is None else f"opac_window{a.window}"
    if a.ablation or a.combiners:
        name += "_variants"
    save_results(a, name, a.run, by_stage(results), user, info)
