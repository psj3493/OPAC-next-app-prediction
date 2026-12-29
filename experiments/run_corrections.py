"""Other corrections on the same frozen backbone (Table 4): temperature, kNN-LM, Adaptive and Robust kNN-MT, RELAY, ReAd.

    python experiments/run_corrections.py --data LSApp --model GRU --seed 1
    python experiments/run_corrections.py --data LSApp --model GRU --tune        # settings on B (seed 1)"""
import json

from common import arguments, by_stage, load_backbone, load_data, save_results, test_stages
from corrections.common import Frozen
from corrections.methods import METHODS, evaluate, fit, tune

if __name__ == "__main__":
    a = arguments(__doc__, methods=dict(nargs="+", default=METHODS), tune=dict(action="store_true"))
    data = load_data(a)
    stages = test_stages(data)
    frozen = Frozen(data, load_backbone(a, data), a.device)
    chosen = a.config["corrections"][a.model]
    if a.tune:
        for m in a.methods:
            if m != "Temperature":
                print(json.dumps({m: tune(m, frozen)}), "in the config:", chosen[m], flush=True)
        raise SystemExit
    results = {}
    for m in a.methods:
        predict = fit(m, frozen, chosen.get(m, {}))
        results[m] = {s: evaluate(frozen, predict, s) for s in stages}
    save_results(a, "corrections", a.run, by_stage(results), {s: data.user[data.rows(s)] for s in stages})
