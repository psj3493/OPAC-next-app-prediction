"""Keeping the model itself up to date (Table 6): retraining and fine-tuning per user.

    python experiments/run_updating.py --data LSApp --model GRU --seed 1 --kinds scratch warm all last
    python experiments/run_updating.py --data LSApp --model GRU --tune        # fine-tuning settings on B

For SOI the model is retrained before D and, for the row "twice", again before E."""
from itertools import product

import numpy as np

from common import arguments, backbone_folder, load_data, save_results, test_stages
from opac.metrics import summary
from updating.finetune import LEARNING_RATES, SCHEDULES, finetune
from updating.retrain import evaluate, retrain

if __name__ == "__main__":
    a = arguments(__doc__, kinds=dict(nargs="+", default=["scratch", "warm", "all", "last"]),
                  tune=dict(action="store_true"), users=dict(type=int, help="only the first N users (trial run)"))
    data, folder = load_data(a), backbone_folder(a)
    stages = test_stages(data)
    row_user = {s: data.user[data.rows(s)] for s in stages}
    only = set(np.unique(data.user)[:a.users].tolist()) if a.users else None
    if a.tune:
        for which in ("all", "last"):
            tried = []
            for lr, (before, every) in product(LEARNING_RATES, SCHEDULES):
                r, _ = finetune(data, folder, which, lr, before, every, "B", a.seed, a.device, only)
                keep = np.isfinite(r[:, 2])
                tried.append((summary(r[keep], data.user[data.rows("B")][keep])["LogLoss"], lr, before, every))
                print(which, tried[-1], flush=True)
            print("best", which, min(tried), "in the config:", a.config["finetuning"][which][a.model])
        raise SystemExit
    for kind in a.kinds:
        results, info = {}, {}
        if kind in ("scratch", "warm"):
            net, info["D"] = retrain(data, folder, "D", kind, a.seed, a.device)
            for s in stages:
                results[f"Retraining once, {kind}|{s}"] = evaluate(net, data, s, a.device)
            if "E" in stages:
                net, info["E"] = retrain(data, folder, "E", kind, a.seed, a.device)
                results[f"Retraining twice, {kind}|E"] = evaluate(net, data, "E", a.device)
            users = row_user
        else:
            s = a.config["finetuning"][kind][a.model]
            r, info = finetune(data, folder, kind, s["lr"], s["before"], s["every"], stages, a.seed, a.device, only)
            stage = data.stage[data.rows(stages)]
            users = {}
            for st in stages:
                part = (stage == "PABCDE".index(st)) & np.isfinite(r[:, 2])
                results[f"Fine-tuning, {kind}|{st}"], users[st] = r[part], data.user[data.rows(stages)][part]
        save_results(a, "updating", f"{a.run}_{kind}", results, users, info)
