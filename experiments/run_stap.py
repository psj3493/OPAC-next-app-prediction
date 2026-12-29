"""STAP, an app predictor without a backbone. Needs a GPU for the training.

    python experiments/run_stap.py --data LSApp --tune          chooses context and batch size on B (seed 1)
    python experiments/run_stap.py --data LSApp                 trains three seeds, calibrates on C, scores the test part

Without --tune the settings of configs/ are used, or those that --tune has written to the work folder."""
import json

import torch

from common import arguments, load_data, load_log, save_results, test_stages
from predictors.stap.model import STAP
from predictors.stap.stap import BATCHES, CONTEXTS, app_scores, calibrate, evaluate, overall_shares, train


def trained(a, data, log, context, batch_tokens, seed):
    folder = a.folder / "stap" / f"{context}_{batch_tokens}_{seed}"
    if not (folder / "info.json").exists():
        net, info = train(data, log, context, batch_tokens, seed, a.device, a.max_epochs)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), folder / "model.pt")
        (folder / "info.json").write_text(json.dumps(info, indent=1))
    net = STAP()
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return net.to(a.device).eval()


if __name__ == "__main__":
    a = arguments(__doc__, model=False, tune=dict(action="store_true"), seeds=dict(nargs="+", type=int),
                  max_epochs=dict(type=int, default=20000), device=dict(default="cuda"))
    data, log, chosen = load_data(a), load_log(a), a.folder / "stap" / "chosen.json"
    if a.tune:
        weights, loss = data.weights(data.rows("B")), {}
        for batch_tokens in BATCHES:
            for context in CONTEXTS:
                net = trained(a, data, log, context, batch_tokens, 1)
                r = evaluate(data, "B", app_scores(net, data, log, "B", context, batch_tokens, a.device),
                             overall_shares(data, "PA"))
                loss[context, batch_tokens] = weights @ r[:, 2]
                print(f"context {context}, batch {batch_tokens}: log loss on B {loss[context, batch_tokens]:.4f}")
        context, batch_tokens = min(loss, key=loss.get)
        chosen.write_text(json.dumps(dict(context=context, batch_tokens=batch_tokens)))
        raise SystemExit
    s = a.config["predictors"]["STAP"] or (json.loads(chosen.read_text()) if chosen.exists() else None)
    if s is None:
        raise SystemExit("no settings for this data set yet: run with --tune first")
    seeds = a.seeds or a.config["seeds"]
    nets = {i: trained(a, data, log, s["context"], s["batch_tokens"], i) for i in seeds}
    scores = lambda i, stage: app_scores(nets[i], data, log, stage, s["context"], s["batch_tokens"], a.device)
    final = calibrate(data, [scores(i, "C") for i in seeds])
    shares, stages = overall_shares(data, "PABC"), test_stages(data)
    for i in seeds:
        results = {f"STAP|{t}": evaluate(data, t, scores(i, t), shares, **final) for t in stages}
        save_results(a, "predictors", f"STAP_{i}", results, {t: data.user[data.rows(t)] for t in stages}, final)
