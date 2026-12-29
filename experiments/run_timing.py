"""Time and storage of OPAC on one CPU thread, one prediction at a time (Table 6).

    python experiments/run_timing.py --data LSApp --model GRU --seed 1

Correction and record update are timed separately; the backbone runs beforehand and is timed on its own."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

from time import perf_counter                                           # noqa: E402

import numpy as np                                                      # noqa: E402

from common import arguments, backbone_folder, load_backbone, load_data, settings     # noqa: E402
from opac.online import Moment, OnlineOPAC                              # noqa: E402
from opac.pipeline import OPAC                                          # noqa: E402

if __name__ == "__main__":
    import torch

    from opac import backbones, training

    a = arguments(__doc__, users=dict(type=int, default=30), per_user=dict(type=int, default=40))
    torch.set_num_threads(1)
    data = load_data(a)
    backbone = load_backbone(a, data)
    model = OPAC(data, backbone, settings(a)).fit("C")
    net, _ = training.load(data, backbone_folder(a))
    tensors = training.Tensors(data)
    test, slices, previous, current = data.rows("D"), data.user_slices(), data.previous, data.current
    rng = np.random.default_rng(1)
    chosen = rng.permutation(np.unique(data.user[test]))[:a.users]
    times = {"backbone": [], "correction": [], "update": []}
    size = []
    for u in chosen:
        state = OnlineOPAC(model, backbone.hidden.shape[1], data.n_apps)
        rows = slices[int(u)]
        first = rows[data.stage[rows] < 4]
        log_probs = backbone.log_probs(rows)
        at = {int(r): i for i, r in enumerate(rows)}
        moment = lambda i: Moment(log_probs[at[i]], backbone.hidden[i], int(previous[i]), int(current[i]),
                                  int(data.inputs[i, 0, 2]), int(data.inputs[i, 0, 1]), int(data.session_len[i]))
        trained = False
        for i in first.tolist():
            if data.stage[i] == 0:
                state.record(int(previous[i]), int(current[i]), int(data.next_app[i]))
                continue
            if not trained:
                state.end_training()
                trained = True
            state.moment = moment(i)
            state.update(int(data.next_app[i]))
        for i in rows[data.stage[rows] == 4][:a.per_user].tolist():
            x, sec, user, _ = tensors.batch(torch.tensor([i]))
            t0 = perf_counter()
            with torch.no_grad():
                backbones.scores(net, x, sec, user)[0].log_softmax(1)
            t1, m = perf_counter(), moment(i)
            t2 = perf_counter()
            state.predict(m)
            t3 = perf_counter()
            state.update(int(data.next_app[i]))
            for k, v in zip(times, (t1 - t0, t3 - t2, perf_counter() - t3)):
                times[k].append(1000 * v)
        p, b = state.profile, state.bank
        size.append((p.count.nbytes + p.training_share.nbytes + p.position.nbytes
                     + 8 * sum(map(len, p.switch.values())) + 12 * sum(map(len, p.triple.values()))
                     + b.n * (b.hidden.shape[1] * 4 + 32)) / 1000)
    for k, v in times.items():
        print(f"{a.data} {a.run} {k:11s} mean {np.mean(v):.3f} ms, median {np.median(v):.3f}, 95% {np.quantile(v, .95):.3f}")
    print(f"records per user: median {np.median(size):.0f} kB ({len(chosen)} users)")
