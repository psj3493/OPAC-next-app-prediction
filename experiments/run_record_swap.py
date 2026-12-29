"""OPAC with the records of other users in place of the user's own (Table 3, Appendix C.3).

    python experiments/run_record_swap.py --data LSApp --model GRU --seed 1

The weights are fitted again for each kind of records; "weights kept" uses those fitted on own records. Users for whom
fewer than five others have enough records are left out of all rows, also of OPAC. analysis/errors.py --records gives the
systematic prediction error of the same variants."""
import numpy as np

from common import arguments, by_stage, load_backbone, load_data, save_results, settings, test_stages
from opac.pipeline import OPAC, score_dense
from opac.swap import KINDS, Donors, swapped

if __name__ == "__main__":
    a = arguments(__doc__, kinds=dict(nargs="+", default=KINDS, choices=KINDS))
    data, stages = load_data(a), None
    stages, donors = test_stages(data), Donors(data)
    scored = donors.users[donors.enough[donors.users]]
    overlap = [donors.overlap(u, [donors.most_similar(u)])[0] for u in scored]
    print(f"{len(scored)} of {len(donors.users)} users scored, median overlap with the most similar user "
          f"{np.median(overlap):.2f}")
    keep = {s: donors.enough[data.user[data.rows(s)]] for s in stages}
    model = OPAC(data, load_backbone(a, data), settings(a)).fit("C")
    results = {"Backbone": {s: score_dense(data, data.rows(s), model.log_backbone(s)) for s in stages},
               "OPAC": {s: model.score(s) for s in stages}}
    for kind in a.kinds:
        other = swapped(model, kind, donors, a.seed)
        results[kind] = {s: other.score(s) for s in stages}
        other.base_params, other.correction = model.base_params, model.correction
        results[f"{kind}, weights kept"] = {s: other.score(s) for s in stages}
    results = {k: {s: v[keep[s]] for s, v in r.items()} for k, r in results.items()}
    save_results(a, "record_swap", a.run, by_stage(results), {s: data.user[data.rows(s)][keep[s]] for s in stages})
