"""Sensitivity of the settings on development data (Fig. 5 a to d, Table B.3): fitted on B, scored on C, one setting
changed at a time, and smaller sets of cues.

    python experiments/run_sensitivity.py --data LSApp --model GRU --seed 1 [--only n_similar cues]

With --only, the saved file holds only the default and the chosen settings."""
import numpy as np

from common import arguments, load_backbone, load_data, save_results, settings
from opac.correction import CUE_SETS, Correction, other_cues, score_candidates
from opac.data import user_weights
from opac.pipeline import OPAC

CHANGES = {"window": (50, 100, 200, 400), "n_similar": (5, 10, 40), "n_candidates": (5, 10, 30),
           "l2": (5e-6, 1.5e-5, 1.5e-4, 5e-4)}
USER_SHARES = (.05, .1, .25, .5)
DRAWS = 3

if __name__ == "__main__":
    names = (*CHANGES, "cues", "users")
    a = arguments(__doc__, only=dict(nargs="+", choices=names, default=names))
    data = load_data(a)
    backbone, cache, results = load_backbone(a, data), {}, {}
    user = {"C": data.user[data.rows("C")]}
    default = OPAC(data, backbone, settings(a), cache).fit("B")
    results["default|C"] = default.score("C")
    for name, values in CHANGES.items():
        for v in values if name in a.only else ():
            results[f"{name}={v:g}|C"] = OPAC(data, backbone, settings(a, **{name: v}), cache).fit("B").score("C")
    for size in CUE_SETS if "cues" in a.only else ():
        if size != 28:
            model = OPAC(data, backbone, settings(a, drop=other_cues(size)), cache).fit("B")
            results[f"cues={size}|C"] = model.score("C")
    b, c = default.evidence("B"), default.evidence("C")                # fewer users for the weights
    for share in USER_SHARES if "users" in a.only else ():
        for draw in range(DRAWS):
            order = np.random.default_rng(100 + draw).permutation(np.unique(b.user))
            keep = np.isin(b.user, order[:max(5, round(share * len(order)))])
            part = b.take(keep)
            fitted = Correction.fit(part, l2=default.s.l2, weights=user_weights(part.user))
            results[f"users={share:g},draw={draw}|C"] = score_candidates(c, fitted.predict(c))
    save_results(a, "sensitivity", a.run, results, user)
