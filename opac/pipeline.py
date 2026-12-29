"""OPAC and its ablations for one frozen backbone: fit on one stage, score on others."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .correction import L2, PERSONAL, Correction, fit_base, offsets, score_candidates, softmax
from .data import Dataset
from .evidence import (N_CANDIDATES, N_SIMILAR, TEMPERATURES, Evidence, Similar, base_distribution, build_evidence,
                       chunks, habit_statistics, retrieve, retrieve_latest, without_candidates)

CURRENT_APP = -1000.0        # score of the current app, which cannot be the next one


class BackboneOutput:
    """Saved output of a frozen backbone: hidden states of all rows and the output layer.

    folder/hidden.npy (rows, dim) before scaling to unit length, folder/head.npz with W and b."""

    def __init__(self, data: Dataset, folder):
        folder = Path(folder)
        self.data = data
        self.raw = np.load(folder / "hidden.npy", mmap_mode="r")
        head = np.load(folder / "head.npz")
        self.W, self.b = head["W"], head["b"]
        assert len(self.raw) == len(data.user), "backbone output belongs to another data set"

    @cached_property
    def hidden(self) -> np.ndarray:
        h = np.asarray(self.raw, np.float32)
        return h / np.linalg.norm(h, axis=1, keepdims=True).clip(1e-12)

    def log_probs(self, rows) -> np.ndarray:
        z = np.asarray(self.raw[rows], np.float32) @ self.W.T + self.b
        z[np.arange(len(rows)), self.data.current[rows]] = CURRENT_APP
        z -= z.max(1, keepdims=True)
        return (z - np.log(np.exp(z).sum(1, keepdims=True))).astype(np.float32)

    @cached_property
    def hit_prob(self) -> np.ndarray:
        """Probability of the app opened next for every row after stage P (earlier rows are never used)."""
        out = np.zeros(len(self.data.user))
        rows = np.flatnonzero(self.data.stage > 0)
        for z in chunks(len(rows), 8192):
            r = rows[z]
            out[r] = np.exp(self.log_probs(r)[np.arange(len(r)), self.data.next_app[r]].astype(float))
        return out


class PopularityOutput:
    """Stands in for the backbone in the ablation "w/o neural backbone": app frequencies over all users in P."""

    def __init__(self, data: Dataset):
        self.data = data
        count = np.bincount(data.next_app[data.stage == 0], minlength=data.n_apps) + 1.0
        self.share = count / count.sum()
        self.hit_prob = self.share[data.next_app]
        self.hidden = None

    def log_probs(self, rows) -> np.ndarray:
        out = np.tile(np.log(self.share).astype(np.float32), (len(rows), 1))
        out[np.arange(len(rows)), self.data.current[rows]] = CURRENT_APP
        return out


@dataclass
class Settings:
    """Defaults are the settings of the paper."""
    window: int | None = None            # switch window; None = all recorded switches
    n_similar: int = N_SIMILAR
    n_candidates: int = N_CANDIDATES
    l2: float = L2
    updating: bool = True                # online update of the records
    use_counts: bool = True              # personal frequency in the base probability
    use_switches: bool = True            # switch records in the base probability
    use_votes: bool = True               # similar moments add candidates
    drop: tuple = field(default=())      # cue groups left out


class OPAC:
    """fit(stage) learns gamma1, gamma2, alpha and the 29 weights; score(stage) returns a result array."""

    def __init__(self, data: Dataset, backbone, settings: Settings | None = None, cache: dict | None = None,
                 records=None):
        """records: a swap.Records object if the personal records are not the user's own (Section 4.3.3)."""
        self.data, self.backbone, self.s, self.records = data, backbone, settings or Settings(), records
        self.cache = {} if cache is None else cache          # shared between variants of the same backbone

    def _cached(self, key, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    def log_backbone(self, stage):
        return self._cached(("log_probs", stage), lambda: self.backbone.log_probs(self.data.rows(stage)))

    def statistics(self, stage):
        return self._cached(("habit", stage, self.s.window, self.s.updating), lambda: habit_statistics(
            self.data, self.data.rows(stage), self.s.window, self.s.updating, self.records))

    def similar(self, stage) -> Similar:
        k = max(self.s.n_similar, N_SIMILAR)
        rows = self.data.rows(stage)
        if self.backbone.hidden is None:
            find = lambda: retrieve_latest(self.data, rows, k)
        else:
            find = lambda: retrieve(self.data, self.backbone.hidden, rows, k, self.s.updating, self.records)
        return self._cached(("similar", stage, k, self.s.updating), find).first(self.s.n_similar)

    def evidence(self, stage) -> Evidence:
        return build_evidence(self.data, self.data.rows(stage), self.log_backbone(stage), self.backbone.hit_prob,
                              self.statistics(stage), self.base_params, self.similar(stage), self.s.n_candidates,
                              self.s.use_votes, self.s.window, self.s.updating, self.records)

    def fit_base(self, stage="C") -> "OPAC":
        rows = self.data.rows(stage)
        self.base_params = fit_base(self.log_backbone(stage), *self.statistics(stage), self.data.next_app[rows],
                                    self.data.weights(rows), self.s.use_counts, self.s.use_switches)
        return self

    def fit(self, stage="C") -> "OPAC":
        self.fit_base(stage)
        self.correction = Correction.fit(self.evidence(stage), self.s.drop, self.s.l2)
        return self

    def score(self, stage) -> np.ndarray:
        e = self.evidence(stage)
        return score_candidates(e, self.correction.predict(e))

    def distributions(self, stage, predict=None):
        """Blocks of (places in rows(stage), probabilities of all apps), Eqs. (13) and (14).

        predict: another way to combine the evidence, evidence -> probabilities of the candidates and the rest."""
        e = self.evidence(stage)
        p, lb = (predict or self.correction.predict)(e), self.log_backbone(stage)
        lc, sw = self.statistics(stage)
        W = e.ok.shape[1]
        for z in chunks(len(p)):
            ids, ok = e.ids[z], e.ok[z]
            out = without_candidates(base_distribution(lb[z], lc[z], sw[z], self.base_params), ids, ok) * p[z, -1:]
            r = np.repeat(np.arange(len(ids)), W).reshape(ids.shape)
            out[r[ok], ids[ok]] = p[z, :W][ok]
            yield np.arange(z.start, z.stop), out

    def save(self, path) -> None:
        c = self.correction
        Path(path).write_text(json.dumps(dict(
            base_params=self.base_params, names=c.names, mean=c.mean.tolist(), std=c.std.tolist(),
            weights=c.weights.tolist(), drop=list(c.drop)), indent=1))

    def load(self, path) -> "OPAC":
        d = json.loads(Path(path).read_text())
        self.base_params = tuple(d["base_params"])
        self.correction = Correction(d["names"], np.array(d["mean"]), np.array(d["std"]), np.array(d["weights"]),
                                     tuple(d["drop"]))
        return self


def score_dense(data: Dataset, rows, log_probs) -> np.ndarray:
    """Result array of a backbone alone."""
    from .metrics import score
    out = [score(np.exp(np.asarray(log_probs[z], np.float64)), data.next_app[rows[z]]) for z in chunks(len(rows))]
    return np.vstack(out).astype(np.float32)


# ------------------------------------------------------------------------------ equal averages of the single sources

def single_predictions(e: Evidence) -> dict[str, np.ndarray]:
    """What each source predicts on its own, scaled to sum to one over the candidates."""
    def share(v):
        v = np.where(e.ok, v, 0).astype(float)
        return v / np.maximum(v.sum(1, keepdims=True), 1e-30)

    switch = e.switch.astype(float)
    vote = e.vote[..., TEMPERATURES.index(0.1)].astype(float)
    vote = np.where((vote * e.ok).sum(1, keepdims=True) > 0, vote, e.base)
    return {"backbone": share(np.exp(e.backbone.astype(float))), "base": share(e.base),
            "frequency": share(np.exp(e.log_count.astype(float))), "switch": share(switch),
            "triple": share((e.triple + switch) / (e.triple_sum[:, None] + 1)),
            "recency": share(1 / np.maximum(np.expm1(e.recency.astype(float)), .5)), "similar": share(vote)}


def average(e: Evidence, names) -> np.ndarray:
    p = single_predictions(e)
    mean = sum(p[k] for k in names) / len(names)
    return np.column_stack([mean * (1 - e.rest)[:, None], e.rest])


def base_only(e: Evidence) -> np.ndarray:
    """The personalised base probability without any correction."""
    return softmax(offsets(e))[0]


HABIT = ("frequency", "switch", "triple", "recency")
SOURCES = ("backbone", "base") + HABIT + ("similar",)


def ablations(data: Dataset, backbone, fit="C", evaluate=("D",), cache=None) -> dict[str, dict[str, np.ndarray]]:
    """All rows of the ablation table that depend on the backbone: {variant: {stage: result array}}."""
    cache = {} if cache is None else cache
    out: dict[str, dict[str, np.ndarray]] = {}

    def run(name, **changes):
        model = OPAC(data, backbone, Settings(**changes), cache).fit(fit)
        out[name] = {s: model.score(s) for s in evaluate}
        return model

    def averaged(model, sets):
        for s in evaluate:
            e = model.evidence(s)
            for name, sources in sets.items():
                out.setdefault(name, {})[s] = score_candidates(e, average(e, sources))

    plain = dict(use_counts=False, use_switches=False)       # base = temperature-scaled backbone
    full = run("OPAC")
    run("w/o (a)", drop=PERSONAL, **plain)
    run("w/o (b)", use_votes=False, drop=("memory",))
    averaged(full, {"w/o (c)": SOURCES,
                    "w/o (c), average without base": ("backbone",) + HABIT + ("similar",)})
    out["base probability only"] = {s: score_candidates(e, base_only(e)) for s in evaluate for e in [full.evidence(s)]}
    run("w/o online update", updating=False)
    averaged(OPAC(data, backbone, Settings(use_votes=False), cache).fit_base(fit),
             {"(a) only": ("backbone", "base") + HABIT})
    averaged(OPAC(data, backbone, Settings(**plain), cache).fit_base(fit),
             {"(b) only": ("backbone", "base", "similar")})
    run("(c) only", use_votes=False, drop=PERSONAL + ("memory",), **plain)
    out["Backbone"] = {s: score_dense(data, data.rows(s), full.log_backbone(s)) for s in evaluate}
    return out
