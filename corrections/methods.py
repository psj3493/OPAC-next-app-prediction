"""One interface for all corrections: tune(method), then fit(method), then the distributions of a stage."""
from __future__ import annotations

from typing import Callable

import numpy as np

from . import knn, read, relay, temperature
from .common import Frozen, score

METHODS = ("Temperature", "kNN-LM", "Adaptive kNN-MT", "Robust kNN-MT", "RELAY", "ReAd")


def tune(method: str, frozen: Frozen) -> dict:
    """Settings chosen on stage B."""
    if method == "Temperature":
        return {}
    if method == "kNN-LM":
        return knn.tune_knn_lm(frozen)
    if method in knn.NETWORKS:
        return knn.tune(method, frozen)
    return {"RELAY": relay, "ReAd": read}[method].tune(frozen)


def fit(method: str, frozen: Frozen, settings: dict) -> Callable:
    """Fit on stage C. Returns stage -> iterator of (places in frozen.rows(stage), probabilities of all apps)."""
    if method == "Temperature":
        t = temperature.fit(frozen)
        return lambda stage: temperature.distributions(frozen, t, stage)
    if method == "kNN-LM":                                               # nothing to fit
        return lambda stage: knn.knn_lm(frozen, stage, **settings)
    if method in knn.NETWORKS:
        net = knn.fitted(method, frozen, settings)
        return lambda stage: knn.distributions(frozen, net, stage)
    if method == "RELAY":
        net = relay.fitted(frozen, settings)
        return lambda stage: relay.distributions(frozen, net, stage)
    net = read.fitted(frozen, settings)
    return lambda stage: read.distributions(frozen, net, settings, stage)


def evaluate(frozen: Frozen, predict: Callable, stage: str) -> np.ndarray:
    """Result array, see opac/metrics.py."""
    rows = frozen.rows(stage)
    out = np.empty((len(rows), 4))
    for place, prob in predict(stage):
        out[place.cpu().numpy()] = score(prob, frozen.y[rows[place]])
    return out
