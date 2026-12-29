"""Temperature scaling (Guo et al., 2017): one temperature per backbone, fitted on stage C."""
import numpy as np
import torch
from scipy.optimize import minimize_scalar

from .common import Frozen


def fit(frozen: Frozen, stage="C") -> float:
    rows = frozen.rows(stage)
    logits, target = frozen.logits(frozen.raw[rows], rows).double(), frozen.y[rows][:, None]
    w = frozen.weights(rows).double() / len(rows)

    def loss(log_t):
        return float(-(w @ (logits / np.exp(log_t)).log_softmax(1).gather(1, target)[:, 0]))

    return float(np.exp(minimize_scalar(loss, bounds=(np.log(.2), np.log(5)), method="bounded",
                                        options=dict(xatol=1e-4)).x))


def distributions(frozen: Frozen, t: float, stage):
    rows = frozen.rows(stage)
    for place in torch.arange(len(rows), device=rows.device).split(4096):
        r = rows[place]
        yield place, (frozen.logits(frozen.raw[r], r).double() / t).softmax(1)
