"""Paired bootstrap over users with Holm correction over the backbones."""
import numpy as np

from .metrics import LOWER_IS_BETTER


def bootstrap_weights(n_users: int, resamples: int = 10_000, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_users, np.full(n_users, 1 / n_users), size=resamples) / n_users


def compare(ours: np.ndarray, other: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Paired comparison of one metric given as one value per user (average over seeds first)."""
    diff = np.asarray(ours) - np.asarray(other)
    draws = weights @ diff
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return dict(diff=float(diff.mean()), low=float(np.quantile(draws, .025)), high=float(np.quantile(draws, .975)),
                p=float(max(1 / len(weights), min(1.0, p))))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def is_better(metric: str, diff: float) -> bool:
    return diff < 0 if metric in LOWER_IS_BETTER else diff > 0
