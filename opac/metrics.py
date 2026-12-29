"""Metrics per sample and their means over users.

A result array has one row per sample and the columns rank of the opened app, highest probability,
log loss, Brier score. Ranks above 10 may be approximate for corrected probabilities; no reported
metric looks beyond the fifth place.
"""
import numpy as np

METRICS = ("Hit@1", "Hit@3", "Hit@5", "MRR@5", "NDCG@5", "LogLoss", "Brier")
LOWER_IS_BETTER = ("LogLoss", "Brier")


def score(prob: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Result array of dense probabilities (n, apps)."""
    prob = np.asarray(prob, np.float64)
    p = prob[np.arange(len(target)), target]
    return np.column_stack([(prob > p[:, None]).sum(1) + 1, prob.max(1), -np.log(p.clip(1e-30)),
                            (prob * prob).sum(1) - 2 * p + 1])


def per_sample(result: np.ndarray) -> dict[str, np.ndarray]:
    result = np.asarray(result, np.float64)
    rank = result[:, 0]
    top5 = np.where(np.isnan(result[:, 1]), np.nan, rank <= 5)          # MRU has no ranking: only Hit@1 is defined
    return {"Hit@1": 100.0 * (rank <= 1), "Hit@3": np.where(np.isnan(top5), np.nan, 100.0 * (rank <= 3)),
            "Hit@5": 100.0 * top5,
            "MRR@5": top5 * 100 / rank, "NDCG@5": top5 * 100 / np.log2(rank + 1),
            "LogLoss": result[:, 2], "Brier": result[:, 3]}


def per_user(result: np.ndarray, user: np.ndarray) -> dict[str, np.ndarray]:
    """Mean of every metric for each user (users in ascending order)."""
    _, index, count = np.unique(user, return_inverse=True, return_counts=True)
    return {m: np.bincount(index, weights=v) / count for m, v in per_sample(result).items()}


def summary(result: np.ndarray, user: np.ndarray) -> dict[str, float]:
    return {m: float(v.mean()) for m, v in per_user(result, user).items()}
