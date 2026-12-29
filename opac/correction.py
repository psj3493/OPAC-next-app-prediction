"""App-wise Probability Correction (Section 3.3): a conditional logit over the candidates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .data import user_weights
from .evidence import MIX_SHARES, TEMPERATURES, Evidence, chunks

L2 = 5e-5
CLIP = 6.0
GROUPS = {
    "level": ["log_base", "base", "top_x_log_base"],
    "situation": ["top_prob", "entropy", "session", "gap", "candidate_mass"],
    "frequency": ["log_count"],
    "recency": ["recency"],
    "switch": ["log_switch", "switch_vs_base"],
    "triple": ["log_triple", "triple_vs_base"],
    "memory": [f"memory_{i}" for i in range(10)]
              + [f"vote_{t}_{r}" for t in TEMPERATURES for r in MIX_SHARES],
}
PERSONAL = ("frequency", "recency", "switch", "triple")     # cues of the Online Personal Habit Profile
NUMBERED = ["log_base", "base", "top_x_log_base", "top_prob", "entropy", "candidate_mass", "session", "gap", "log_count",
            "recency", "log_switch", "log_triple", "switch_vs_base", "triple_vs_base"] + GROUPS["memory"]
CUE_SETS = {28: tuple(range(1, 29)),                                        # numbers as in Table B.2
            11: (1, 4, 7, 9, 10, 12, 17, 18, 20, 21, 28),                   # one cue per kind of information
            6: (1, 9, 10, 11, 12, 28)}                                      # one cue per known predictor


def other_cues(size: int) -> tuple:
    """What to drop to keep one of the smaller sets of cues of Table B.3."""
    return tuple(name for i, name in enumerate(NUMBERED, 1) if i not in CUE_SETS[size])


def cues(e: Evidence, drop=()) -> tuple[np.ndarray, list[str]]:
    """The 28 cues phi(v) of every candidate; `drop` names groups or single cues that are left out."""
    log_base = np.log(e.base)
    wide = lambda v: np.broadcast_to(np.asarray(v)[:, None], log_base.shape)
    switch = e.switch.astype(float)
    log_switch = np.log(switch.clip(1e-6))
    log_triple = np.log(((e.triple + switch) / (e.triple_sum[:, None] + 1)).clip(1e-6))
    f = {
        "log_base": log_base,
        "base": e.base,
        "log_count": np.log(np.exp(e.log_count.astype(float)) + 0.75),          # log(n + 1)
        "top_prob": wide(e.top_prob),
        "entropy": wide(e.entropy),
        "session": wide(np.log(e.session_len)),
        "gap": wide(e.gap),
        "candidate_mass": wide((e.base * e.ok).sum(1)),
        "top_x_log_base": wide(e.top_prob) * log_base,
        "recency": e.recency,
        "log_switch": log_switch,
        "log_triple": log_triple,
        "triple_vs_base": log_triple - log_base,
        "switch_vs_base": log_switch - log_base,
    }
    for i in range(e.memory.shape[2]):
        f[f"memory_{i}"] = e.memory[..., i]
    for j, t in enumerate(TEMPERATURES):
        for r in MIX_SHARES:
            f[f"vote_{t}_{r}"] = np.log(((1 - r) * e.base + r * e.vote[..., j]) / e.base)
    left_out = {name for g in drop for name in GROUPS.get(g, [g])}
    names = [name for name in f if name not in left_out]
    return np.stack([np.asarray(f[name], np.float32) for name in names], -1), names


def offsets(e: Evidence) -> np.ndarray:
    """Scores of the candidates and of the option "any other app" when all weights are zero, Eq. (12)."""
    return np.concatenate([np.where(e.ok, np.log(e.base), -1e8), np.log(e.rest)[:, None]], 1)


def softmax(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = z.max(1, keepdims=True)
    exp = np.exp(z - m)
    total = exp.sum(1, keepdims=True)
    return exp / total, (z - m) - np.log(total)


@dataclass
class Correction:
    """Fitted correction: 28 weights and one intercept, plus the scaling of the cues."""
    names: list[str]
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray              # one per cue, then the intercept
    drop: tuple = ()

    @staticmethod
    def design(x: np.ndarray, ok: np.ndarray, mean, std) -> np.ndarray:
        """Standardised cues limited to [-6, 6] and a constant for the candidates."""
        out = np.empty(x.shape[:2] + (x.shape[2] + 1,), np.float32)
        for z in chunks(len(x)):
            out[z, :, :-1] = np.clip((x[z] - mean) / std, -CLIP, CLIP) * ok[z][:, :, None]
        out[..., -1] = ok
        return out

    @classmethod
    def fit(cls, e: Evidence, drop=(), l2=L2, weights=None, scaling=None) -> "Correction":
        """Eq. (17). weights: one per row; by default every user has the same total weight.
        scaling: (mean, std) of the cues if they should not be computed here."""
        x, names = cues(e, drop)
        used = x[e.ok]
        mean, std = scaling or (used.mean(0, dtype=np.float64), used.std(0, dtype=np.float64).clip(1e-6))
        X = cls.design(x, e.ok, mean, std)
        w = user_weights(e.user) if weights is None else weights
        n, W, d = X.shape
        flat, start, choice, r = X.reshape(-1, d), offsets(e), e.choice, np.arange(n)
        inside = choice < W

        def loss(b):
            z = start.copy()
            z[:, :W] += (flat @ b.astype(np.float32)).reshape(n, W)
            p, log_p = softmax(z)
            g = p[:, :W] * w[:, None]
            g[r[inside], choice[inside]] -= w[inside]
            penalty = b.copy()
            penalty[-1] = 0                                      # the intercept is not regularised
            return (float(-w @ log_p[r, choice] + l2 * (penalty @ penalty)),
                    (flat.T @ g.ravel().astype(np.float32) + 2 * l2 * penalty).astype(np.float64))

        b = minimize(loss, np.zeros(d), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=400, ftol=1e-9, gtol=1e-6)).x
        return cls(names, mean, std, b, tuple(drop))

    def predict(self, e: Evidence) -> np.ndarray:
        """P(v) of the candidates and, in the last column, of all other apps together, Eq. (13)."""
        x, _ = cues(e, self.drop)
        X = self.design(x, e.ok, self.mean, self.std)
        z = offsets(e)
        n, W, d = X.shape
        z[:, :W] += (X.reshape(-1, d) @ self.weights.astype(np.float32)).reshape(n, W)
        return softmax(z)[0]


def score_candidates(e: Evidence, prob: np.ndarray) -> np.ndarray:
    """Result array (see metrics.py) of probabilities over candidates + rest; the rest is divided by Eq. (14)."""
    n, W = e.ok.shape
    r = np.arange(n)
    c, rest, choice = np.where(e.ok, prob[:, :W], 0), prob[:, W], e.choice
    inside = choice < W
    p = np.where(inside, c[r, np.minimum(choice, W - 1)], rest * e.rest_target)
    above = np.where(inside, (rest[:, None] * e.rest_top > p[:, None]).sum(1), e.rest_rank)
    return np.column_stack([(c > p[:, None]).sum(1) + above + 1,
                            np.maximum(c.max(1), rest * e.rest_top[:, 0]),
                            -np.log(p.clip(1e-30)),
                            (c * c).sum(1) + rest * rest * e.rest_square - 2 * p + 1]).astype(np.float32)


# ------------------------------------------------------------------------------------ personalised base probability

def fit_base(log_backbone, log_count, switch, target, weights, use_counts=True, use_switches=True):
    """gamma1, gamma2 and alpha, Eq. (16)."""
    n = len(target)

    def loss(params, grad=True):
        f = ga = gb = 0.0
        hit = []
        for z in chunks(n):
            lb, lc = np.asarray(log_backbone[z]).astype(np.float32), log_count[z].astype(np.float32)
            s = np.float32(params[0]) * lb + np.float32(params[1]) * lc
            m = s.max(1, keepdims=True)
            exp = np.exp(s - m)
            total = exp.sum(1)
            r, y, w = np.arange(len(lb)), target[z], weights[z]
            hit.append(exp[r, y] / total)
            f += w @ (np.log(total) + m[:, 0] - s[r, y])
            ga += w @ ((exp * lb).sum(1) / total - lb[r, y])
            gb += w @ ((exp * lc).sum(1) / total - lc[r, y])
        return (float(f), np.array([ga, gb if use_counts else 0.0], float)) if grad else np.concatenate(hit)

    g1, g2 = minimize(loss, [1.0, 0.5 if use_counts else 0.0], jac=True, method="L-BFGS-B",
                      bounds=[(.05, 5), (0, 5) if use_counts else (0, 0)], options=dict(ftol=1e-8, gtol=1e-5)).x
    alpha = 0.0
    if use_switches:
        q = loss([g1, g2], False).astype(float)
        r = switch[np.arange(n), target].astype(float)
        alpha = minimize_scalar(lambda a: -weights @ np.log((1 - a) * q + a * r),
                                bounds=(0, 1), method="bounded").x
    return float(g1), float(g2), float(alpha)
