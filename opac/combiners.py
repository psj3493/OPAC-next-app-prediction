"""Other ways to combine the same evidence, fitted like the conditional logit of OPAC."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .correction import Correction, cues, offsets, softmax
from .data import user_weights
from .evidence import Evidence
from .pipeline import SOURCES, single_predictions

TREE_GRID = tuple((leaves, .1) for leaves in (2, 4, 8, 16, 31))                        # leaves, learning rate
NETWORK_GRID = ((8, 1e-3, 0.), (16, 1e-3, 0.), (64, 1e-3, 0.), (64, 1e-3, .2), (64, 3e-3, .2))   # size, lr, dropout


def log_loss(e: Evidence, prob, weights) -> float:
    n, W = e.ok.shape
    choice = e.choice
    p = np.where(choice < W, prob[np.arange(n), choice], prob[:, W] * e.rest_target)
    return float(-weights @ np.log(p.clip(1e-30)))


class LinearMixture:
    """Weighted sum of the seven single predictions (Appendix C.5). The coefficients are non-negative, add up to one and
    are the same for all users, apps and moments. sources: the predictions that are mixed."""

    def __init__(self, sources=SOURCES):
        self.sources = sources

    def _predictions(self, e):
        p = single_predictions(e)
        return np.stack([p[k] for k in self.sources], -1)

    def fit(self, e: Evidence) -> "LinearMixture":
        p = self._predictions(e)
        inside = e.choice < e.ok.shape[1]
        hit = p[np.flatnonzero(inside), e.choice[inside]]
        w = user_weights(e.user)[inside]

        def loss(b):
            a = np.exp(b - b.max())
            a /= a.sum()
            v = hit @ a + 1e-12
            g = -(w / v) @ hit
            return -w @ np.log(v), a * (g - g @ a)

        b = minimize(loss, np.zeros(hit.shape[1]), jac=True, method="L-BFGS-B").x
        self.share = np.exp(b - b.max()) / np.exp(b - b.max()).sum()
        return self

    def predict(self, e: Evidence) -> np.ndarray:
        p = self._predictions(e) @ self.share
        return np.column_stack([p * (1 - e.rest)[:, None], e.rest])


class NeuralNetwork:
    """A network with two hidden layers scores every candidate from the standardised cues of OPAC."""

    def __init__(self, size=64, lr=1e-3, dropout=0., epochs=30):
        self.size, self.lr, self.dropout, self.epochs = size, lr, dropout, epochs

    def _inputs(self, e):
        import torch
        x = Correction.design(cues(e)[0], e.ok, self.mean, self.std)
        return torch.from_numpy(x), torch.from_numpy(offsets(e).astype(np.float32))

    def _scores(self, x, start):
        import torch
        return torch.cat([start[:, :-1] + self.net(x)[..., 0], start[:, -1:]], 1)

    def fit(self, e: Evidence, valid: Evidence | None = None) -> "NeuralNetwork":
        import torch
        import torch.nn as nn
        torch.manual_seed(0)
        used = cues(e)[0][e.ok]
        self.mean, self.std = used.mean(0, dtype=np.float64), used.std(0, dtype=np.float64).clip(1e-6)
        x, start = self._inputs(e)
        h = self.size
        self.net = nn.Sequential(nn.Linear(x.shape[2], h), nn.GELU(), nn.Dropout(self.dropout), nn.Linear(h, h),
                                 nn.GELU(), nn.Linear(h, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=.01)
        target = torch.from_numpy(e.choice)
        w = torch.from_numpy((user_weights(e.user) * len(e.user)).astype(np.float32))
        self.curve = []
        for _ in range(self.epochs):
            self.net.train()
            for r in torch.randperm(len(x)).split(256):
                loss = (w[r] * nn.functional.cross_entropy(self._scores(x[r], start[r]), target[r],
                                                           reduction="none")).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
                optimizer.step()
            if valid is not None:
                self.curve.append(log_loss(valid, self.predict(valid), user_weights(valid.user)))
                if len(self.curve) - 1 - int(np.argmin(self.curve)) >= 3:
                    break
        return self

    def predict(self, e: Evidence) -> np.ndarray:
        import torch
        self.net.eval()
        x, start = self._inputs(e)
        with torch.no_grad():
            return np.vstack([self._scores(x[r], start[r]).double().softmax(1).numpy()
                              for r in torch.arange(len(x)).split(4096)])


class Boosting:
    """LightGBM trees trained with the candidate softmax loss, starting from the base probability."""

    def __init__(self, leaves=8, lr=.1, epochs=400):
        self.leaves, self.lr, self.epochs = leaves, lr, epochs

    def fit(self, e: Evidence, valid: Evidence | None = None) -> "Boosting":
        import lightgbm as lgb
        row, place = np.nonzero(e.ok)
        x, start = cues(e)[0][e.ok], offsets(e)
        hit = (e.choice[row] == place).astype(float)
        w = (user_weights(e.user) * len(e.user))[row]

        def objective(s, _):
            z = start.copy()
            z[row, place] += s
            p = softmax(z)[0][row, place]
            return w * (p - hit), w * np.maximum(p * (1 - p), 1e-6)

        train = lgb.Dataset(x, np.zeros(len(x)), params=dict(max_bin=127, verbose=-1))
        self.trees = lgb.Booster(dict(objective="none", num_leaves=self.leaves, learning_rate=self.lr,
                                      min_child_samples=200, lambda_l2=1., verbose=-1, num_threads=1), train)
        self.curve = []
        for i in range(1, self.epochs + 1):
            if self.trees.update(fobj=objective):
                break
            if valid is not None and i % 5 == 0:
                self.curve += [log_loss(valid, self.predict(valid), user_weights(valid.user))] * 5
                if len(self.curve) - 1 - int(np.argmin(self.curve)) >= 34:
                    break
        return self

    def predict(self, e: Evidence) -> np.ndarray:
        z = offsets(e)
        s = np.zeros(e.ok.shape)
        s[e.ok] = self.trees.predict(cues(e)[0][e.ok], raw_score=True)
        z[:, :-1] += s
        return softmax(z)[0]


COMBINERS = {"neural network": (NeuralNetwork, NETWORK_GRID), "boosting": (Boosting, TREE_GRID)}


def tune(kind: str, e: Evidence):
    """Best setting and number of epochs by three-fold cross-validation over users on the tuning stage."""
    make, grid = COMBINERS[kind]
    users, index = np.unique(e.user, return_inverse=True)
    fold = (np.random.default_rng(0).permutation(len(users)) % 3)[index]
    tried = []
    for setting in grid:
        curves = [make(*setting).fit(e.take(fold != f), e.take(fold == f)).curve for f in range(3)]
        length = max(map(len, curves))
        mean = np.mean([c + [c[-1]] * (length - len(c)) for c in curves], 0)
        tried.append((float(mean.min()), setting, int(mean.argmin()) + 1))
    _, setting, epochs = min(tried)
    return make(*setting, epochs=epochs), dict(setting=setting, epochs=epochs)
