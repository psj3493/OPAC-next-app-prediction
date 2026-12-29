from __future__ import annotations

import numpy as np
import torch

from opac.data import Dataset, user_weights
from opac.pipeline import BackboneOutput


class Frozen:
    """Output of a frozen backbone as tensors, with the user's own earlier moments as memory."""

    def __init__(self, data: Dataset, backbone: BackboneOutput, device="cpu"):
        self.data, self.device, self.K = data, device, data.n_apps
        put = lambda a, t: torch.as_tensor(np.ascontiguousarray(a).astype(t), device=device)
        self.raw = put(backbone.raw, np.float32)
        self.unit = put(backbone.hidden, np.float32)
        self.W, self.b = put(backbone.W, np.float32), put(backbone.b, np.float32)
        self.y, self.current = put(data.next_app, np.int64), put(data.current, np.int64)
        self.hit_prob = put(backbone.hit_prob, np.float32)

    def rows(self, stage) -> torch.Tensor:
        return torch.as_tensor(self.data.rows(stage), device=self.device)

    def weights(self, rows) -> torch.Tensor:
        """Mean 1 and the same total for every user."""
        w = user_weights(self.data.user[rows.cpu().numpy()]) * len(rows)
        return torch.as_tensor(w.astype(np.float32), device=self.device)

    def logits(self, hidden, rows, blocked=-float("inf")) -> torch.Tensor:
        return (hidden @ self.W.T + self.b).scatter(1, self.current[rows][:, None], blocked)

    def base(self, rows) -> torch.Tensor:
        """Probabilities of the backbone; the current app has probability 0."""
        return self.logits(self.raw[rows], rows).double().softmax(1).float()

    def neighbours(self, stage, k):
        """Blocks of (places in rows(stage), rows of the k nearest earlier moments of the user, squared distances,
        valid), nearest first. The memory starts after stage P; moments followed by the current app are left out."""
        data = self.data
        wanted = data.rows(stage)
        for user_rows in data.user_slices().values():
            bank = user_rows[(data.stage[user_rows] > 0) & data.is_record[user_rows]]
            place = np.flatnonzero((wanted >= user_rows[0]) & (wanted <= user_rows[-1]))
            for part in np.array_split(place, max(1, -(-len(place) // 256))):
                if not len(part):
                    continue
                memory = bank[bank < wanted[part].max()]
                p = torch.as_tensor(part, device=self.device)
                if not len(memory):
                    yield p, None, None, None
                    continue
                q = torch.as_tensor(wanted[part], device=self.device)
                m = torch.as_tensor(memory, device=self.device)
                d = (2 - 2 * (self.unit[q] @ self.unit[m].T)).clamp(min=0)
                allowed = (m[None] < q[:, None]) & (self.y[m][None] != self.current[q][:, None])
                d = d.masked_fill(~allowed, float("inf"))
                d, order = torch.sort(d, dim=1, stable=True)
                d, order = d[:, :k], order[:, :k]
                yield p, m[order], d, torch.isfinite(d)


def score(prob: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Result array, see opac/metrics.py."""
    p = prob.double()
    t = p.gather(1, target[:, None])
    return torch.stack([(p > t).sum(1) + 1, p.max(1).values, -t[:, 0].clamp(min=1e-30).log(),
                        (p * p).sum(1) - 2 * t[:, 0] + 1], 1).cpu().numpy()


def user_folds(user: np.ndarray, n=3, seed=0) -> np.ndarray:
    """Fold of every row; the rows of a user stay together."""
    users, index = np.unique(user, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(users)) % n)[index]


def cross_validate(fit, folds: np.ndarray) -> tuple[float, int]:
    """fit(train rows, validation rows) -> loss per epoch. Returns the best mean loss and its epoch."""
    curves = [fit(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in np.unique(folds)]
    length = max(map(len, curves))
    mean = np.mean([c + [c[-1]] * (length - len(c)) for c in curves], 0)
    return float(mean.min()), int(mean.argmin()) + 1
