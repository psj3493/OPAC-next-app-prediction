"""ReAd (Retrieve-then-Adapt) on a frozen next-app model.

Its learned module and loss follow the authors' code (xingt-tang/ReAd, MIT licence, see THIRD_PARTY_NOTICES.md).
The module retrieves the most similar stored moments of all users, turns their next apps into an augmented state,
and mixes the scores of both states according to their entropy.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from opac.data import user_weights

from .common import Frozen, user_folds

K_GRID = (1, 3, 5, 10, 15, 20)
KEPT_SHARES = (.001, .005, .01, .05, .1)          # share of the apps used for the entropy
LOSS_WEIGHTS = (0., .2, .5, 1., 1.5, 2.)
LEARNING_RATES = (1e-4, 3e-4, 1e-3)
BLOCKED = -1000.


class ReAd(nn.Module):
    def __init__(self, dim, inner=256, std=.02):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, 1, batch_first=True)
        self.inner, self.outer = nn.Linear(dim, inner), nn.Linear(inner, dim)
        self.norm = nn.LayerNorm(dim, eps=1e-12)
        for layer in (self.inner, self.outer):
            layer.weight.data.normal_(0, std)
            layer.bias.data.zero_()

    def forward(self, hidden, apps):
        """hidden: (n, d); apps: (n, k, d) output vectors of the retrieved next apps."""
        out, weight = self.attention(hidden[:, None], apps, apps, need_weights=True)
        out = out[:, 0]
        return self.norm(self.outer(F.gelu(self.inner(out))) + out), weight[:, 0]


def confidence(logits, kept):
    p = logits.topk(min(kept, logits.shape[1]), 1).values.softmax(1)
    return (1 / (1 - (p * (p + 1e-8).log()).sum(1))).exp()


class Part:
    """Rows of one stage and the next apps of their nearest stored moments (all users)."""

    def __init__(self, frozen: Frozen, stage, memory: str):
        self.frozen, self.rows = frozen, frozen.rows(stage)
        m = frozen.rows(memory)
        user = torch.as_tensor(frozen.data.user, device=frozen.device)
        label, found = frozen.y[m], []
        for r in self.rows.split(256):
            sim = frozen.unit[r] @ frozen.unit[m].T
            sim.masked_fill_(label[None] == frozen.current[r][:, None], -torch.inf)
            if stage in memory:                       # neither the moment itself nor later ones of the same user
                sim.masked_fill_((user[r][:, None] == user[m][None]) & (m[None] >= r[:, None]), -torch.inf)
            found.append(label[sim.topk(max(K_GRID), 1).indices])
        self.near, self.user = torch.cat(found), frozen.data.user[self.rows.cpu().numpy()]


def forward(net, part: Part, i, settings, train=False):
    """Mixed scores, or the loss per row if train."""
    f, rows = part.frozen, part.rows[i]
    near, y = part.near[i, :settings["k"]], f.y[rows]
    hidden = f.raw[rows]
    augmented, attention = net(hidden, f.W[near])
    z1, z2 = (f.logits(h, rows, BLOCKED) for h in (hidden, augmented))
    c1, c2 = confidence(z1, settings["kept"]), confidence(z2, settings["kept"])
    a = (c1 / (c1 + c2))[:, None]
    z = a * z1 + (1 - a) * z2
    if not train:
        return z
    loss = F.cross_entropy(z, y, reduction="none")
    if settings["loss_weight"]:
        n, k = near.shape
        with torch.no_grad():
            each = (f.W @ f.W.T + f.b)[near].scatter(2, f.current[rows][:, None, None].expand(-1, k, 1), BLOCKED)
            fit = F.cross_entropy(each.flatten(0, 1), y[:, None].expand(-1, k).flatten(), reduction="none")
            useful = (-fit.view(n, k) / .01).softmax(1)
        loss = loss + settings["loss_weight"] * F.kl_div((attention + 1e-8).log(), useful, reduction="none").sum(1)
    return loss


def user_loss(net, settings, part: Part, index) -> float:
    w = user_weights(part.user[index])
    i = torch.as_tensor(index, device=part.rows.device)
    with torch.no_grad():
        loss = torch.cat([F.cross_entropy(forward(net, part, j, settings),
                                          part.frozen.y[part.rows[j]], reduction="none") for j in i.split(8192)])
    return float(w @ loss.double().cpu().numpy())


def fit(part: Part, settings: dict, train=None, valid=None, epochs=200, seed=1, patience=10):
    """Adam, batch 256. valid = (part, index): stop after `patience` epochs without a gain, return (loss, epoch)."""
    torch.manual_seed(seed)
    dev = part.rows.device
    net = ReAd(part.frozen.W.shape[1]).to(dev)
    train = np.arange(len(part.rows)) if train is None else train
    w = torch.as_tensor((user_weights(part.user[train]) * len(train)).astype(np.float32), device=dev)
    t = torch.as_tensor(train, device=dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=settings["lr"])
    best = (user_loss(net, settings, *valid), 0) if valid else None
    for epoch in range(1, epochs + 1):
        for r in torch.randperm(len(t), device=dev).split(256):
            loss = (w[r] * forward(net, part, t[r], settings, train=True)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if valid:
            now = user_loss(net, settings, *valid)
            if now < best[0]:
                best = (now, epoch)
            elif epoch - best[1] >= patience:
                break
    return best if valid else net


def tune(frozen: Frozen) -> dict:
    """One setting at a time, two rounds, for both choices of fitting data (tuning part or training part)."""
    b = Part(frozen, "B", "PA")
    everything = np.arange(len(b.rows))
    folds = user_folds(b.user)
    kept = sorted({max(1, int(frozen.K * r)) for r in KEPT_SHARES})
    results = []
    for fit_on in ("C", "P"):
        p = Part(frozen, "P", "P") if fit_on == "P" else None
        seen = {}

        def loss_of(s):
            key = tuple(s.items())
            if key not in seen:
                if p is not None:
                    seen[key] = fit(p, s, valid=(b, everything))
                else:
                    o = [fit(b, s, np.flatnonzero(folds != f), (b, np.flatnonzero(folds == f))) for f in range(3)]
                    n = [len(np.unique(b.user[folds == f])) for f in range(3)]
                    seen[key] = (float(np.average([v[0] for v in o], weights=n)), int(np.median([v[1] for v in o])))
            return seen[key][0]

        s = dict(k=10, loss_weight=.2, kept=max(1, int(.01 * frozen.K)), lr=1e-3)
        for _ in range(2):
            before = dict(s)
            for name, grid in (("k", K_GRID), ("kept", kept), ("loss_weight", LOSS_WEIGHTS), ("lr", LEARNING_RATES)):
                s = min(({**s, name: v} for v in grid), key=loss_of)
            if s == before:
                break
        results.append((loss_of(s), dict(s, epochs=max(1, seen[tuple(s.items())][1]), fit_on=fit_on)))
    return min(results, key=lambda r: r[0])[1]


def fitted(frozen: Frozen, settings: dict, seed=1):
    part = Part(frozen, "P", "P") if settings["fit_on"] == "P" else Part(frozen, "C", "PAB")
    return fit(part, settings, epochs=settings["epochs"], seed=seed)


def distributions(frozen: Frozen, net, settings: dict, stage):
    """The memory holds the moments of all users before the test."""
    d = Part(frozen, stage, "PABC")
    with torch.no_grad():
        for i in torch.arange(len(d.rows), device=d.rows.device).split(8192):
            z = forward(net, d, i, settings).double()
            yield i, z.scatter(1, frozen.current[d.rows[i]][:, None], -torch.inf).softmax(1)
