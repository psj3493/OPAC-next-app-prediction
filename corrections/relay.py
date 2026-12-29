"""RELAY on a frozen next-app model.

The modules follow the authors' code (LIZESHENG13/RELAY, MIT licence, see THIRD_PARTY_NOTICES.md). The dense score
is replaced by the frozen backbone's log probability, items are app numbers, and the transition memory holds the
eight most frequent next apps of every app in stage P. Only the correction is trained.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Frozen, cross_validate, user_folds

MAX_UNITS = 96            # one unit is an eighth of an epoch
SETTINGS = (("official", 1e-4), ("adam", 1e-5), ("adam", 3e-5), ("adam", 1e-4), ("adam", 3e-4), ("adam", 1e-3))


class FeedForward(nn.Module):
    def __init__(self, dim, inner, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, inner), nn.GELU(), nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, inner, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.RMSNorm(dim, eps=1e-5), nn.RMSNorm(dim, eps=1e-5)
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ff = FeedForward(dim, inner, dropout)

    def forward(self, x, valid):
        n, length, dim = x.shape
        q, k, v = (t.view(n, length, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(n, length, dim)))
        return x + self.ff(self.norm2(x))


class Relay(nn.Module):
    def __init__(self, n_apps, length=20, dim=256, heads=4, inner=1024, dropout=.1):
        super().__init__()
        self.n_apps, self.dim, self.heads, self.dropout = n_apps, dim, heads, dropout
        norm = lambda: nn.RMSNorm(dim, eps=1e-5)
        self.app = nn.Embedding(n_apps + 1, dim, padding_idx=0)
        self.item = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.position = nn.Embedding(length, dim)
        self.encoder, self.encoder_norm = EncoderLayer(dim, heads, inner, dropout), norm()
        self.query, self.out = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim)
        self.norm1, self.norm2, self.out_norm = norm(), norm(), norm()
        self.ff, self.drop = FeedForward(dim, inner, dropout), nn.Dropout(dropout)
        self.start = nn.Parameter(torch.empty(1, dim))
        self.gate = nn.Linear(dim, 2)                 # one gate for the history, one for the transitions
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.start, std=.02)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.app.weight[0].zero_()

    def forward(self, history, near, strength, base):
        """history: (n, L) app + 1; near, strength: (n, L, 8) next apps of every place and their log counts."""
        n, dim, heads = len(history), self.dim, self.heads
        valid = history > 0
        memory = self.item(self.app(history)) + self.position(torch.arange(history.shape[1], device=history.device))
        memory = self.encoder_norm(self.encoder(self.drop(memory * valid[..., None]), valid))

        h = self.drop(self.start[None].expand(n, -1, -1))
        q = self.query(self.norm1(h)).view(n, 1, heads, -1).transpose(1, 2)
        k = memory.view(n, -1, heads, dim // heads).transpose(1, 2)
        mask = valid[:, None, None, :]
        context = F.scaled_dot_product_attention(q, k, k, attn_mask=mask, dropout_p=self.dropout * self.training)
        route = ((q @ k.transpose(-2, -1)) / math.sqrt(dim // heads)).masked_fill(~mask, -math.inf)
        route = route.softmax(-1).mean(1)[:, 0]
        h = h + self.drop(self.out(context.transpose(1, 2).reshape(n, 1, dim)))
        z = self.out_norm(h + self.ff(self.norm2(h)))[:, 0]

        apps = F.normalize(self.item(self.app.weight[1:].detach()), dim=1)
        zero = lambda width: torch.zeros(n, width, device=history.device)
        direct = zero(self.n_apps + 1).scatter_add(1, history, route)[:, 1:]
        transitions = zero(self.n_apps).scatter_add(1, near.flatten(1), (route[..., None] * strength).flatten(1))
        correction = 0
        for w, b, evidence in zip(self.gate.weight, self.gate.bias, (direct, transitions)):
            signed = (z * w).sum(-1, keepdim=True) + b + math.sqrt(dim) * (z * w) @ apps.T
            correction = correction + (.5 * signed + math.log(2)) * evidence
        return (base.clamp(min=1e-30).log() + correction).masked_fill(base <= 0, -1e9)


class Inputs:
    def __init__(self, frozen: Frozen, stage):
        data, dev = frozen.data, frozen.device
        train = data.rows("P")
        count = np.zeros((data.n_apps, data.n_apps), np.float32)
        np.add.at(count, (data.current[train], data.next_app[train]), 1)
        top = np.argsort(-count, 1, kind="stable")[:, :8]
        strength = np.log1p(np.take_along_axis(count, top, 1))
        self.frozen, self.rows = frozen, frozen.rows(stage)
        history = data.inputs[data.rows(stage), :20, 0].astype(np.int64)
        app = (history - 1).clip(0)
        self.history = torch.as_tensor(history, device=dev)
        self.near = torch.as_tensor(top[app], device=dev)
        self.strength = torch.as_tensor(strength[app] * (history > 0)[..., None], device=dev)
        self.y, self.weight = frozen.y[self.rows], frozen.weights(self.rows)

    def logits(self, net, r):
        return net(self.history[r], self.near[r], self.strength[r], self.frozen.base(self.rows[r]))


def fit(d: Inputs, optimizer, lr, units=MAX_UNITS, train=None, valid=None):
    """optimizer "official": AdamW with warm-up and batch 1024 as in the authors' code; "adam": Adam, batch 256."""
    torch.manual_seed(0)
    dev = d.y.device
    net = Relay(d.frozen.K).to(dev)
    train = torch.arange(len(d.y), device=dev) if train is None else torch.as_tensor(train, device=dev)
    official = optimizer == "official"
    size = 1024 if official else 256
    updates = max(1, math.ceil(len(train) / size) // 8)
    warmup = min(10000, max(1, int(.1 * MAX_UNITS * updates))) if official else 1
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0) if official \
        else torch.optim.Adam(net.parameters(), lr=lr)
    loss_of = lambda r: F.cross_entropy(d.logits(net, r), d.y[r], reduction="none")
    batches, curve, step = [], [], 0
    for _ in range(units):
        net.train()
        for _ in range(updates):
            if not batches:
                batches = list(train[torch.randperm(len(train), device=dev)].split(size))
            r = batches.pop()
            step += 1
            opt.param_groups[0]["lr"] = lr * min(1, step / warmup)
            loss = (d.weight[r] * loss_of(r)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if valid is not None:
            net.eval()
            v = torch.as_tensor(valid, device=dev)
            with torch.no_grad():
                total = sum(float((d.weight[r] * loss_of(r)).sum()) for r in v.split(2048))
            curve.append(total / float(d.weight[v].sum()))
            if len(curve) - 1 - int(np.argmin(curve)) >= 5:
                break
    return net.eval(), curve


def tune(frozen: Frozen, stage="B") -> dict:
    d = Inputs(frozen, stage)
    folds = user_folds(frozen.data.user[d.rows.cpu().numpy()])
    tried = []
    for optimizer, lr in SETTINGS:
        loss, units = cross_validate(lambda a, b: fit(d, optimizer, lr, MAX_UNITS, a, b)[1], folds)
        tried.append((loss, optimizer, lr, units))
    best = min(tried)
    return dict(optimizer=best[1], lr=best[2], epochs=best[3])


def fitted(frozen: Frozen, settings: dict, fit_stage="C"):
    return fit(Inputs(frozen, fit_stage), settings["optimizer"], settings["lr"], settings["epochs"])[0]


def distributions(frozen: Frozen, net, stage):
    d = Inputs(frozen, stage)
    with torch.no_grad():
        for r in torch.arange(len(d.y), device=d.y.device).split(2048):
            yield r, d.logits(net, r).softmax(1)
