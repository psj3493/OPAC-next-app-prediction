"""kNN-LM, Adaptive kNN-MT and Robust kNN-MT on a frozen next-app model.

Adapted from the authors' code (all MIT licence, see THIRD_PARTY_NOTICES.md):
    kNN-LM           urvashik/knnlm               Adaptive kNN-MT  zhengxxn/adaptive-knn-mt
    Robust kNN-MT    DeepLearnXMU/Robust-knn-mt
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .common import Frozen, cross_validate, user_folds

NEIGHBOURS = (16, 64, 256, 1024)
MAX_K = (4, 8, 16, 32)
TEMPERATURES = (.003, .01, .03, .1, .3, 1., 3.)
SHARES = tuple(round(.05 * i, 2) for i in range(1, 20))
SMOOTHING = .001


# ------------------------------------------------------------------------------------------------------- kNN-LM

def knn_lm(frozen: Frozen, stage, k, temperature, share):
    """(1 - share) * backbone + share * softmax(-distance / temperature) over the k nearest moments."""
    rows = frozen.rows(stage)
    for place, near, dist, valid in frozen.neighbours(stage, k):
        p = frozen.base(rows[place])
        if near is not None:
            vote = (-dist / temperature).softmax(1).nan_to_num(0.)
            has = share * valid.any(1, keepdim=True).float()
            p = ((1 - has) * p).scatter_add(1, frozen.y[near], has * vote)
        yield place, p


def tune_knn_lm(frozen: Frozen, stage="B") -> dict:
    """Best k, temperature and share by the user-mean log loss."""
    rows = frozen.rows(stage)
    n = len(rows)
    vote = torch.zeros(len(NEIGHBOURS), len(TEMPERATURES), n, device=frozen.device)
    has, base = torch.zeros(n, device=frozen.device), torch.zeros(n, device=frozen.device)
    for place, near, dist, valid in frozen.neighbours(stage, max(NEIGHBOURS)):
        y = frozen.y[rows[place]][:, None]
        base[place] = frozen.base(rows[place]).gather(1, y)[:, 0]
        if near is None:
            continue
        has[place] = valid.any(1).float()
        hit = (frozen.y[near] == y).float()
        for i, k in enumerate(NEIGHBOURS):
            for j, t in enumerate(TEMPERATURES):
                vote[i, j, place] = ((-dist[:, :k] / t).softmax(1).nan_to_num(0.) * hit[:, :k]).sum(1)
    w = frozen.weights(rows) / n
    best = min((float(-(w @ ((1 - s * has) * base + s * vote[i, j]).clamp(min=1e-30).log())), k, t, s)
               for i, k in enumerate(NEIGHBOURS) for j, t in enumerate(TEMPERATURES) for s in SHARES)
    return dict(k=best[1], temperature=best[2], share=best[3])


# ------------------------------------------------------------------------------------ Adaptive and Robust kNN-MT

def distinct_labels(label, valid):
    """Number of different next apps among the first 1, 2, ... neighbours."""
    k = label.shape[1]
    earlier = torch.ones(k, k, dtype=torch.bool, device=label.device).tril(-1)
    same = (label[:, :, None] == label[:, None]) & valid[:, None] & earlier
    return (valid & ~same.any(2)).float().cumsum(1)


def masked_softmax(z, valid):
    p = z.masked_fill(~valid, -1e9).softmax(1) * valid
    return p / p.sum(1, keepdim=True).clamp(min=1e-9)


def safe_log(p, valid):
    return torch.where(valid, p.clamp(min=1e-30).log(), torch.full_like(p, math.log(1e-6)))


class Neighbourhood:
    """The 32 nearest moments of every row of a stage and what the two networks read about them."""

    def __init__(self, frozen: Frozen, stage, k=max(MAX_K)):
        self.frozen = frozen
        self.rows = rows = frozen.rows(stage)
        n, dev = len(rows), frozen.device
        self.near = torch.zeros(n, k, dtype=torch.long, device=dev)
        self.dist = torch.full((n, k), 4., device=dev)
        self.valid = torch.zeros(n, k, dtype=torch.bool, device=dev)
        for place, near, dist, valid in frozen.neighbours(stage, k):
            if near is None:
                continue
            at = (place[:, None], torch.arange(near.shape[1], device=dev))
            self.near[at], self.valid[at] = near, valid
            self.dist[at] = dist.where(valid, torch.full_like(dist, 4.))
        self.label = frozen.y[self.near]
        self.y = frozen.y[rows]
        self.weight = frozen.weights(rows)
        parts = [[], [], [], []]
        for r in torch.arange(n, device=dev).split(4096):
            base = frozen.base(rows[r])
            for out, v in zip(parts, (distinct_labels(self.label[r], self.valid[r]),
                                      base.gather(1, self.label[r]) * self.valid[r],
                                      base.topk(8, 1).values, base.gather(1, self.y[r][:, None])[:, 0])):
                out.append(v)
        self.distinct, self.prob_now, self.top8, self.base_y = map(torch.cat, parts)
        self.prob_then = frozen.hit_prob[self.near] * self.valid


class AdaptiveKNN(nn.Module):
    """A small network chooses how much each of k = 0, 1, 2, 4, ... neighbours counts."""

    def __init__(self, k, temperature, hidden=32):
        super().__init__()
        self.k, self.temperature = k, temperature
        self.net = nn.Sequential(nn.Linear(2 * k, hidden), nn.Tanh(), nn.Linear(hidden, 2 + int(math.log2(k))))
        with torch.no_grad():
            for part, gain in ((slice(0, k), .01), (slice(k, None), .1)):
                w = torch.empty(hidden, k)
                nn.init.xavier_normal_(w, gain=gain)
                self.net[0].weight[:, part] = w

    def forward(self, d: Neighbourhood, r):
        """Weight of every neighbour, its next app, valid places."""
        k = self.k
        dist, valid = d.dist[r, :k], d.valid[r, :k]
        share = self.net(torch.cat([dist, d.distinct[r, :k]], 1)).softmax(1)
        place = torch.arange(k, device=dist.device)
        weight = sum(share[:, i + 1:i + 2] * masked_softmax(-dist / self.temperature, valid & (place < 2 ** i))
                     for i in range(share.shape[1] - 1))
        return weight, d.label[r, :k], valid


class RobustKNN(nn.Module):
    """Learns the share of the memory and the temperature from distances, distinct apps and backbone confidence.
    In training the neighbours are disturbed; the disturbance fades with the number of updates."""

    def __init__(self, k, temperature, hidden=32):
        super().__init__()
        self.k, self.temperature, self.updates = k, temperature, 0
        self.distance = nn.Linear(2 * k + 8, 1)
        self.noise = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
        self.gate = nn.Sequential(nn.Linear(2 * k, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def disturb(self, d: Neighbourhood, r, label, valid, now, then):
        unit, y, m = d.frozen.unit, d.y[r], len(r)
        rate = math.exp(-self.updates / 1000)
        self.updates += 1
        dev = label.device
        query, keys = unit[d.rows[r]], unit[d.near[r, :self.k]]
        noisy = torch.rand(m, 1, device=dev) < rate
        insert = (torch.rand(m, 1, device=dev) < rate) & ~((label == y[:, None]) & valid).any(1, keepdim=True)
        keys = keys + torch.randn_like(keys) * noisy[..., None] * .01
        target = query + torch.randn_like(query) * .01

        def put_first(x, v):
            return torch.where(insert, torch.cat([v[:, None].to(x.dtype), x[:, :-1]], 1), x)

        keys = torch.where(insert[..., None], torch.cat([target[:, None], keys[:, :-1]], 1), keys)
        label, valid = put_first(label, y), put_first(valid, torch.ones(m, device=dev))
        now, then = put_first(now, d.base_y[r]), put_first(then, d.base_y[r])
        dist = ((keys - query[:, None]) ** 2).sum(-1).masked_fill(~valid, 99.)
        dist, order = torch.sort(dist, dim=1, stable=True)
        label, valid, now, then = (x.gather(1, order) for x in (label, valid, now, then))
        return dist.masked_fill(~valid, 4.), distinct_labels(label, valid), label, valid, now, then

    def forward(self, d: Neighbourhood, r):
        k = self.k
        dist, distinct, label, valid, now, then = (
            v[r, :k] for v in (d.dist, d.distinct, d.label, d.valid, d.prob_now, d.prob_then))
        if self.training:
            dist, distinct, label, valid, now, then = self.disturb(d, r, label, valid, now, then)
        now, then = safe_log(now, valid), safe_log(then, valid)
        noise = self.noise(torch.stack([then, now], -1))[..., 0]
        backbone = self.distance(torch.cat([d.top8[r].clamp(min=1e-30).log(), then, now], 1))
        memory, scale = self.gate(torch.cat([dist, distinct], 1)).split(1, 1)
        share = torch.cat([memory, backbone], 1).softmax(1)[:, :1] * valid.any(1, keepdim=True)
        return share * masked_softmax(-dist * scale.sigmoid() / self.temperature + noise, valid), label, valid


NETWORKS = {"Adaptive kNN-MT": AdaptiveKNN, "Robust kNN-MT": RobustKNN}


def mixed(d: Neighbourhood, r, weight, label) -> torch.Tensor:
    return (d.frozen.base(d.rows[r]) * (1 - weight.sum(1, keepdim=True))).scatter_add(1, label, weight)


def training_loss(net, d: Neighbourhood, r):
    """Cross-entropy with label smoothing 0.001 over the apps other than the current one."""
    weight, label, _ = net(d, r)
    p = mixed(d, r, weight, label)
    hit = p.gather(1, d.y[r][:, None])[:, 0].clamp(min=1e-30).log()
    everything = p.clamp(min=1e-30).log().scatter(1, d.frozen.current[d.rows[r]][:, None], 0.).sum(1)
    return -(1 - SMOOTHING) * hit - SMOOTHING / d.frozen.K * everything


def loss_per_row(net, d: Neighbourhood):
    net.eval()
    out = []
    with torch.no_grad():
        for r in torch.arange(len(d.y), device=d.y.device).split(8192):
            weight, label, _ = net(d, r)
            p = d.base_y[r] * (1 - weight.sum(1)) + (weight * (label == d.y[r][:, None])).sum(1)
            out.append(-p.clamp(min=1e-30).log())
    net.train()
    return torch.cat(out)


def fit(method, d: Neighbourhood, k, temperature, epochs=50, train=None, valid=None):
    """Settings of the authors' scripts: Adam (0.9, 0.98), 3e-4, clip 1, batch 256; one "epoch" is 100 updates; the
    learning rate is halved when the training loss has not improved for 5 epochs, and training stops at 3e-5.
    With `valid` the user-mean log loss after every epoch is returned as well, stopping after 30 without a gain."""
    torch.manual_seed(0)
    dev = d.y.device
    net = NETWORKS[method](k, temperature).to(dev).train()
    torch.manual_seed(1)
    train = torch.arange(len(d.y), device=dev) if train is None else torch.as_tensor(train, device=dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4, betas=(.9, .98))
    best, waiting, curve = math.inf, 0, []
    pool = train[:0]
    for _ in range(epochs):
        for _ in range(100):
            if len(pool) < 256:
                pool = torch.cat([pool, train[torch.randperm(len(train), device=dev)]])
            r, pool = pool[:256], pool[256:]
            loss = (d.weight[r] * training_loss(net, d, r)).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        every = loss_per_row(net, d)
        now = float((every * d.weight)[train].sum() / d.weight[train].sum())
        if now < best * (1 - 1e-4):
            best, waiting = now, 0
        else:
            waiting += 1
        if waiting > 5:
            waiting = 0
            for g in optimizer.param_groups:
                g["lr"] *= .5
        if valid is not None:
            v = torch.as_tensor(valid, device=dev)
            curve.append(float((every * d.weight)[v].sum() / d.weight[v].sum()))
            if len(curve) - 1 - int(np.argmin(curve)) >= 30:
                break
        if optimizer.param_groups[0]["lr"] <= 3e-5:
            break
    return net.eval(), curve


def tune(method, frozen: Frozen, stage="B") -> dict:
    d = Neighbourhood(frozen, stage)
    folds = user_folds(frozen.data.user[d.rows.cpu().numpy()])
    tried = []
    for k in MAX_K:
        for t in TEMPERATURES:
            loss, epochs = cross_validate(lambda a, b: fit(method, d, k, t, 50, a, b)[1], folds)
            tried.append((loss, k, t, epochs))
    best = min(tried)
    return dict(k=best[1], temperature=best[2], epochs=best[3])


def fitted(method, frozen: Frozen, settings: dict, fit_stage="C"):
    return fit(method, Neighbourhood(frozen, fit_stage), settings["k"], settings["temperature"], settings["epochs"])[0]


def distributions(frozen: Frozen, net, stage):
    d = Neighbourhood(frozen, stage)
    with torch.no_grad():
        for r in torch.arange(len(d.y), device=d.y.device).split(2048):
            yield r, mixed(d, r, *net(d, r)[:2])
