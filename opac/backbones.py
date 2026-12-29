"""The six backbones. Each has hidden(x, sec, user) -> state and an output layer `last`.

x: (n, 20, 4) app + 1, gap class, hour, weekday, newest first. sec: (n, 20) seconds to the newest opening.
A backbone reads the newest `length` places. `size` is the hidden size or the number of layers.

GRU, LSTM, Transformer and Mamba share one kind of input embedding. The two app-prediction models follow the
published architectures: AppUsage2Vec (Zhao et al., 2019) is our own implementation, because its public code has
no licence, and AttenTransformer is adapted from the authors' code (MIT licence, see THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EventEmbedding(nn.Module):
    """Sum of the embeddings of app, gap class, hour and weekday."""

    def __init__(self, n_apps, dim):
        super().__init__()
        self.app = nn.Embedding(n_apps + 1, dim, padding_idx=0)
        self.gap = nn.Embedding(8, dim)
        self.hour = nn.Embedding(24, dim)
        self.day = nn.Embedding(7, dim)

    def context(self, x):
        """Gap, hour and weekday of the newest opening."""
        return self.gap(x[:, 0, 1]) + self.hour(x[:, 0, 2]) + self.day(x[:, 0, 3])

    def forward(self, x):
        app, gap, hour, day = x.unbind(-1)
        known = (app > 0).unsqueeze(-1).float()
        return (self.app(app) + self.gap(gap) + self.hour(hour) + self.day(day)) * known


class Recurrent(nn.Module):
    batch = 512
    cell = nn.GRU

    def __init__(self, n_apps, n_users, length=20, size=64, dim=64):
        super().__init__()
        self.length = length
        self.embed = EventEmbedding(n_apps, dim)
        self.rnn = self.cell(dim, size, batch_first=True)
        self.context = nn.Linear(size + dim, size)
        self.last = nn.Linear(size, n_apps)

    def hidden(self, x, sec, user):
        x = x[:, :self.length]
        out, _ = self.rnn(self.embed(x.flip(1)))
        return torch.tanh(self.context(torch.cat([out[:, -1], self.embed.context(x)], 1)))


class GRU(Recurrent):
    cell = nn.GRU


class LSTM(Recurrent):
    cell = nn.LSTM


class TransformerLayer(nn.Module):
    def __init__(self, dim, heads=4, inner=64):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, inner), nn.GELU(), nn.Linear(inner, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, z):
        n, length, dim = z.shape
        q, k, v = self.qkv(z).view(n, length, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4).unbind()
        a = F.scaled_dot_product_attention(q, k, v)
        z = self.norm1(z + self.out(a.transpose(1, 2).reshape(n, length, dim)))
        return self.norm2(z + self.ff(z))


class Transformer(nn.Module):
    batch = 512

    def __init__(self, n_apps, n_users, length=20, size=1, dim=32):
        super().__init__()
        self.length = length
        self.embed = EventEmbedding(n_apps, dim)
        self.position = nn.Parameter(torch.randn(length + 1, dim) * .25)
        self.layers = nn.ModuleList([TransformerLayer(dim) for _ in range(size)])
        self.last = nn.Linear(dim, n_apps)

    def hidden(self, x, sec, user):
        """Places: context of the newest opening, current app, earlier openings."""
        x = x[:, :self.length]
        e = self.embed
        app, gap, hour, day = x[:, 1:].unbind(-1)
        known = (app > 0).unsqueeze(-1)
        earlier = e.app(app) + .35 * known * (e.gap(gap) + e.hour(hour) + e.day(day))
        z = torch.cat([e.context(x)[:, None], e.app(x[:, 0, 0])[:, None], earlier], 1) + self.position
        for layer in self.layers:
            z = layer(z)
        return z.mean(1)


class MambaBlock(nn.Module):
    """Selective state-space block (Gu & Dao, 2024) in plain PyTorch with a sequential scan."""

    def __init__(self, dim, states=16, expand=2, kernel=4):
        super().__init__()
        inner, rank = expand * dim, math.ceil(dim / 16)
        self.split = [rank, states, states]
        self.inp = nn.Linear(dim, 2 * inner)
        self.conv = nn.Conv1d(inner, inner, kernel, groups=inner, padding=kernel - 1)
        self.params = nn.Linear(inner, rank + 2 * states, bias=False)
        self.delta = nn.Linear(rank, inner)
        dt = torch.exp(torch.rand(inner) * (math.log(.1) - math.log(.001)) + math.log(.001)).clamp(min=1e-4)
        with torch.no_grad():
            self.delta.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.log_a = nn.Parameter(torch.log(torch.arange(1, states + 1).float()).repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.out = nn.Linear(inner, dim)

    def forward(self, x):
        length = x.shape[1]
        x, gate = self.inp(x).chunk(2, -1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :length].transpose(1, 2))
        delta, b, c = self.params(x).split(self.split, -1)
        delta = F.softplus(self.delta(delta)).unsqueeze(-1)
        keep = torch.exp(delta * -torch.exp(self.log_a))
        add = delta * b.unsqueeze(2) * x.unsqueeze(-1)
        state, out = x.new_zeros(add[:, 0].shape), []
        for t in range(length):
            state = keep[:, t] * state + add[:, t]
            out.append((state * c[:, t].unsqueeze(1)).sum(-1))
        return self.out((torch.stack(out, 1) + x * self.skip) * F.silu(gate))


class Mamba(nn.Module):
    """Layer design and batch size of Mamba4Rec."""
    batch = 2048

    def __init__(self, n_apps, n_users, length=20, size=1, dim=64, dropout=.2):
        super().__init__()
        self.length = length
        self.embed = EventEmbedding(n_apps, dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([MambaBlock(dim) for _ in range(size)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(size)])
        self.ff = nn.ModuleList([nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout))
            for _ in range(size)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(size)])
        self.context = nn.Linear(2 * dim, dim)
        self.last = nn.Linear(dim, n_apps)

    def hidden(self, x, sec, user):
        x = x[:, :self.length]
        z = self.norm(self.drop(self.embed(x.flip(1))))
        for block, n1, ff, n2 in zip(self.blocks, self.norm1, self.ff, self.norm2):
            z = n1(z + self.drop(block(z)))
            z = n2(z + ff(z))
        return torch.tanh(self.context(torch.cat([z[:, -1], self.embed.context(x)], 1)))


class AppUsage2Vec(nn.Module):
    """Attention over the recent apps and their time gaps, a user branch and an app branch joined by a product,
    and the time of the opening, trained with cross-entropy. As in the public implementation, weekday and hour
    are marked in one vector of 31 places whose first seven places both share."""
    batch = 512
    layers = 2

    def __init__(self, n_apps, n_users, length=5, size=128):
        super().__init__()
        self.length = length
        self.app = nn.Embedding(n_apps + 1, size, padding_idx=0)
        self.user = nn.Embedding(n_users, size)
        self.attention = nn.Linear(length * (size + 1), length)
        self.user_branch = nn.ModuleList([nn.Linear(size, size) for _ in range(self.layers)])
        self.app_branch = nn.ModuleList([nn.Linear(size, size) for _ in range(self.layers)])
        self.last = nn.Linear(size + 31, n_apps)

    def hidden(self, x, sec, user):
        apps = self.app(x[:, :self.length, 0])
        minutes = sec[:, :self.length, None].to(apps.dtype) / 60
        score = torch.tanh(self.attention(torch.cat([apps, minutes], 2).flatten(1)))
        share = F.normalize(score, p=1, dim=1)
        a, u = (share[..., None] * apps).sum(1), self.user(user)
        for user_layer, app_layer in zip(self.user_branch, self.app_branch):
            u, a = torch.tanh(user_layer(u)), torch.tanh(app_layer(a))
        clock = torch.zeros(len(x), 31, device=x.device, dtype=a.dtype)
        clock.scatter_(1, x[:, 0, 3:4], 1.).scatter_(1, x[:, 0, 2:3], 1.)
        return torch.cat([u * a, clock], 1)


class AttenTransformer(nn.Module):
    """Atten-Transformer (LongLee220/TGT). App number and minutes to the newest opening enter a learned Fourier
    map. The authors use two versions: variant "G" for LSApp and "S", with a fusion layer, for Tsinghua."""
    batch = 512

    def __init__(self, n_apps, n_users, length=20, size=128, variant="S"):
        super().__init__()
        assert variant in ("G", "S")
        self.length, self.variant = length, variant
        dropout = .2 if variant == "G" else .1
        self.fourier = nn.Parameter(torch.randn(size // 2, 2))
        self.phase = nn.Parameter(torch.randn(size // 2))
        self.user = nn.Embedding(n_users, size)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(size, 4, dropout=dropout, batch_first=True), 2, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        width = 2 * size if variant == "G" else size
        self.time = nn.Linear(24, width)
        if variant == "S":
            self.fuse = nn.Linear(2 * size, size)
        self.last = nn.Linear(width, n_apps)

    def hidden(self, x, sec, user):
        pair = torch.stack([x[:, :self.length, 0].float(), sec[:, :self.length].float() / 60], -1)
        angle = pair @ self.fourier.T + self.phase
        z = self.encoder(torch.cat([angle.sin(), angle.cos()], -1)).mean(1)
        z = self.drop(torch.cat([z, self.user(user)], 1))
        if self.variant == "S":
            z = F.relu(self.fuse(z))
        grid = torch.linspace(0, 2 * math.pi, 12, device=x.device)
        clock = grid[None] - 2 * math.pi / 24 * x[:, 0, 2].float()[:, None]
        return F.relu(z * torch.sigmoid(self.time(torch.cat([clock.sin(), clock.cos()], 1))))

    def output(self, h):
        return self.last(self.drop(h))


MODELS = {m.__name__: m for m in (GRU, LSTM, Transformer, AppUsage2Vec, AttenTransformer, Mamba)}


def make(model: str, n_apps: int, n_users: int, **settings) -> nn.Module:
    """settings: length, size and, for AttenTransformer, variant."""
    return MODELS[model](n_apps, n_users, **settings)


def scores(net, x, sec, user):
    """Scores of all apps (the current app cannot be next) and the hidden state."""
    h = net.hidden(x, sec, user)
    z = net.output(h) if hasattr(net, "output") else net.last(h)
    return z.scatter(1, x[:, :1, 0] - 1, -1000.), h
