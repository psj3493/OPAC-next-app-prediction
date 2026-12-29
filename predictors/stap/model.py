"""The network of STAP: a causal transformer over open and close tokens with virtual app numbers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_NUMBERS = 200            # virtual app numbers


class RMSNorm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (x.float() * scale).type_as(x) * self.weight


def rotate(x, cos, sin):
    """Rotary position embedding; x is (batch, heads, tokens, size)."""
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, size, heads, inner):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(size), RMSNorm(size)
        self.qkv, self.out = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.gate, self.project = nn.Linear(size, 2 * inner), nn.Linear(inner, size)

    def forward(self, x, cos, sin):
        n, length, size = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, length, 3, self.heads, size // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin).type_as(v), rotate(k, cos, sin).type_as(v)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attention.transpose(1, 2).reshape(n, length, size))
        a, b = self.gate(self.norm2(x)).chunk(2, -1)
        return x + self.project(F.silu(a) * b)


class STAP(nn.Module):
    def __init__(self, size=256, layers=8, heads=4, inner=512, rotary_base=1e5):
        super().__init__()
        self.app, self.action = nn.Embedding(N_NUMBERS, size), nn.Embedding(2, size)
        self.hour, self.fuse = nn.Linear(2, size), nn.Linear(3 * size, size)
        self.blocks = nn.ModuleList([Block(size, heads, inner) for _ in range(layers)])
        self.norm, self.last = RMSNorm(size), nn.Linear(size, N_NUMBERS)
        part = size // heads
        self.register_buffer("speed", rotary_base ** (-2 * torch.arange(part // 2).double() / part), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0, .02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, number, action, minutes, hour):
        """All (batch, tokens). minutes: since the start of the window, the position of the rotary embedding."""
        angle = 2 * math.pi * hour / 24
        clock = self.hour(torch.stack([angle.sin(), angle.cos()], -1))
        x = self.fuse(torch.cat([self.app(number), self.action(action), clock], -1))
        phase = minutes.double()[:, None, :, None] * self.speed.double()
        cos, sin = phase.cos().float(), phase.sin().float()
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.last(self.norm(x))
