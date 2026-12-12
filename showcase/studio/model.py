"""Geometry-aware transformer actor-critic.

Tokens are the elements and the photo subjects, so one network handles any number of them.
Attention gets a learned bias from pairwise geometry (edge and centre offsets), which is what
overlap, alignment and reading order are made of.
"""
from __future__ import annotations

import torch
from torch import nn

from .env import HORIZON, MAX_E, N_MOVES, State, legal

F_TOK, F_PAIR = 18, 9


def features(s: State, t: int):
    """Token features [B, T, 18], pair features [B, T, T, 9], token mask [B, T]."""
    rect = torch.cat([s.rect, s.subj], 1)
    mask = torch.cat([s.mask, s.smask], 1)
    B, T = mask.shape
    x, y, w, h = rect.unbind(-1)
    role = torch.zeros(B, T, 7, device=rect.device)
    role[:, :MAX_E].scatter_(2, s.role[..., None], 1.0)
    role[:, MAX_E:, 6] = 1.0
    pos = torch.zeros(B, T, device=rect.device)
    pos[:, :MAX_E] = torch.arange(MAX_E, device=rect.device) / MAX_E
    left = torch.full_like(x, 1 - t / HORIZON)
    count = (s.mask.sum(1, keepdim=True) / MAX_E).expand(B, T)
    tok = torch.cat([torch.stack([x, y, w, h, x + w, y + h, x + w / 2, y + h / 2], -1) * 2 - 1,
                     role, torch.stack([pos, left, count], -1)], -1)
    e = torch.stack([x, x + w / 2, x + w, y, y + h / 2, y + h], -1)
    d = e[:, None, :] - e[:, :, None]                                   # same-kind offsets j - i
    touch = torch.stack([x[:, None, :] - (x + w)[:, :, None],           # gap to the right of i
                         y[:, None, :] - (y + h)[:, :, None],           # gap below i
                         pos[:, None, :] - pos[:, :, None]], -1)
    return tok, torch.cat([d, touch], -1) * 4, mask


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, x, bias):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2) / (D // self.h) ** 0.5 + bias).softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


class Policy(nn.Module):
    def __init__(self, d=96, layers=3, heads=4, pair_bias=True):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, pair_bias=pair_bias)
        self.embed = nn.Linear(F_TOK, d)
        self.pair = nn.Sequential(nn.Linear(F_PAIR, 48), nn.ReLU(), nn.Linear(48, heads * layers))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.move, self.stay = nn.Linear(d, N_MOVES), nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        for head in (self.move, self.stay):
            nn.init.orthogonal_(head.weight, 0.01)
            nn.init.zeros_(head.bias)

    def forward(self, s: State, t: int):
        return self.run(*features(s, t), legal(s))

    def run(self, tok, pair, mask, ok):
        B, T, _ = tok.shape
        x = self.embed(tok)
        heads, layers = self.cfg["heads"], self.cfg["layers"]
        if self.cfg["pair_bias"]:
            bias = self.pair(pair).permute(0, 3, 1, 2).view(B, layers, heads, T, T)
        else:
            bias = x.new_zeros(B, layers, heads, T, T)
        bias = bias.masked_fill(~mask[:, None, None, None, :], -1e9)
        for i, b in enumerate(self.blocks):
            x = b(x, bias[:, i])
        x = self.norm(x)
        pooled = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        logits = torch.cat([self.move(x[:, :MAX_E]).flatten(1), self.stay(pooled)], 1)
        return logits.masked_fill(~ok, -1e9), self.value(pooled).squeeze(-1)
