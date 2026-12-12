"""Search baselines. Unlike the policy, they call the true score; we count every call."""
from __future__ import annotations

import torch

from .env import HORIZON, MAX_E, N_MOVES, STAY, legal, score, step


@torch.no_grad()
def greedy(s, steps=HORIZON):
    """Try every move, take the best, stop at a local optimum. Returns (state, queries per brief)."""
    B, A = len(s.mask), STAY + 1
    q = torch.zeros(B, device=s.rect.device)
    active = torch.ones(B, dtype=torch.bool, device=s.rect.device)
    cur = score(s)
    for _ in range(steps):
        ok = legal(s)
        acts = torch.arange(A, device=s.rect.device).repeat(B)
        val = score(step(s.repeat(A), acts)).view(B, A).masked_fill(~ok, -1e9)
        q += (ok.sum(1) - 1) * active               # "stay" needs no new query
        best, a = val.max(1)
        better = active & (best > cur + 1e-6)
        s = step(s, torch.where(better, a, torch.full_like(a, STAY)))
        cur, active = torch.where(better, best, cur), better
        if not active.any():
            break
    return s, q


@torch.no_grad()
def anneal(s, queries, gen, t0=0.15, t1=0.02):
    """Simulated annealing over the same moves with a fixed query budget. Keeps the best state seen."""
    dev, B = s.rect.device, len(s.mask)
    n = s.mask.sum(1).cpu()
    cur = score(s)
    best, best_rect = cur.clone(), s.rect.clone()
    for i in range(queries):
        temp = t0 * (t1 / t0) ** (i / max(queries - 1, 1))
        el = (torch.rand(B, generator=gen) * n).long().clamp(max=MAX_E - 1)
        a = (el * N_MOVES + torch.randint(0, N_MOVES, (B,), generator=gen)).to(dev)
        cand = step(s, a)
        new = score(cand)
        take = (new >= cur) | (torch.rand(B, generator=gen).to(dev) < ((new - cur) / temp).exp())
        s.rect = torch.where(take[:, None, None], cand.rect, s.rect)
        cur = torch.where(take, new, cur)
        up = cur > best
        best = torch.where(up, cur, best)
        best_rect = torch.where(up[:, None, None], s.rect, best_rect)
    s.rect = best_rect
    return s


@torch.no_grad()
def policy_best_of(model, s, k, seed=0):
    """Sample k layouts from the policy and keep the highest scoring one: exactly k queries per brief."""
    torch.manual_seed(seed)
    B = len(s.mask)
    r = s.repeat(k)
    for t in range(HORIZON):
        r = step(r, torch.multinomial(model(r, t)[0].softmax(-1), 1).squeeze(1))
    pick = score(r).view(B, k).argmax(1) + torch.arange(B, device=s.rect.device) * k
    return r.index(pick)
