"""Target-free poster layout as a batched RL environment.

A *brief* is a set of elements (headline, subhead, body, CTA, logo, badge) with fixed
sizes, plus 1-2 "subject" boxes in the background photo that must stay visible. The agent
moves elements. Nothing in the observation says where an element should go.

All positions live on a 1/40 lattice, so exact alignment is reachable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

G = 0.025                      # lattice step
MARGIN = 0.05
MAX_E, MAX_S = 8, 2            # padded element / subject counts
ROLES = ["headline", "subhead", "body", "cta", "logo", "badge"]
CHAIN = 4                      # roles 0..3 must be read top to bottom
# (min w, max w, min h, max h) in lattice units; widths are even so centres stay on the lattice
SIZES = torch.tensor([[18, 28, 4, 6], [14, 22, 2, 4], [12, 20, 4, 8],
                      [8, 14, 2, 4], [4, 8, 2, 4], [4, 8, 4, 6]])
MOVES = torch.tensor([[dx * s, dy * s] for s in (1, 5) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))],
                     dtype=torch.float32) * G
N_MOVES = len(MOVES)           # 8 moves per element, plus one global "leave it" action
STAY = MAX_E * N_MOVES
HORIZON = 40
WEIGHTS = dict(overlap=1.5, subject=1.5, order=1.0, align=0.35, gap=0.35, broken=0.5)


@dataclass
class State:
    rect: torch.Tensor         # [B, MAX_E, 4] x, y, w, h
    mask: torch.Tensor         # [B, MAX_E] bool
    role: torch.Tensor         # [B, MAX_E] long
    subj: torch.Tensor         # [B, MAX_S, 4]
    smask: torch.Tensor        # [B, MAX_S] bool

    def index(self, i):
        return State(self.rect[i], self.mask[i], self.role[i], self.subj[i], self.smask[i])

    def repeat(self, k):
        return State(*(t.repeat_interleave(k, 0) for t in (self.rect, self.mask, self.role, self.subj, self.smask)))


def sample_briefs(batch: int, gen: torch.Generator, n_min=3, n_max=6) -> State:
    """Random briefs. Generated on the CPU so a seed means the same brief on any device."""
    ri = lambda lo, hi: lo + (torch.rand(torch.broadcast_shapes(lo.shape, hi.shape), generator=gen) * (hi - lo + 1)).long()
    n = torch.randint(n_min, n_max + 1, (batch,), generator=gen)
    mask = torch.arange(MAX_E)[None] < n[:, None]
    extra = torch.randint(1, 6, (batch, MAX_E), generator=gen)
    extra = torch.where(extra == 3, torch.tensor(2), extra)        # exactly one CTA
    role = extra.clone()
    role[:, 0], role[:, 1] = 0, 3                                  # always a headline and a CTA
    role = torch.where(mask, role, torch.tensor(99)).sort(1).values.clamp(max=5)  # reading order
    lim = SIZES[role]
    w = ri(lim[..., 0] // 2, lim[..., 1] // 2) * 2
    h = ri(lim[..., 2], lim[..., 3])
    lo, hi = round(MARGIN / G), round((1 - MARGIN) / G)
    x = ri(torch.full_like(w, lo), hi - w)
    y = ri(torch.full_like(h, lo), hi - h)
    rect = torch.stack([x, y, w, h], -1).float() * G * mask[..., None]

    k = torch.randint(1, MAX_S + 1, (batch,), generator=gen)
    smask = torch.arange(MAX_S)[None] < k[:, None]
    sw = torch.randint(8, 15, (batch, MAX_S), generator=gen)
    sh = torch.randint(8, 17, (batch, MAX_S), generator=gen)
    sx, sy = ri(torch.zeros_like(sw), 40 - sw), ri(torch.zeros_like(sh), 40 - sh)
    subj = torch.stack([sx, sy, sw, sh], -1).float() * G * smask[..., None]
    return State(rect, mask, role, subj, smask)


def to(s: State, device) -> State:
    return State(*(t.to(device) for t in (s.rect, s.mask, s.role, s.subj, s.smask)))


def _inter(a, b):
    lo = torch.maximum(a[..., :2], b[..., :2])
    hi = torch.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    return (hi - lo).clamp(min=0).prod(-1)


def penalties(s: State) -> dict[str, torch.Tensor]:
    """Each term is >= 0 and 0 is perfect. Returns tensors of shape [B]."""
    r, m = s.rect, s.mask
    n = m.sum(1).clamp(min=1).float()
    area = (r[..., 2] * r[..., 3]).clamp(min=1e-6)
    eye = torch.eye(r.shape[1], dtype=torch.bool, device=r.device)
    pair = m[:, :, None] & m[:, None, :] & ~eye

    inter = _inter(r[:, :, None], r[:, None, :]) * pair
    overlap = (inter / torch.minimum(area[:, :, None], area[:, None, :])).sum((1, 2)) / 2 / n
    on_subj = _inter(r[:, :, None], s.subj[:, None, :]) * (m[:, :, None] & s.smask[:, None, :])
    subject = (on_subj / area[:, :, None]).sum((1, 2)) / n

    # reading order + grouping, over consecutive elements of the headline->CTA chain
    chain = m[:, :-1] & m[:, 1:] & (s.role[:, 1:] < CHAIN)
    gap = r[:, 1:, 1] - (r[:, :-1, 1] + r[:, :-1, 3])
    links = chain.sum(1).clamp(min=1).float()
    order = ((-gap).clamp(0, 0.3) / 0.3 * chain).sum(1) / links
    spread = ((gap - 0.10).clamp(0, 0.3) / 0.3 * chain).sum(1) / links

    # every element should share a left edge, centre or right edge with another one
    xs = torch.stack([r[..., 0], r[..., 0] + r[..., 2] / 2, r[..., 0] + r[..., 2]], -1)
    d = (xs[:, :, None] - xs[:, None, :]).abs().amin(-1).masked_fill(~pair, 1.0).amin(2)
    align = (d.clamp(max=0.1) / 0.1 * m).sum(1) / n

    # share of elements that break a hard rule at all: without this, a sliver of overlap is almost free
    late = chain & (gap < -1e-4)
    bad = (inter > 1e-6).any(2) | (on_subj > 1e-6).any(2)
    bad[:, 1:] |= late
    bad[:, :-1] |= late
    return dict(overlap=overlap, subject=subject, order=order, align=align, gap=spread, broken=bad.float().sum(1) / n)


def score(s: State) -> torch.Tensor:
    p = penalties(s)
    return 1.0 - sum(WEIGHTS[k] * p[k] for k in WEIGHTS)


def is_clean(s: State) -> torch.Tensor:
    """Strict pass/fail a designer would recognise: nothing overlaps, subject visible, reading order right."""
    return penalties(s)["broken"] == 0


def step(s: State, action: torch.Tensor) -> State:
    """action = element * 8 + move, or STAY. Elements are clamped inside the margins."""
    b = torch.arange(len(action), device=action.device)
    el, mv = (action // N_MOVES).clamp(max=MAX_E - 1), action % N_MOVES
    moving = (action != STAY).float()[:, None]
    rect = s.rect.clone()
    xy, wh = rect[b, el, :2], rect[b, el, 2:]
    new = xy + MOVES.to(rect.device)[mv] * moving
    new = torch.minimum(new.clamp(min=MARGIN), 1 - MARGIN - wh)
    new = torch.round(new / G) * G
    rect[b, el, :2] = torch.where(moving.bool(), new, xy)
    return State(rect, s.mask, s.role, s.subj, s.smask)


def legal(s: State) -> torch.Tensor:
    a = s.mask[:, :, None].expand(-1, -1, N_MOVES).reshape(len(s.mask), -1)
    return torch.cat([a, torch.ones_like(a[:, :1])], 1)
