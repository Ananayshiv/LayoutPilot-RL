import copy

import torch

from studio.env import (G, HORIZON, MARGIN, MAX_E, N_MOVES, STAY, State, is_clean, legal, penalties, sample_briefs, score, step)
from studio.model import Policy
from studio.search import anneal, greedy
from studio.train import gae


def briefs(n=64, seed=0, **k):
    return sample_briefs(n, torch.Generator().manual_seed(seed), **k)


def hand(rects, roles, subj=(0.8, 0.8, 0.1, 0.1)):
    r = torch.zeros(1, MAX_E, 4)
    r[0, :len(rects)] = torch.tensor(rects)
    role = torch.full((1, MAX_E), 5)
    role[0, :len(roles)] = torch.tensor(roles)
    sub = torch.zeros(1, 2, 4)
    sub[0, 0] = torch.tensor(subj)
    return State(r, torch.arange(MAX_E)[None] < len(rects), role, sub, torch.tensor([[True, False]]))


def test_perfect_layout_scores_one():
    s = hand([[.1, .1, .5, .1], [.1, .25, .3, .05]], [0, 3])
    assert abs(score(s).item() - 1) < 1e-5 and is_clean(s).item()


def test_each_hard_rule_is_detected():
    overlap = hand([[.1, .1, .5, .1], [.1, .15, .3, .05]], [0, 3])
    covered = hand([[.1, .1, .5, .1], [.1, .25, .3, .05]], [0, 3], subj=(.1, .1, .2, .2))
    reversed_ = hand([[.1, .4, .5, .1], [.1, .25, .3, .05]], [0, 3])
    assert penalties(overlap)["overlap"] > 0 and penalties(covered)["subject"] > 0 and penalties(reversed_)["order"] > 0
    assert not (is_clean(overlap) | is_clean(covered) | is_clean(reversed_)).any()


def test_briefs_are_reproducible_and_valid():
    a, b = briefs(seed=5), briefs(seed=5)
    assert torch.equal(a.rect, b.rect)
    assert ((a.role == 3) & a.mask).sum(1).eq(1).all() and a.role[:, 0].eq(0).all()


def test_steps_stay_on_the_lattice_and_inside_margins():
    s, g = briefs(), torch.Generator().manual_seed(1)
    for _ in range(50):
        p = legal(s).float()
        s = step(s, torch.multinomial(p, 1, generator=g).squeeze(1))
    r = s.rect[s.mask]
    assert (r[:, :2] >= MARGIN - 1e-5).all() and (r[:, :2] + r[:, 2:] <= 1 - MARGIN + 1e-5).all()
    assert ((r / G) - (r / G).round()).abs().max() < 1e-3


def test_stay_changes_nothing_and_padding_is_illegal():
    s = briefs()
    assert torch.equal(step(s, torch.full((64,), STAY)).rect, s.rect)
    assert torch.equal(legal(s)[:, :STAY].view(64, MAX_E, N_MOVES).all(2), s.mask)


def test_policy_ignores_padded_elements():
    s, m = briefs(), Policy().eval()
    noisy = copy.copy(s)
    noisy.rect = torch.where(s.mask[..., None], s.rect, torch.rand_like(s.rect))
    a, b = m(s, 0)[0], m(noisy, 0)[0]
    ok = legal(s)
    assert torch.allclose(a[ok], b[ok], atol=1e-4) and (a[~ok] < -1e8).all()


def test_gae_matches_discounted_return_when_lambda_is_one():
    r, v = torch.randn(HORIZON, 3), torch.randn(HORIZON, 3)
    ret = gae(r, v, 0.9, 1.0) + v
    want = sum(0.9 ** t * r[t] for t in range(HORIZON))
    assert torch.allclose(ret[0], want, atol=1e-4)


def test_search_never_returns_something_worse():
    s = briefs(16)
    assert (score(greedy(s)[0]) >= score(s) - 1e-6).all()
    assert (score(anneal(copy.copy(s), 50, torch.Generator().manual_seed(0))) >= score(s) - 1e-6).all()
