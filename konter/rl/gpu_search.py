"""Determinized search for many decisions at once on the GPU.

Same method as konter/rl/search.py (sample hidden cards, play out every legal move, average), but
the hidden cards of all worlds of all decisions are sampled and played out in one batch.

sample_owners() draws from exactly the same distribution as search.sample_world: cards in random
order, most constrained first; each card goes to a seat with probability proportional to the seat's
weight among the seats that still allow a complete distribution. sample_world finds those seats by
backtracking, here Hall's condition tests them directly (with 3 seats only 7 subsets to check).
"""
from __future__ import annotations

import numpy as np
import torch

from ..cards import MATT, HIGH_KONTER, SMALL_KONTER
from .belief import eligibility, encode_belief
from .gpu_engine import GBatch, rollout_rewards

MIN_PROB = 0.01            # as in search.sample_world


def world_constraints(info):
    """(hidden[24], elig[24, 3], need[3]) for the relative seats 1..3, as in search.sample_world."""
    me, ctx = info.seat, info.ctx
    hidden = np.zeros(24, bool)
    elig = np.zeros((24, 3), bool)
    need = np.array([6 - len(info.played_by[(me + r) % 4]) for r in (1, 2, 3)], np.int64)
    forced = {}
    if info.matt_caller is not None and info.matt_caller != me:
        forced[MATT] = (info.matt_caller - me) % 4 - 1
    if info.konter_caller is not None and info.konter_caller != me:
        forced[HIGH_KONTER] = forced[SMALL_KONTER] = (info.konter_caller - me) % 4 - 1
    for c in info.unseen():
        hidden[c] = True
        if c in forced:
            elig[c, forced[c]] = True
        else:
            for r in range(3):
                elig[c, r] = not info.voids[(me + r + 1) % 4][ctx.eff_suit[c]]
    return hidden, elig, need


_SUBSETS = [(1,), (2,), (4,), (1, 2), (1, 4), (2, 4), (1, 2, 4)]


@torch.no_grad()
def sample_owners(hidden, elig, need, weights, gen):
    """Sample who holds each hidden card. All inputs have N rows (one per world):
    hidden (N,24) bool, elig (N,24,3) bool, need (N,3) long, weights (N,24,3) float.
    Returns (owner (N,24) long: 0..2 or -1 for cards that are not hidden, ok (N,) bool)."""
    dev, N = hidden.device, hidden.shape[0]
    bit = torch.tensor([1, 2, 4], device=dev)
    code = (elig.long() * bit).sum(2)                                   # (N,24) seat subset 0..7
    count = elig.sum(2)
    # random order, most constrained first, cards that are not hidden last
    key = torch.rand(N, 24, generator=gen, device=dev) + count * 2.0
    order = torch.where(hidden, key, 1e9).argsort(1)
    n_cards = hidden.sum(1)
    n_code = torch.zeros(N, 8, device=dev)                              # cards left per subset code
    n_code.scatter_add_(1, code, hidden.float())
    masks = torch.tensor([sum(s) for s in _SUBSETS], device=dev)        # 7 seat subsets
    codes = torch.arange(8, device=dev)
    inside = ((codes[None, :] & ~masks[:, None]) == 0).float()          # code is within the subset
    member = ((masks[:, None] & bit[None, :]) != 0).float()             # seat is in the subset
    cap = need.float().clone()
    owner = torch.full((N, 24), -1, dtype=torch.long, device=dev)
    ok = need.sum(1) == n_cards
    rows = torch.arange(N, device=dev)
    for i in range(int(n_cards.max())):
        active = i < n_cards
        c = order[:, i]
        cc = code[rows, c]
        n_code[rows, cc] -= active.float()
        demand = n_code @ inside.T                                      # (N,7) cards confined to subset
        slack = cap @ member.T - demand                                 # free places beyond the demand
        # giving the card to seat s takes one place from every subset that contains s
        fits = ((slack[:, None, :] - member.T[None, :, :]) >= 0).all(2)
        good = fits & elig[rows, c] & (cap > 0)
        w = weights[rows, c].clamp(min=MIN_PROB)
        e = -torch.log(torch.rand(N, 3, generator=gen, device=dev).clamp(min=1e-30)) / w
        s = torch.where(good, e, float("inf")).argmin(1)                # first of three exponential clocks
        ok &= good.any(1) | ~active
        owner[rows, c] = torch.where(active, s, owner[rows, c])
        cap[rows, s] -= active.float()
    return owner, ok


@torch.no_grad()
def belief_probs(belief, infos, device):
    """Belief-network probabilities (D, 24, 3) for the relative seats 1..3."""
    x = torch.from_numpy(np.stack([encode_belief(i) for i in infos])).to(device)
    m = torch.from_numpy(np.stack([eligibility(i)[1] for i in infos])).to(device)
    return belief(x, m).exp()


@torch.no_grad()
def search_matrices(model, belief, deals, infos, legals, n_worlds, gen, device="cuda",
                    mix=0.25, max_sims=150_000):
    """Per decision the (worlds x moves) matrix of rewards, as search.search_values(per_world=...).
    `deals[i]` is the real deal; only its public part and the mover's own hand are used."""
    D = len(deals)
    n_worlds = [n_worlds] * D if isinstance(n_worlds, int) else list(n_worlds)
    out = [None] * D
    start = 0
    while start < D:                                                    # chunks of at most max_sims
        end, sims = start, 0
        while end < D and (end == start or sims + n_worlds[end] * len(legals[end]) <= max_sims):
            sims += n_worlds[end] * len(legals[end])
            end += 1
        _search_chunk(model, belief, deals[start:end], infos[start:end], legals[start:end],
                      n_worlds[start:end], gen, device, mix, out, start)
        start = end
    return out


@torch.no_grad()
def make_sims(belief, deals, infos, legals, n_worlds, gen, device="cuda", mix=0.25):
    """One batch with every legal move of every decision played in each of its sampled worlds.
    Order: decision, then world, then move. Returns (batch after the move, team of the mover per
    simulation, ok per world: False if no consistent world exists)."""
    D = len(deals)
    t = lambda a: torch.from_numpy(a).to(device)
    cons = [world_constraints(i) for i in infos]
    hidden, elig, need = (t(np.stack([c[j] for c in cons])) for j in range(3))
    W = torch.tensor(n_worlds, device=device)
    wd = torch.repeat_interleave(torch.arange(D, device=device), W)     # decision of every world
    N = len(wd)
    weights = torch.ones(N, 24, 3, device=device)
    if belief is not None:
        p = belief_probs(belief, infos, device)
        use = torch.rand(N, generator=gen, device=device) >= mix
        weights = torch.where(use[:, None, None], p[wd], weights)
    owner, ok = sample_owners(hidden[wd], elig[wd], need[wd], weights, gen)
    root = GBatch.from_deals(deals, device)
    g = root.take(wd)
    me = g.current
    rows = torch.arange(N, device=device)
    for r in (1, 2, 3):                                                 # replace the hidden hands
        g.hand[rows, (me + r) % 4] = owner == r - 1
    L = torch.tensor([len(x) for x in legals], device=device)
    sw = torch.repeat_interleave(rows, L[wd])                           # world of every simulation
    maxl = int(L.max())
    acts = torch.zeros(D, maxl, dtype=torch.long, device=device)
    for i, x in enumerate(legals):
        acts[i, :len(x)] = torch.tensor(x, device=device)
    first = torch.cumsum(L[wd], 0) - L[wd]
    k = torch.arange(len(sw), device=device) - first[sw]
    g = g.take(sw)
    team = g.current % 2
    g.step(acts[wd[sw], k])
    return g, team, ok


def _search_chunk(model, belief, deals, infos, legals, n_worlds, gen, device, mix, out, base):
    g, team, ok = make_sims(belief, deals, infos, legals, n_worlds, gen, device, mix)
    r = rollout_rewards(model, g, team).cpu().numpy()
    ok = ok.cpu().numpy()
    pos = w0 = 0
    for i in range(len(deals)):
        n = n_worlds[i] * len(legals[i])
        m = r[pos:pos + n].reshape(n_worlds[i], len(legals[i]))
        good = ok[w0:w0 + n_worlds[i]]
        out[base + i] = m if good.all() else m[good]
        pos += n
        w0 += n_worlds[i]
