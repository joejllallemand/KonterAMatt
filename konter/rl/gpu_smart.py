"""Smarter play-outs: the next players inside a play-out choose with a small search of their own.

The normal search lets the plain network play every simulated turn after the first move, so its
mistakes appear in all worlds and more worlds do not remove them. Here the players of the next
`plies` turns, from trick `min_trick` on, search with `worlds` worlds instead. Each one only uses
what he would know: his own (simulated) hand and the public cards. In earlier tricks a small search
is worse than the network alone (docs/SEARCH_SPEED.md), so the network keeps playing there.

Simulated players of one decision who know exactly the same things are searched only once.
Used through the bot option "#inner=16,plies=2,from=3" of eval_gpu; not available on the CPU.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cards import MATT, HIGH_KONTER, SMALL_KONTER
from . import fastfeat as FF
from .features import STATE_DIM, STRAT_STATE_DIM
from .gpu_engine import GBatch, K, PH_PLAY, greedy_actions, rollout_rewards
from .gpu_search import make_sims, sample_owners

STATS = {"turns": 0, "searched": 0, "playouts": 0}      # simulated turns, after merging, inner play-outs


class History:
    """Trick history (needed by the belief network), kept beside a GBatch."""

    def __init__(self, card_trick, leaders, winners):
        self.card_trick, self.leaders, self.winners = card_trick, leaders, winners

    @classmethod
    def from_deals(cls, deals, device):
        ct = np.full((len(deals), 24), -1, np.int64)
        le, wi = np.full((len(deals), 6), -1, np.int64), np.full((len(deals), 6), -1, np.int64)
        for b, d in enumerate(deals):
            for t, (leader, plays, winner) in enumerate(d.history):
                le[b, t], wi[b, t] = leader, winner
                for _, c in plays:
                    ct[b, c] = t
            if d.trick:
                le[b, d.trick_no] = d.leader
                for _, c in d.trick:
                    ct[b, c] = d.trick_no
        return cls(*(torch.from_numpy(a).to(device) for a in (ct, le, wi)))

    def take(self, idx):
        return History(self.card_trick[idx], self.leaders[idx], self.winners[idx])

    def update(self, trick_no, leader, g):
        """Record one step: `trick_no` and `leader` from before it, `g` after it."""
        rows = torch.arange(g.B, device=g.device)
        new = g.played_by.any(1) & (self.card_trick < 0)
        self.card_trick = torch.where(new, trick_no[:, None], self.card_trick)
        t = trick_no.clamp(max=5)
        self.leaders[rows, t] = torch.where(new.any(1), leader, self.leaders[rows, t])
        self.winners[rows, t] = torch.where(g.trick_no > trick_no, g.leader, self.winners[rows, t])


def constraints(g: GBatch):
    """gpu_search.world_constraints for the current player of every deal of `g`."""
    rows = torch.arange(g.B, device=g.device)
    seats = (g.current[:, None] + torch.arange(1, 4, device=g.device)) % 4            # (B,3)
    hidden = ~(g.hand[rows, g.current] | g.played_by.any(1))
    need = 6 - g.played_by[rows[:, None], seats].sum(2)
    void = g.voids[rows[:, None], seats]                                              # (B,3,5)
    eff = g.T.eff[g.trump]                                                            # (B,24)
    elig = ~void.gather(2, eff[:, None, :].expand(-1, 3, -1)).transpose(1, 2)
    for caller, cards in ((g.matt_caller, (MATT,)), (g.konter_caller, (HIGH_KONTER, SMALL_KONTER))):
        known = (caller >= 0) & (caller != g.current)
        for c in cards:
            elig[:, c] = torch.where(known[:, None], seats == caller[:, None], elig[:, c])
    return hidden, elig & hidden[:, :, None], need


def belief_input(g: GBatch, h: History):
    """belief.encode_belief for the current player of every deal of `g`."""
    B, dev = g.B, g.device
    x, _ = g._encode_state()
    rows = torch.arange(B, device=dev)
    out = torch.zeros(B, 6 * 4 * 24 + 48, device=dev)
    seat = g.played_by.long().argmax(1)                                               # (B,24)
    rel = (seat - g.current[:, None]) % 4
    b, c = (h.card_trick >= 0).nonzero(as_tuple=True)
    out[b, (h.card_trick[b, c] * 4 + rel[b, c]) * 24 + c] = 1.0
    for off, who in ((576, h.leaders), (600, h.winners)):
        b, t = (who >= 0).nonzero(as_tuple=True)
        out[b, off + t * 4 + (who[b, t] - g.current[b]) % 4] = 1.0
    return torch.cat([x[:, :STATE_DIM], x[:, FF.SS0:FF.SS0 + STRAT_STATE_DIM], out], 1)


@torch.no_grad()
def small_search(model, belief, g: GBatch, h: History, worlds, bonus, gen, mix=0.25, max_sims=300_000):
    """The move a `worlds`-world search picks for the current player of every deal of `g`."""
    act, valid = g.slots()
    pick = greedy_actions(model, g)
    per = max(1, max_sims // (worlds * K))
    out = []
    for s in range(0, g.B, per):
        i = torch.arange(s, min(s + per, g.B), device=g.device)
        out.append(_small_search(model, belief, g.take(i), h.take(i), act[i], valid[i], pick[i],
                                 worlds, bonus, gen, mix))
    return torch.cat(out)


def _small_search(model, belief, g, h, act, valid, net, W, bonus, gen, mix):
    dev, B = g.device, g.B
    hidden, elig, need = constraints(g)
    wd = torch.arange(B, device=dev).repeat_interleave(W)
    N = len(wd)
    weights = torch.ones(N, 24, 3, device=dev)
    if belief is not None:
        p = belief(belief_input(g, h), elig & (need > 0)[:, None, :]).exp()
        use = torch.rand(N, generator=gen, device=dev) >= mix
        weights = torch.where(use[:, None, None], p[wd], weights)
    owner, ok = sample_owners(hidden[wd], elig[wd], need[wd], weights, gen)
    w = g.take(wd)
    rows, me = torch.arange(N, device=dev), w.current
    for r in (1, 2, 3):
        w.hand[rows, (me + r) % 4] = owner == r - 1
    sw, slot = (valid[wd] & ok[:, None]).nonzero(as_tuple=True)
    sims = w.take(sw)
    team = sims.current % 2
    sims.step(act[wd[sw], slot])
    r = rollout_rewards(model, sims, team)
    STATS["playouts"] += len(sw)
    total = torch.zeros(B * K, dtype=torch.float64, device=dev)
    total.scatter_add_(0, wd[sw] * K + slot, r)
    n = torch.zeros(B, dtype=torch.float64, device=dev).scatter_add_(0, wd, ok.double())
    v = total.view(B, K) / n.clamp(min=1)[:, None] + bonus * (act == net[:, None])
    v = v.masked_fill(~valid, -float("inf"))
    best = act.gather(1, v.argmax(1, keepdim=True)).squeeze(1)
    return torch.where(n > 0, best, net)


def same_knowledge(g: GBatch, h: History, decision):
    """(representatives, group of every deal): deals of one decision whose current player knows
    exactly the same. 64-bit hash of everything the player sees."""
    rows = torch.arange(g.B, device=g.device)
    x = torch.cat([g.hand[rows, g.current].long(), g.played_by.flatten(1).long(), h.card_trick,
                   torch.stack([decision, g.current, g.matt_caller, g.konter_caller], 1)], 1)
    w = torch.from_numpy(np.random.default_rng(1).integers(-2**62, 2**62, x.shape[1])).to(g.device)
    key = (x * (w | 1)).sum(1)                                                        # wraps around
    uniq, group = torch.unique(key, return_inverse=True)
    rep = torch.zeros(len(uniq), dtype=torch.long, device=g.device)
    rep[group] = rows
    return rep, group


@torch.no_grad()
def smart_matrices(model, belief, deals, infos, legals, n_worlds, gen, device="cuda", mix=0.25,
                   max_sims=150_000, inner=16, plies=2, min_trick=3, bonus=0.2):
    """Like gpu_search.search_matrices, with smarter play-outs."""
    out, start = [], 0
    while start < len(deals):
        end, sims = start, 0
        while end < len(deals) and (end == start or sims + n_worlds[end] * len(legals[end]) <= max_sims):
            sims += n_worlds[end] * len(legals[end])
            end += 1
        s = slice(start, end)
        out += _chunk(model, belief, deals[s], infos[s], legals[s], n_worlds[s], gen, device, mix,
                      inner, plies, min_trick, bonus)
        start = end
    return out


def _chunk(model, belief, deals, infos, legals, n_worlds, gen, device, mix, inner, plies, min_trick, bonus):
    g, team, ok = make_sims(belief, deals, infos, legals, n_worlds, gen, device, mix)
    sizes = [n * len(l) for n, l in zip(n_worlds, legals)]
    dec = torch.arange(len(deals), device=device).repeat_interleave(torch.tensor(sizes, device=device))
    good = ok.repeat_interleave(torch.tensor([len(l) for l, n in zip(legals, n_worlds) for _ in range(n)],
                                             device=device))
    root = GBatch.from_deals(deals, device)
    h = History.from_deals(deals, device).take(dec)
    h.update(root.trick_no[dec], root.leader[dec], g)
    for _ in range(plies):
        a = greedy_actions(model, g)
        todo = ((g.phase == PH_PLAY) & (g.trick_no >= min_trick - 1) & good
                & (g.slots()[1].sum(1) > 1)).nonzero().squeeze(1)
        if len(todo):
            sub, sh = g.take(todo), h.take(todo)
            rep, group = same_knowledge(sub, sh, dec[todo])
            STATS["turns"] += len(todo)
            STATS["searched"] += len(rep)
            a[todo] = small_search(model, belief, sub.take(rep), sh.take(rep), inner, bonus, gen, mix)[group]
        trick_no, leader = g.trick_no, g.leader
        g.step(a)
        h.update(trick_no, leader, g)
    r = rollout_rewards(model, g, team).cpu().numpy()
    ok = ok.cpu().numpy()
    out, pos, w0 = [], 0, 0
    for n, l, size in zip(n_worlds, legals, sizes):
        out.append(r[pos:pos + size].reshape(n, len(l))[ok[w0:w0 + n]])
        pos += size
        w0 += n
    return out
