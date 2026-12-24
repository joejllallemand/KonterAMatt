"""Smarter play-outs: inputs identical to the reference, legal and sensible inner searches."""
import os
import random

import numpy as np
import pytest
import torch

from konter.rl.belief import encode_belief, eligibility
from konter.rl.gpu_engine import GBatch
from konter.rl.gpu_search import search_matrices, world_constraints
from konter.rl.gpu_smart import History, belief_input, constraints, same_knowledge, small_search, smart_matrices
from tests.test_gpu_search import positions

DEV = "cuda" if torch.cuda.is_available() else "cpu"
needs_net = pytest.mark.skipif(DEV == "cpu" or not os.path.exists("checkpoints/expert.pt"), reason="GPU + network")


def bot():
    from konter.bots.dmc_bot import SearchBot
    return SearchBot("checkpoints/expert.pt", device=DEV, belief_path="checkpoints/belief_expert.pt")


def test_inputs_match_reference_while_playing():
    """Constraints, belief input and mask equal the reference at every step, history updated on the GPU."""
    ds = positions(400, 21, 0, 14)
    rng = random.Random(3)
    g, h = GBatch.from_deals(ds, DEV), History.from_deals(ds, DEV)
    calls = 0
    for _ in range(9):
        live = [b for b, d in enumerate(ds) if not d.done]
        hid, el, need = (x.cpu().numpy() for x in constraints(g))
        x = belief_input(g, h).cpu().numpy()
        for b in live:
            info = ds[b].info(ds[b].current)
            calls += info.matt_caller is not None or info.konter_caller is not None
            H, E, N = world_constraints(info)
            assert (hid[b] == H).all() and (el[b] == E).all() and (need[b] == N).all()
            assert (x[b] == encode_belief(info)).all()
            assert ((el[b] & (need[b] > 0)) == eligibility(info)[1]).all()
        acts = [rng.choice(d.legal_actions()) if not d.done else 0 for d in ds]
        t, l = g.trick_no, g.leader
        g.step(torch.tensor(acts, device=DEV))
        h.update(t, l, g)
        for d, a in zip(ds, acts):
            if not d.done:
                d.step(a)
    assert calls > 50


@needs_net
def test_small_search_with_many_worlds_agrees_with_search():
    b = bot()
    ds = [d for d in positions(60, 22, 8, 17) if d.phase == "play" and len(d.legal_actions()) > 1]
    infos = [d.info(d.current) for d in ds]
    legals = [list(i.legal) for i in infos]
    gen = torch.Generator(DEV).manual_seed(1)
    ms = search_matrices(b.model, b.belief, ds, infos, legals, 2000, gen, DEV)
    got = small_search(b.model, b.belief, GBatch.from_deals(ds, DEV), History.from_deals(ds, DEV), 2000, 0.0, gen)
    assert len(ds) > 30
    for m, l, a in zip(ms, legals, got.tolist()):
        v = m.mean(0)
        j = l.index(a)                                       # legal, and as good as the best move
        assert v.max() - v[j] < 5 * np.sqrt(2 * m.var(0).max() / len(m)) + 1e-9


def test_same_knowledge_ignores_only_hidden_cards():
    ds = positions(50, 23, 8, 14)
    g, h = GBatch.from_deals(ds, DEV), History.from_deals(ds, DEV)
    idx = torch.arange(50, device=DEV).repeat(2)
    g2, h2 = g.take(idx), h.take(idx)
    rows = torch.arange(50, 100, device=DEV)
    a, c = (g2.current[rows] + 1) % 4, (g2.current[rows] + 3) % 4
    ha, hc = g2.hand[rows, a].clone(), g2.hand[rows, c].clone()
    g2.hand[rows, a], g2.hand[rows, c] = hc, ha              # swap two hidden hands
    rep, group = same_knowledge(g2, h2, idx)
    assert len(rep) == 50 and (group[:50] == group[50:]).all()
    assert len(same_knowledge(g2, h2, torch.arange(100, device=DEV))[0]) == 100


@needs_net
def test_without_inner_turns_same_as_normal_search():
    """from=7 never searches inside, so the ratings must equal the normal search exactly."""
    b = bot()
    ds = positions(40, 24, 0, 16)
    infos = [d.info(d.current) for d in ds]
    legals = [list(i.legal) for i in infos]
    args = (b.model, b.belief, ds, infos, legals, [50] * len(ds))
    x = search_matrices(*args, torch.Generator(DEV).manual_seed(5), DEV)
    y = smart_matrices(*args, torch.Generator(DEV).manual_seed(5), DEV, min_trick=7)
    z = smart_matrices(*args, torch.Generator(DEV).manual_seed(5), DEV)
    assert all(np.allclose(p, q, atol=1e-9) for p, q in zip(x, y))
    assert any(not np.allclose(p, q) for p, q in zip(x, z)) and all(p.shape == q.shape for p, q in zip(x, z))
