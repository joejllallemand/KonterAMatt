import random

from konter.bots import RandomBot, HeuristicBot
from konter.engine import Deal, PHASE_TRUMP
from konter.rl.search import sample_world, deal_from_world


def _each_decision(n_deals, seed):
    rng = random.Random(seed)
    bots = [HeuristicBot(), RandomBot(seed)]
    for i in range(n_deals):
        d = Deal(rng.randrange(4), rng)
        bot = bots[i % 2]
        while not d.done:
            info = d.info(d.current)
            yield d, info, rng
            d.step(bot.act(info))


def test_voids_never_contradict_real_hands():
    for d, info, _ in _each_decision(400, 7):
        if d.phase == PHASE_TRUMP:
            continue
        for s in range(4):
            for c in d.hands[s]:
                assert not d.voids[s][d.ctx.eff_suit[c]], (s, c, d.voids[s])


def test_sampled_worlds_are_consistent():
    for d, info, rng in _each_decision(300, 11):
        if d.phase == PHASE_TRUMP:
            continue
        w = sample_world(info, rng)
        assert w is not None
        assert w[info.seat] == info.hand
        assert sorted(sum(w, [])) == [c for c in range(24) if not d.played[c]]
        for s in range(4):
            assert len(w[s]) == len(d.hands[s])
            for c in w[s]:
                assert not d.voids[s][d.ctx.eff_suit[c]]
        if d.matt_caller is not None and d.matt_caller != info.seat and not d.played[9]:
            assert 9 in w[d.matt_caller]


def test_world_with_true_hands_reproduces_state():
    for d, info, rng in _each_decision(100, 5):
        if d.phase == PHASE_TRUMP:
            continue
        c = deal_from_world(info, d.hands)
        assert c.legal_actions() == d.legal_actions()
        assert c.phase == d.phase and c.current == d.current


def test_belief_mask_never_excludes_true_owner():
    from konter.rl.belief import eligibility, encode_belief, BELIEF_IN
    for d, info, _ in _each_decision(300, 21):
        if d.phase == PHASE_TRUMP:
            continue
        hidden, mask = eligibility(info)
        assert encode_belief(info).shape == (BELIEF_IN,)
        for r in (1, 2, 3):
            for c in d.hands[(info.seat + r) % 4]:
                assert hidden[c] and mask[c, r - 1], (c, r)
        assert not hidden[list(info.hand)].any() if info.hand else True


def test_weighted_worlds_consistent_and_follow_probs():
    import numpy as np
    import torch
    from konter.rl.belief import BeliefNet, card_probs
    torch.manual_seed(0)
    net = BeliefNet(hidden=32, layers=1).eval()
    for d, info, rng in _each_decision(150, 23):
        if d.phase == PHASE_TRUMP:
            continue
        p = card_probs(net, info)
        hidden = [c for c in range(24) if not d.played[c] and c not in info.hand]
        assert np.allclose(p[hidden].sum(1), 1.0, atol=1e-4)
        w = sample_world(info, rng, p)
        assert w is not None and sorted(sum(w, [])) == [c for c in range(24) if not d.played[c]]
        for s in range(4):
            assert len(w[s]) == len(d.hands[s])
            for c in w[s]:
                assert not d.voids[s][d.ctx.eff_suit[c]]
    # extreme probabilities are followed when the constraints allow it
    d = next(x for x, i, _ in _each_decision(5, 3) if x.phase != PHASE_TRUMP and x.trick_no == 0)
    info = d.info(d.current)
    me = info.seat
    p = np.zeros((24, 4))
    truth = {c: s for s in range(4) if s != me for c in d.hands[s]}
    for c, s in truth.items():
        p[c, s] = 1.0
    # each other seat keeps a 1% minimum weight (~2% per card, plus the card it displaces)
    r = random.Random(0)
    hits = []
    for _ in range(200):
        w = sample_world(info, r, p)
        hits.append(sum(c in w[s] for c, s in truth.items()) / len(truth))
    assert sum(hits) / len(hits) > 0.93
