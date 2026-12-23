"""The batched GPU engine must agree exactly with the reference engine and encoder."""
import random

import numpy as np
import torch

from konter.engine import Deal, PHASE_CALL
from konter.rl.gpu_engine import GBatch, PH_CALL, PH_DONE, PH_PLAY
from konter.rl.fastfeat import encode_deal

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def random_positions(n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        d = Deal(rng.randrange(4), rng)
        d.step(rng.choice(d.legal_actions()))
        stop = rng.randrange(0, 26)
        for _ in range(stop):
            if d.done:
                break
            d.step(rng.choice(d.legal_actions()))
        if not d.done:
            out.append(d)
    return out


def check_state(g, deals):
    hand, pb, voids = g.hand.cpu().numpy(), g.played_by.cpu().numpy(), g.voids.cpu().numpy()
    dec = g.call_decided.cpu().numpy()
    f = {k: getattr(g, k).cpu().numpy() for k in
         ("trick_len", "current", "leader", "trick_no", "phase", "matt_caller", "konter_caller",
          "team_points", "team_tricks", "trick_cards")}
    for b, d in enumerate(deals):
        ph = PH_DONE if d.done else PH_CALL if d.phase == PHASE_CALL else PH_PLAY
        assert f["phase"][b] == ph
        assert list(f["team_points"][b]) == d.team_points and list(f["team_tricks"][b]) == d.team_tricks
        assert f["trick_no"][b] == d.trick_no
        assert f["matt_caller"][b] == (-1 if d.matt_caller is None else d.matt_caller)
        assert f["konter_caller"][b] == (-1 if d.konter_caller is None else d.konter_caller)
        for s in range(4):
            assert set(np.flatnonzero(hand[b, s])) == set(d.hands[s])
            assert set(np.flatnonzero(pb[b, s])) == set(d.played_by[s])
            assert list(voids[b, s]) == d.voids[s]
        if d.done:
            continue
        assert f["current"][b] == d.current
        assert f["leader"][b] == d.leader
        assert f["trick_len"][b] == len(d.trick)
        assert {s: c for s, c in enumerate(f["trick_cards"][b]) if c >= 0} == dict(d.trick)
        if d.trick_no == 0:
            assert list(dec[b]) == d.call_decided


def test_random_games_match():
    """Random play to the end: legal moves, encoding (bit for bit), state and rewards every step."""
    deals = random_positions(1500, 1)
    g = GBatch.from_deals(deals, DEV)
    rng = random.Random(2)
    calls = checked = 0
    while not all(d.done for d in deals):
        check_state(g, deals)
        act, valid = g.slots()
        X = g.encode(act, valid).cpu().numpy()
        act_c, valid_c = act.cpu().numpy(), valid.cpu().numpy()
        chosen = np.zeros(len(deals), np.int64)
        for b, d in enumerate(deals):
            if d.done:
                assert not valid_c[b].any()
                continue
            legal = d.legal_actions()
            mine = [int(a) for a, v in zip(act_c[b], valid_c[b]) if v]
            assert sorted(mine) == sorted(legal)
            ref = encode_deal(d, legal)
            rows = {int(a): X[b, k] for k, (a, v) in enumerate(zip(act_c[b], valid_c[b])) if v}
            for i, a in enumerate(legal):
                bad = np.flatnonzero(ref[i] != rows[a])
                assert len(bad) == 0, (b, d.phase, a, bad, ref[i][bad], rows[a][bad])
                checked += 1
            calls += d.phase == PHASE_CALL
            chosen[b] = rng.choice(legal)
        g.step(torch.from_numpy(chosen).to(DEV))
        for b, d in enumerate(deals):
            if not d.done:
                d.step(int(chosen[b]))
    check_state(g, deals)
    assert calls > 50 and checked > 20000
    for team in (0, 1):
        r = g.rewards(torch.full((len(deals),), team, device=DEV)).cpu().numpy()
        for b, d in enumerate(deals):
            ref = d.result.reward(team) + 0.1 * (d.result.team_points[team] - d.result.team_points[1 - team]) / 40.0
            assert abs(ref - r[b]) < 1e-12


def _outcome_kinds(deals):
    """Which scoring cases occur: (winner is trump team | draw, all tricks, Matt called, Konter called)."""
    kinds = {}
    for d in deals:
        r = d.result
        who = "draw" if r.winner is None else "trump" if r.winner == r.trump_team else "def"
        k = (who, r.all_tricks, r.matt_called, r.konter_called)
        kinds[k] = kinds.get(k, 0) + 1
    return kinds


def test_rewards_all_scoring_cases():
    """Every combination of winner / draw, all tricks and calls gives the reference reward."""
    rng = random.Random(3)
    deals = []
    for _ in range(3000):                       # real finished deals, then overwrite the outcome
        d = Deal(rng.randrange(4), rng)
        while not d.done:
            d.step(rng.choice(d.legal_actions()))
        d.matt_caller = rng.choice([None, rng.randrange(4)])
        d.konter_caller = rng.choice([None, rng.randrange(4)])
        case = rng.randrange(4)
        if case == 0:
            d.team_points, d.team_tricks = [20, 20], rng.choice([[3, 3], [1, 5], [5, 1]])
        elif case == 1:
            d.team_points, d.team_tricks = rng.choice([([40, 0], [6, 0]), ([0, 40], [0, 6])])
            d.team_points, d.team_tricks = list(d.team_points), list(d.team_tricks)
        d._finish()                             # reference scoring
        deals.append(d)
    kinds = _outcome_kinds(deals)
    for who in ("trump", "def"):
        for allt in (False, True):
            for m in (False, True):
                for k in (False, True):
                    assert kinds.get((who, allt, m, k), 0) > 0, (who, allt, m, k)
    assert sum(n for key, n in kinds.items() if key[0] == "draw") > 100
    g = GBatch.from_deals(deals, DEV)
    for team in (0, 1):
        r = g.rewards(torch.full((len(deals),), team, device=DEV)).cpu().numpy()
        for b, d in enumerate(deals):
            tp = d.result.team_points
            assert abs(d.result.reward(team) + 0.1 * (tp[team] - tp[1 - team]) / 40.0 - r[b]) < 1e-12


class _FakeNet(torch.nn.Module):
    """Fixed random linear score in double precision: no near-ties, independent of batch layout."""
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(343, generator=g, dtype=torch.float64), requires_grad=False)

    def forward(self, x):
        return x.double() @ self.w


def test_rollouts_match_card_for_card():
    """Greedy play-outs: every player plays the same cards in the same tricks as search.rollout."""
    from konter.rl.gpu_engine import rollout
    from konter.rl.search import rollout_reference
    deals = random_positions(1200, 4)
    net = _FakeNet().to(DEV)
    g = GBatch.from_deals(deals, DEV)
    log = []
    orig = g.step

    def spy(act):                                # who plays / calls what, in order
        log.append((g.phase.cpu().numpy(), g.current.cpu().numpy(), act.cpu().numpy()))
        orig(act)
    g.step = spy
    rollout(net, g)
    moves = [[] for _ in deals]
    for ph, cur, act in log:
        for b in np.flatnonzero(ph == PH_PLAY):
            moves[b].append((int(cur[b]), int(act[b])))
    already = [sum(len(x) for x in d.played_by) for d in deals]
    rollout_reference(net, deals, DEV)
    for b, d in enumerate(deals):
        ref = [sc for _, plays, _ in d.history for sc in plays][already[b]:]
        assert moves[b] == ref, b
    check_state(g, deals)
