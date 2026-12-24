"""GPU card sampling and batched search must behave like konter/rl/search.py."""
import random
from collections import Counter

import numpy as np
import torch

from konter.engine import Deal
from konter.rl.search import sample_world, search_values
from konter.rl.gpu_search import sample_owners, world_constraints, search_matrices

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def positions(n, seed, lo, hi):
    """Random positions with lo..hi cards already played."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        d = Deal(rng.randrange(4), rng)
        d.step(rng.choice(d.legal_actions()))
        target = rng.randint(lo, hi)
        while not d.done and (sum(d.played) < target or len(d.legal_actions()) == 1):
            d.step(rng.choice(d.legal_actions()))
        if not d.done and sum(d.played) <= hi + 3:
            out.append(d)
    return out


def gpu_sample(info, probs, n, gen):
    hidden, elig, need = world_constraints(info)
    w = np.ones((24, 3)) if probs is None else probs[:, [(info.seat + r) % 4 for r in (1, 2, 3)]]
    rep = lambda a: torch.from_numpy(np.repeat(a[None], n, 0)).to(DEV)
    owner, ok = sample_owners(rep(hidden), rep(elig), rep(need), rep(w).float(), gen)
    return owner.cpu().numpy(), ok.cpu().numpy()


def test_worlds_respect_everything_known():
    gen = torch.Generator(DEV).manual_seed(1)
    rng = np.random.default_rng(1)
    for d in positions(150, 11, 0, 18):
        info = d.info(d.current)
        owner, ok = gpu_sample(info, rng.random((24, 4)), 200, gen)
        assert ok.all()
        hidden, elig, need = world_constraints(info)
        assert ((owner >= 0) == hidden).all()
        for r in range(3):
            assert ((owner == r).sum(1) == need[r]).all()
            assert not (owner[:, ~elig[:, r]] == r).any()


def test_same_distribution_as_reference():
    """Joint distribution of whole worlds, uniform and weighted: two-sample chi-square tests."""
    from math import erfc, sqrt
    gen = torch.Generator(DEV).manual_seed(2)
    rng, npr = random.Random(5), np.random.default_rng(5)
    zs, n = [], 6000
    for k, d in enumerate(positions(40, 12, 13, 17)):
        info = d.info(d.current)
        probs = None if k % 2 else npr.random((24, 4)) ** 3
        owner, _ = gpu_sample(info, probs, n, gen)
        cards = np.flatnonzero(world_constraints(info)[0])
        a = Counter(tuple(o[cards]) for o in owner)
        b = Counter()
        for _ in range(n):
            w = sample_world(info, rng, probs)
            own = {c: (s - info.seat) % 4 - 1 for s in range(4) if s != info.seat for c in w[s]}
            b[tuple(own[c] for c in cards)] += 1
        keys = [x for x in set(a) | set(b) if a[x] + b[x] >= 20]
        if len(keys) < 2:
            continue
        ra, rb = n - sum(a[x] for x in keys), n - sum(b[x] for x in keys)
        cells = [(a[x], b[x]) for x in keys] + ([(ra, rb)] if ra + rb >= 20 else [])
        chi = sum((u - v) ** 2 / (u + v) for u, v in cells)
        df = len(cells) - 1
        zs.append(((chi / df) ** (1 / 3) - (1 - 2 / (9 * df))) / sqrt(2 / (9 * df)))   # Wilson-Hilferty
    p = [0.5 * erfc(z / sqrt(2)) for z in zs]
    assert len(zs) > 25
    assert min(p) > 1e-4, sorted(p)[:5]
    assert abs(np.mean(zs)) < 0.6, np.mean(zs)


def test_search_values_agree():
    """Average rating of every move: GPU and reference search agree within sampling noise."""
    import os
    if DEV == "cpu" or not os.path.exists("checkpoints/expert.pt"):
        return
    from konter.bots.dmc_bot import SearchBot
    bot = SearchBot("checkpoints/expert.pt", device=DEV, belief_path="checkpoints/belief_expert.pt")
    ds = positions(24, 13, 0, 14)
    infos = [d.info(d.current) for d in ds]
    legals = [list(i.legal) for i in infos]
    gen = torch.Generator(DEV).manual_seed(3)
    ms = search_matrices(bot.model, bot.belief, ds, infos, legals, 1500, gen, DEV)
    rng = random.Random(6)
    zs = []
    for info, m in zip(infos, ms):
        pw = []
        search_values(bot.model, info, 400, rng, DEV, belief=bot.belief, per_world=pw)
        c = pw[0]
        assert m.shape == (1500, c.shape[1])
        for k in range(c.shape[1]):
            se = np.sqrt(m[:, k].var() / len(m) + c[:, k].var() / len(c))
            diff = m[:, k].mean() - c[:, k].mean()
            if se > 1e-9:
                zs.append(diff / se)
            else:                               # every world gives the same result (up to rounding)
                assert abs(diff) < 1e-9
    zs = np.array(zs)
    assert len(zs) > 40
    assert np.abs(zs).max() < 4.5 and 0.6 < zs.std() < 1.5, (np.abs(zs).max(), zs.std())


def test_same_choice_as_search_action(monkeypatch):
    """Given the same ratings, every variant (early stop, pruning, first trick, calls) picks the same."""
    import os
    if not os.path.exists("checkpoints/expert.pt"):
        return
    from konter.rl import search as S
    from konter.rl.eval_bots import make_bot
    from konter.rl.eval_gpu import choose, worlds_for
    npr = np.random.default_rng(8)
    ds = positions(120, 14, 0, 16)
    seen = set()
    for opt in ("100~0.2", "100~0", "30~0.2", "100~0.2!2", "100~0.2!3#t1=0", "100~0.2#t1=0", "100~0.2#t1=20",
                "100~0.2#t1=0,calls=search", "100~0.2!3#t1=0,calls=search", "100~0.2#prune=2"):
        bot = make_bot(f"search:checkpoints/expert.pt:{opt}", 0, DEV)
        for d in ds:
            info = d.info(d.current)
            legal = list(info.legal)
            used = []

            def fake(model, info, n_worlds, rng, device="cpu", shaping=0.1, belief=None, mix=0.25, per_world=None):
                m = npr.normal(size=(n_worlds, len(legal))) + npr.normal(size=len(legal)) * 0.4
                used.append(m)
                if per_world is not None:
                    per_world.append(m)
                return legal, m.mean(0), n_worlds
            monkeypatch.setattr(S, "search_values", fake)
            ref = bot.act(info)
            net = int(np.argmax(bot.q_values(info)))
            n = worlds_for(bot, info)
            assert n == (len(used[0]) if used else 0), (opt, info.phase, info.trick_no)
            got = legal[choose(used[0], net, bot)] if used else legal[net]
            assert got == ref, (opt, info.phase, info.trick_no)
            seen.add((info.phase, info.trick_no == 0, bool(used)))
    assert {("call", True, True), ("call", True, False), ("play", True, True), ("play", True, False),
            ("play", False, True)} <= seen, seen


def test_same_deals_as_eval_bots(monkeypatch):
    """Deal numbers mean the same cards in both evaluation programs."""
    from konter.rl import eval_bots, eval_gpu
    import konter.engine as E
    made = []

    class Spy(E.Deal):
        def __init__(self, dealer, rng=None, hands=None, record=False):
            super().__init__(dealer, rng, hands, record)
            made.append((dealer, [list(h) for h in hands]))
    monkeypatch.setattr(E, "Deal", Spy)
    eval_bots._worker(("heuristic", "heuristic", list(range(20))))
    for i in range(20):
        d = eval_gpu.make_deal(i)
        assert made[2 * i] == made[2 * i + 1] == (d.dealer, d.full_hands)


def test_training_data_same_as_gen_search():
    """gen_search_gpu writes the same deals and file format; targets agree within sampling noise."""
    import os
    if DEV == "cpu" or not os.path.exists("checkpoints/expert.pt"):
        return
    from konter.rl import gen_search
    from konter.rl.gen_search_gpu import play_part
    gen_search._init("checkpoints/expert.pt", "checkpoints/belief_expert.pt", DEV)
    ids = list(range(9_000_000, 9_000_012))
    A = gen_search._job((ids, 40, 0.0, 0.25))
    gen = torch.Generator(DEV).manual_seed(4)
    B = play_part(gen_search._W["model"], gen_search._W["belief"], ids, 200, 0.0, 0.25, gen, DEV)
    for x, y in zip(A[:3], B[:3]):
        assert x.dtype == y.dtype and x.shape[1:] == y.shape[1:]
    assert len(B[0]) == len(B[1]) == len(B[2]) and B[2].max() + 1 == len(B[3])
    assert [g[:3] for g in A[4]] == [g[:3] for g in B[4]]                  # same dealer and cards
    for gid, dealer, hands, actions in B[4]:                               # the record replays exactly
        d = Deal(dealer, hands=hands)
        for k, a in enumerate(actions):
            for j, (g2, n, m) in enumerate(B[3]):
                if g2 == gid and n == k:
                    from konter.rl.features import encode
                    assert m == len(d.legal_actions())
                    assert (B[0][B[2] == j] == encode(d.info(d.current), d.legal_actions()).astype(np.float16)).all()
            d.step(a)
        assert d.done
    diffs, a_dec = [], {(g, n): j for j, (g, n, _) in enumerate(A[3])}
    acts = {g[0]: g[3] for g in A[4]}
    actsb = {g[0]: g[3] for g in B[4]}
    for j, (g, n, m) in enumerate(B[3]):
        if (g, n) in a_dec and acts[g][:n] == actsb[g][:n]:                # same position in both runs
            diffs.append(B[1][B[2] == j] - A[1][A[2] == a_dec[(g, n)]])
    diffs = np.concatenate(diffs)
    assert len(diffs) > 60 and abs(diffs.mean()) < 0.12 and np.abs(diffs).max() < 1.6, (len(diffs), diffs.mean(), np.abs(diffs).max())
