import random

import numpy as np
import torch

from konter.engine import Deal
from konter.rl.features import encode, INPUT_DIM
from konter.rl.model import QNet
from konter.rl.selfplay import run_deals, NET
from konter.bots import HeuristicBot


def test_features_shape_and_no_hidden_info():
    rng = random.Random(0)
    for _ in range(50):
        d = Deal(rng.randrange(4), rng)
        while not d.done:
            legal = d.legal_actions()
            info = d.info(d.current)
            x = encode(info, legal)
            assert x.shape == (len(legal), INPUT_DIM)
            # swapping the hidden hands of the other players must not change the features
            others = [s for s in range(4) if s != d.current]
            saved = [list(d.hands[s]) for s in others]
            pool = [c for s in others for c in d.hands[s]]
            rng.shuffle(pool)
            k = 0
            for s in others:
                n = len(d.hands[s])
                d.hands[s] = pool[k:k + n]
                k += n
            x2 = encode(d.info(d.current), legal)
            for s, h in zip(others, saved):
                d.hands[s] = h
            assert np.array_equal(x, x2)
            d.step(rng.choice(legal))


def test_run_deals_collects_targets():
    model = QNet(64, 2)
    heur = HeuristicBot()
    out = run_deals(64, model, lambda i, r: (r.randrange(4), [NET, heur, NET, heur]),
                    eps=0.1, rng=random.Random(1), parallel=16)
    assert len(out.results) == 64
    assert out.X.shape[0] == out.y.shape[0] > 0
    assert out.X.shape[1] == INPUT_DIM
