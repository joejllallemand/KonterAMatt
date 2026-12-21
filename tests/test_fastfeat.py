"""The fast encoder and rollout must give exactly the same results as the reference versions."""
import random

import numpy as np
import torch

from konter.engine import Deal, PHASE_TRUMP
from konter.rl import features, search
from konter.rl.model import QNet


def test_fast_encode_is_bit_identical():
    rng = random.Random(7)
    n = 0
    for _ in range(300):
        d = Deal(rng.randrange(4), rng)
        while not d.done:
            info = d.info(d.current)
            a = features.encode_reference(info, info.legal)
            b = features.encode(info, info.legal)
            assert a.shape == b.shape and np.array_equal(a, b)
            n += 1
            d.step(rng.choice(info.legal))
    assert n > 5000


def test_fast_rollout_gives_identical_search_values():
    torch.manual_seed(0)
    model = QNet(64, 2).eval()
    rng = random.Random(3)
    checked = 0
    while checked < 20:
        d = Deal(rng.randrange(4), rng)
        while not d.done and checked < 20:
            info = d.info(d.current)
            if len(info.legal) > 1 and d.phase != PHASE_TRUMP:
                fast = search.search_values(model, info, 6, random.Random(checked))[1]
                search.rollout, saved = search.rollout_reference, search.rollout
                try:
                    ref = search.search_values(model, info, 6, random.Random(checked))[1]
                finally:
                    search.rollout = saved
                assert np.array_equal(fast, ref)
                checked += 1
            d.step(rng.choice(info.legal))
