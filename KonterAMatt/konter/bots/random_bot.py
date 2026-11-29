from __future__ import annotations

import random

from .base import Bot


class RandomBot(Bot):
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, info) -> int:
        return self.rng.choice(info.legal)
