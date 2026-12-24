"""Bot driven by a trained DMC Q-network."""
from __future__ import annotations

import numpy as np
import torch

from ..engine import match_call_rule
from .base import Bot


class DMCBot(Bot):
    name = "dmc"

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        from ..rl.model import load_checkpoint
        self.model, self.meta = load_checkpoint(checkpoint_path, device)
        self.device = device

    @torch.no_grad()
    def q_values(self, info) -> np.ndarray:
        from ..rl.features import encode
        x = torch.from_numpy(encode(info, info.legal)).to(self.device)
        return self.model(x).cpu().numpy()

    def act(self, info) -> int:
        if len(info.legal) == 1:
            return info.legal[0]
        forced = match_call_rule(info)
        if forced is not None:
            return forced
        return info.legal[int(np.argmax(self.q_values(info)))]


class SearchBot(DMCBot):
    """Q-network + determinized search: before every card / call it plays out `worlds`
    random distributions of the hidden cards (consistent with what it has seen) and picks the
    best action on average. Trump choice (only 3 cards known) uses the network directly."""
    name = "search"

    def __init__(self, checkpoint_path: str, worlds: int = 40, device: str = "cpu",
                 seed: int | None = None, belief_path: str | None = None, mix: float = 0.25,
                 prior_bonus: float | None = None, early_z: float = 0.0,
                 prune_z: float = 0.0, trick1_worlds: int | None = None,
                 search_calls: bool = False, inner_worlds: int = 0,
                 inner_plies: int = 2, inner_from: int = 3):
        super().__init__(checkpoint_path, device)
        self.early_z = early_z
        self.prune_z = prune_z
        self.trick1_worlds = trick1_worlds
        self.search_calls = search_calls
        # smarter play-outs (rl/gpu_smart.py), only with eval_gpu
        self.inner_worlds, self.inner_plies, self.inner_from = inner_worlds, inner_plies, inner_from
        import random
        from ..rl.search import PRIOR_BONUS
        self.worlds = worlds
        self.prior_bonus = PRIOR_BONUS if prior_bonus is None else prior_bonus
        self.rng = random.Random(seed)
        self.mix = mix
        self.belief = None
        self.decision_log = None      # set to a list to record every search decision (eval_bots)
        if belief_path:
            from ..rl.belief import load_belief
            self.belief = load_belief(belief_path, device)

    def act(self, info) -> int:
        from ..engine import PHASE_TRUMP
        if len(info.legal) == 1:
            return info.legal[0]
        forced = match_call_rule(info)
        if forced is not None:
            return forced
        if info.phase == PHASE_TRUMP or self.worlds <= 0:
            return super().act(info)
        if self.inner_worlds > 0:
            raise NotImplementedError('smarter play-outs (inner=...) only work in konter.rl.eval_gpu')
        from ..rl.search import search_action
        return search_action(self.model, info, self.worlds, self.rng, self.device,
                             belief=self.belief, mix=self.mix, prior_bonus=self.prior_bonus,
                             record=self.decision_log, early_z=self.early_z,
                             prune_z=self.prune_z, trick1_worlds=self.trick1_worlds,
                             search_calls=self.search_calls)
