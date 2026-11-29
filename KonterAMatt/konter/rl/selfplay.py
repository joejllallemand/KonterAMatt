"""Batched game runner: plays many deals in parallel, batching all network decisions
into one forward pass. Used for self-play data generation and for evaluation."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from ..engine import Deal, DealResult, team_of
from .features import encode

NET = "net"


@dataclass
class _Game:
    deal: Deal
    agents: list            # per seat: NET or a Bot
    rows: list = field(default_factory=list)   # (team, feature row)


@dataclass
class RunOutput:
    X: np.ndarray            # (N, INPUT_DIM) chosen state-action features
    y: np.ndarray            # (N,) Monte-Carlo targets
    results: list            # (DealResult, agents) per deal


def _advance(g: _Game) -> None:
    """Play bot moves and forced moves until a net decision with >1 option (or done)."""
    d = g.deal
    while not d.done:
        agent = g.agents[d.current]
        if agent == NET:
            legal = d.legal_actions()
            if len(legal) > 1:
                return
            d.step(legal[0])
        else:
            d.step(agent.act(d.info(d.current)))


@torch.no_grad()
def run_deals(n_deals: int, model, agents_for_deal, *, eps: float = 0.0,
              device: str = "cpu", rng: random.Random | None = None, collect: bool = True,
              shaping: float = 0.0, parallel: int = 256) -> RunOutput:
    """`agents_for_deal(i, rng)` returns (dealer, [agent per seat])."""
    rng = rng or random.Random()
    pending = list(range(n_deals))
    active: list[_Game] = []
    X_out, y_out, results = [], [], []

    def refill():
        while pending and len(active) < parallel:
            i = pending.pop()
            dealer, agents = agents_for_deal(i, rng)
            active.append(_Game(Deal(dealer, rng), agents))

    def finalize(g: _Game):
        res: DealResult = g.deal.result
        results.append((res, g.agents))
        if collect:
            for team, row in g.rows:
                tgt = res.reward(team)
                if shaping:
                    tp = res.team_points
                    tgt += shaping * (tp[team] - tp[1 - team]) / 40.0
                X_out.append(row)
                y_out.append(tgt)

    refill()
    while active or pending:
        still = []
        for g in active:
            _advance(g)
            if g.deal.done:
                finalize(g)
            else:
                still.append(g)
        active = still
        if pending and len(active) < parallel:
            refill()
            continue
        if not active:
            break
        feats, sizes, legals = [], [], []
        for g in active:
            d = g.deal
            legal = d.legal_actions()
            f = encode(d.info(d.current), legal)
            feats.append(f)
            sizes.append(len(legal))
            legals.append(legal)
        X = torch.from_numpy(np.concatenate(feats)).to(device)
        q = model(X).float().cpu().numpy()
        off = 0
        for g, f, n, legal in zip(active, feats, sizes, legals):
            qs = q[off:off + n]
            off += n
            if eps > 0 and rng.random() < eps:
                k = rng.randrange(n)
            else:
                k = int(np.argmax(qs))
            d = g.deal
            if collect:
                g.rows.append((team_of(d.current), f[k]))
            d.step(legal[k])

    if X_out:
        X_arr = np.stack(X_out).astype(np.float32)
        y_arr = np.asarray(y_out, dtype=np.float32)
    else:
        X_arr = np.zeros((0, 1), np.float32)
        y_arr = np.zeros((0,), np.float32)
    return RunOutput(X_arr, y_arr, results)
