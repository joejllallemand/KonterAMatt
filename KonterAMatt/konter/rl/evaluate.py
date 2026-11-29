"""Evaluation helpers and CLI.

  python -m konter.rl.evaluate --a checkpoints/latest.pt --b heuristic --deals 20000
  python -m konter.rl.evaluate --a heuristic --b random --deals 20000
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from ..bots import HeuristicBot, RandomBot
from .selfplay import run_deals, NET


def _make(spec: str):
    if spec == "heuristic":
        return HeuristicBot()
    if spec == "random":
        return RandomBot()
    raise ValueError(spec)


def evaluate(model, opponent, n_deals: int = 10000, device: str = "cpu", seed: int = 0,
             parallel: int = 512, a_agent=NET) -> dict:
    """Team A (`a_agent`, default the network) vs `opponent` (a Bot). Seats alternate each deal
    so both sides play every position; dealer is random.
    Returns average reward per deal for team A (in match-score units) and win/draw rates."""
    def agents_for_deal(i, rng):
        a_seats_even = i % 2 == 0
        agents = [a_agent if (s % 2 == 0) == a_seats_even else opponent for s in range(4)]
        return rng.randrange(4), agents

    out = run_deals(n_deals, model, agents_for_deal, eps=0.0, device=device,
                    rng=random.Random(seed), collect=False, parallel=parallel)
    rewards, wins, draws, trump_wins, trump_n = [], 0, 0, 0, 0
    for res, agents in out.results:
        a_team = 0 if agents[0] is a_agent else 1
        rewards.append(res.reward(a_team))
        if res.winner is None:
            draws += 1
        elif res.winner == a_team:
            wins += 1
        if res.trump_team == a_team:
            trump_n += 1
            trump_wins += res.winner == a_team
    n = len(out.results)
    r = np.asarray(rewards)
    return dict(deals=n, avg_reward=float(r.mean()), stderr=float(r.std() / np.sqrt(n)),
                win_rate=wins / n, draw_rate=draws / n,
                trump_win_rate=trump_wins / max(1, trump_n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="checkpoint path, 'heuristic' or 'random'")
    ap.add_argument("--b", default="heuristic", help="'heuristic' or 'random'")
    ap.add_argument("--deals", type=int, default=20000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    opp = _make(args.b)
    if args.a.endswith(".pt"):
        from .model import load_checkpoint
        model, _ = load_checkpoint(args.a, args.device)
        res = evaluate(model, opp, args.deals, args.device)
    else:
        res = evaluate(None, opp, args.deals, args.device, a_agent=_make(args.a))
    print(f"{args.a} vs {args.b}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                               for k, v in res.items()))


if __name__ == "__main__":
    main()
