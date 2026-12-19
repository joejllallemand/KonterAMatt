"""Compare two bots of any kind (incl. the slow search bot) on many CPU cores.

  python -m konter.rl.eval_bots --a search:checkpoints/best.pt --b dmc:checkpoints/best.pt --deals 2000
  python -m konter.rl.eval_bots --a search:checkpoints/best.pt:80 --b heuristic

Bot specs: heuristic | random | dmc:<checkpoint> | search:<checkpoint>[:worlds][@<belief checkpoint>]
Duplicate format: every deal is played twice with the same cards, team A sitting once on
seats 0/2 and once on 1/3, so card luck cancels out.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import re
import time

import numpy as np


def make_bot(spec: str, seed: int = 0):
    from ..bots import HeuristicBot, RandomBot
    from ..bots.dmc_bot import DMCBot, SearchBot
    if spec == "heuristic":
        return HeuristicBot()
    if spec == "random":
        return RandomBot(seed)
    kind, _, rest = spec.partition(":")
    if kind == "dmc":
        return DMCBot(rest)
    if kind == "search":
        # search:<ckpt>[:worlds][~bonus][@<belief ckpt>]   (bonus: see search.PRIOR_BONUS)
        rest, _, belief = rest.partition("@")
        bonus = None
        head, _, tail = rest.rpartition("~")
        if head and re.fullmatch(r"\d+(\.\d+)?", tail):
            rest, bonus = head, float(tail)
        path, worlds = rest, 40
        head, _, tail = rest.rpartition(":")
        if head and tail.isdigit():
            path, worlds = head, int(tail)
        return SearchBot(path, worlds=worlds, seed=seed, belief_path=belief or None,
                         prior_bonus=bonus)
    raise ValueError(spec)


def _worker(job):
    spec_a, spec_b, deal_ids = job
    import torch
    torch.set_num_threads(1)
    from ..engine import Deal
    a, b = make_bot(spec_a, deal_ids[0]), make_bot(spec_b, deal_ids[0] + 1)
    out = []
    for i in deal_ids:
        rng = random.Random(1_000_003 * i)
        dealer = rng.randrange(4)
        deck = list(range(24))
        rng.shuffle(deck)
        hands = [[] for _ in range(4)]
        for p in range(2):
            for k in range(4):
                s = (dealer + 1 + k) % 4
                hands[s].extend(deck[p * 12 + k * 3: p * 12 + k * 3 + 3])
        pair = []
        for a_team in (0, 1):
            d = Deal(dealer, hands=hands)
            bots = [a if s % 2 == a_team else b for s in range(4)]
            while not d.done:
                d.step(bots[d.current].act(d.info(d.current)))
            r = d.result
            pair.append((r.reward(a_team), r.winner == a_team, r.winner is None))
        out.append(pair)
    return out


def compare(spec_a: str, spec_b: str, deals: int = 2000, workers: int | None = None,
            offset: int = 0) -> dict:
    """Duplicate match A vs B; returns avg reward/deal for A (+ stderr) and win/draw rates."""
    workers = workers or max(1, mp.cpu_count() - 2)
    ids = list(range(offset, offset + deals))
    chunk = max(1, len(ids) // (workers * 4))
    jobs = [(spec_a, spec_b, ids[i:i + chunk]) for i in range(0, len(ids), chunk)]
    with mp.Pool(workers) as pool:
        res = [p for part in pool.map(_worker, jobs) for p in part]
    pair_r = np.array([(x[0][0] + x[1][0]) / 2 for x in res])
    games = [g for x in res for g in x]
    n = len(games)
    return dict(avg_reward=float(pair_r.mean()), stderr=float(pair_r.std() / np.sqrt(len(pair_r))),
                win_rate=sum(g[1] for g in games) / n, draw_rate=sum(g[2] for g in games) / n,
                games=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="heuristic")
    ap.add_argument("--deals", type=int, default=2000, help="deals (each played twice)")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()
    ids = list(range(args.deals))
    chunk = max(1, len(ids) // (args.workers * 4))
    jobs = [(args.a, args.b, ids[i:i + chunk]) for i in range(0, len(ids), chunk)]
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        res = [p for part in pool.map(_worker, jobs) for p in part]
    pair_r = np.array([(x[0][0] + x[1][0]) / 2 for x in res])
    games = [g for x in res for g in x]
    n = len(games)
    print(f"{args.a} vs {args.b}: {n} games ({len(res)} duplicate deals), {time.time() - t0:.0f}s")
    print(f"  avg reward/deal {pair_r.mean():+.4f} +- {pair_r.std() / np.sqrt(len(pair_r)):.4f}, "
          f"win {sum(g[1] for g in games) / n:.3f}, draw {sum(g[2] for g in games) / n:.3f}")


if __name__ == "__main__":
    main()
