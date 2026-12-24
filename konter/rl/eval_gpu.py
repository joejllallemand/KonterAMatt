"""Compare two bots like konter/rl/eval_bots.py, with the play-outs on the GPU.

Many games run side by side in one process; the searches of all games that are waiting for a
decision are sampled and played out in one GPU batch (konter/rl/gpu_search.py). Same bot specs, same
deals and same --save files as eval_bots, so a run started with one can be continued with the other.

  python -m konter.rl.eval_gpu --a "search:checkpoints/expert.pt:100~0.2!3#t1=0@checkpoints/belief_expert.pt" \\
      --b search:checkpoints/expert.pt:100~0.2@checkpoints/belief_expert.pt --deals 12000 --save runs/x.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from functools import partial

import numpy as np
import torch

from ..engine import Deal, PHASE_CALL, PHASE_TRUMP, match_call_rule
from .eval_bots import make_bot, _load_saved, _summary
from .features import encode
from .gpu_search import search_matrices
from .gpu_smart import smart_matrices
from .search import early_stop_worlds, prune_pick


def make_deal(i: int) -> Deal:
    """Deal number i (same cards as in eval_bots._worker)."""
    rng = random.Random(1_000_003 * i)
    dealer = rng.randrange(4)
    deck = list(range(24))
    rng.shuffle(deck)
    hands = [[] for _ in range(4)]
    for p in range(2):
        for k in range(4):
            s = (dealer + 1 + k) % 4
            hands[s].extend(deck[p * 12 + k * 3: p * 12 + k * 3 + 3])
    return Deal(dealer, hands=hands)


def choose(matrix, net_pick: int, bot) -> int:
    """Index of the move `bot` picks from the (worlds x moves) matrix, as in search.search_action."""
    if len(matrix) == 0:
        return net_pick
    if bot.prune_z > 0:
        return prune_pick(matrix, net_pick, bot.prior_bonus, bot.prune_z)[0]
    if bot.early_z > 0:
        matrix = matrix[:early_stop_worlds(matrix, net_pick, bot.prior_bonus, bot.early_z)]
    values = matrix.mean(axis=0)
    values[net_pick] += bot.prior_bonus
    return int(np.argmax(values))


def worlds_for(bot, info) -> int:
    """How many worlds `bot` searches in this position (0 = the network decides alone)."""
    if info.phase == PHASE_TRUMP or getattr(bot, "worlds", 0) <= 0:
        return 0
    if (bot.trick1_worlds is not None and info.trick_no == 0
            and not (bot.search_calls and info.phase == PHASE_CALL)):
        return max(0, bot.trick1_worlds)
    return bot.worlds


@torch.no_grad()
def decide(bot, deals, gen, device, max_sims):
    """Actions of `bot` for the current player of every deal (all with more than one legal move)."""
    infos = [d.info(d.current) for d in deals]
    if not hasattr(bot, "model"):                          # rule-based / random bot
        return [bot.act(i) for i in infos]
    legals = [list(i.legal) for i in infos]
    x = torch.from_numpy(np.concatenate([encode(i, l) for i, l in zip(infos, legals)])).to(device)
    q = bot.model(x).float().cpu().numpy()
    off = np.cumsum([0] + [len(l) for l in legals])
    net = [int(np.argmax(q[off[j]:off[j + 1]])) for j in range(len(deals))]
    pick = [l[n] for l, n in zip(legals, net)]
    todo = [j for j, i in enumerate(infos) if worlds_for(bot, i) > 0]
    if todo:
        smart = getattr(bot, "inner_worlds", 0) > 0
        search = search_matrices if not smart else partial(
            smart_matrices, inner=bot.inner_worlds, plies=bot.inner_plies, min_trick=bot.inner_from,
            bonus=bot.prior_bonus)
        ms = search(bot.model, bot.belief, [deals[j] for j in todo], [infos[j] for j in todo],
                             [legals[j] for j in todo], [worlds_for(bot, infos[j]) for j in todo], gen,
                             device, mix=bot.mix, max_sims=max_sims)
        for j, m in zip(todo, ms):
            pick[j] = legals[j][choose(m, net[j], bot)]
    return pick


class Game:
    def __init__(self, i, a_team):
        self.id, self.a_team, self.deal = i, a_team, make_deal(i)

    def advance(self):
        """Play forced moves; True if a decision is waiting."""
        d = self.deal
        while not d.done:
            legal = d.legal_actions()
            if len(legal) > 1:
                rule = match_call_rule(d.info(d.current))
                if rule is None:
                    return True
                legal = [rule]
            d.step(legal[0])
        return False


def play(bot_a, bot_b, ids, device="cuda", games=1024, max_sims=150_000, seed=0, on_pair=None):
    """Play every deal twice with swapped teams; returns {id: pair} as eval_bots stores it."""
    gen = torch.Generator(device).manual_seed(seed)
    waiting = [(i, t) for i in reversed(ids) for t in (1, 0)]
    active, half, done = [], {}, {}
    while waiting or active:
        while waiting and len(active) < games:
            active.append(Game(*waiting.pop()))
        still, by_bot = [], ([], [])
        for g in active:
            if g.advance():
                still.append(g)
                by_bot[0 if g.deal.current % 2 == g.a_team else 1].append(g)
                continue
            r = g.deal.result
            half.setdefault(g.id, {})[g.a_team] = (r.reward(g.a_team), r.winner == g.a_team, r.winner is None)
            if len(half[g.id]) == 2:
                pair = half.pop(g.id)
                done[g.id] = [pair[0], pair[1]]
                if on_pair:
                    on_pair(g.id, done[g.id])
        active = still
        for bot, gs in zip((bot_a, bot_b), by_bot):
            if gs:
                for g, a in zip(gs, decide(bot, [g.deal for g in gs], gen, device, max_sims)):
                    g.deal.step(a)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--deals", type=int, default=2000, help="deals (each played twice)")
    ap.add_argument("--first", type=int, default=0, help="number of the first deal")
    ap.add_argument("--save", help="results file (JSON lines), resumable, same format as eval_bots")
    ap.add_argument("--games", type=int, default=1024, help="games running side by side")
    ap.add_argument("--max-sims", type=int, default=150_000, help="play-outs per GPU batch (memory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stop-file", help="the run ends cleanly (results kept) as soon as this file exists")
    args = ap.parse_args()
    done = _load_saved(args.save, args.a, args.b) if args.save else {}
    ids = [i for i in range(args.first, args.first + args.deals) if i not in done]
    out = None
    if args.save:
        print(f"{args.a} vs {args.b}: {len(done)} deals already in {args.save}, {len(ids)} to go", flush=True)
        out = open(args.save, "a", encoding="utf-8")
        if not done:
            out.write(json.dumps({"a": args.a, "b": args.b}) + "\n")
    t0 = last = time.time()
    new = 0

    def on_pair(i, pair):
        nonlocal last, new
        done[i] = pair
        new += 1
        if out:
            out.write(json.dumps({"id": i, "pair": pair}) + "\n")
        if time.time() - last > 60:
            last = time.time()
            if out:
                out.flush()
            left = (len(ids) - new) * (last - t0) / new / 60
            print(f"  [{time.strftime('%H:%M')}] {len(done)} deals, ~{left:.0f} min left | {_summary(list(done.values()))}",
                  flush=True)
        if args.stop_file and os.path.exists(args.stop_file):
            raise KeyboardInterrupt

    a, b = make_bot(args.a, args.seed, args.device), make_bot(args.b, args.seed + 1, args.device)
    try:
        # a resumed run must not repeat the random numbers of the first part
        play(a, b, ids, args.device, args.games, args.max_sims, args.seed + 7919 * len(done), on_pair)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        if out:
            out.close()
    print(f"  {time.time() - t0:.0f}s for {new} deals")
    print(f"{args.a} vs {args.b}: {2 * len(done)} games, {_summary(list(done.values()))}")


if __name__ == "__main__":
    main()
