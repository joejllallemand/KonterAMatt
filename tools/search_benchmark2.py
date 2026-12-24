"""Decision benchmark, version 2 (GPU): like tools/search_benchmark.py, plus what is needed to test
  - skipping the search when the network is sure:   "q"  = the network's value of every legal move
  - shorter play-outs (network estimate after N tricks): "trunc" = for the first 100 worlds, the value of
    every move when the play-out stops after the current trick (depth 0), one more (1) or two more (2)
    and the network's value of the position there replaces the rest of the deal.
"matrix" holds full play-outs: worlds 0..99 for the variant, 100..499 as the independent truth.
A full play-out passes through the stopping points of the shortened ones, so one play-out gives all.
  python -m tools.search_benchmark2 --deals 5000 --out data/searchbench2
"""
import argparse, os, pickle, random, time

import numpy as np
import torch

from konter.rl.gpu_engine import GBatch, K, MAX_STEPS, PH_DONE, greedy_actions
from konter.rl.gpu_search import make_sims

DEPTHS = (0, 1, 2)


@torch.no_grad()
def leaf_values(model, g, team):
    """Network's value (for `team`) of the position of every deal: its best move's Q."""
    act, valid = g.slots()
    b, k, X = g.encode_rows(act, valid)
    q = torch.full((g.B, K), -float("inf"), device=g.device)
    q[b, k] = model(X).float().reshape(-1)
    v = q.max(1).values.double()
    return torch.where(g.current % 2 == team, v, -v)


@torch.no_grad()
def rollout_with_stops(model, g, team, stops):
    """Play every deal to the end. Returns (final rewards, [value at stop d for d in stops]) where
    stops[d] (B,) is the last trick to be played before the network's estimate is taken."""
    B = g.B
    vals = [torch.zeros(B, dtype=torch.float64, device=g.device) for _ in stops]
    open_ = [torch.ones(B, dtype=torch.bool, device=g.device) for _ in stops]
    for _ in range(MAX_STEPS):
        live = g.phase != PH_DONE
        hit = [o & live & (g.trick_no > s) for o, s in zip(open_, stops)]
        need = torch.stack(hit).any(0).nonzero().squeeze(1)
        if len(need):
            v = torch.zeros(B, dtype=torch.float64, device=g.device)
            v[need] = leaf_values(model, g.take(need), team[need])
            for d in range(len(stops)):
                vals[d] = torch.where(hit[d], v, vals[d])
                open_[d] &= ~hit[d]
        if not bool(live.any()):
            break
        g.step(greedy_actions(model, g))
    assert bool((g.phase == PH_DONE).all())
    r = g.rewards(team)
    return r, [torch.where(o, r, v) for o, v in zip(open_, vals)]          # deal ended before the stop


def main():
    from konter.engine import Deal, PHASE_TRUMP
    from konter.rl.eval_bots import make_bot
    from konter.rl.features import encode
    from konter.rl.search import PRIOR_BONUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=5000)
    ap.add_argument("--first-id", type=int, default=8_000_000)
    ap.add_argument("--per-part", type=int, default=500, help="deals per file, played side by side")
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--truth", type=int, default=400)
    ap.add_argument("--chunk", type=int, default=100, help="decisions per GPU batch")
    ap.add_argument("--bot", default="search:checkpoints/expert.pt:100@checkpoints/belief_expert.pt")
    ap.add_argument("--out", default="data/searchbench2")
    a = ap.parse_args()
    dev, W = "cuda", a.sample + a.truth
    os.makedirs(a.out, exist_ok=True)
    bot = make_bot(a.bot, 0, dev)
    t0, total = time.time(), 0
    for part in range((a.deals + a.per_part - 1) // a.per_part):
        path = os.path.join(a.out, f"part_{part:05d}.pkl")
        if os.path.exists(path):
            continue
        ids = range(a.first_id + part * a.per_part, a.first_id + min(a.deals, (part + 1) * a.per_part))
        gen = torch.Generator(dev).manual_seed(ids[0])
        games = [(i, Deal((rng := random.Random(i)).randrange(4), rng)) for i in ids]
        recs = []
        while games:
            wait = []
            for i, d in games:
                while not d.done and len(legal := d.legal_actions()) == 1:
                    d.step(legal[0])
                if not d.done:
                    wait.append((i, d))
            games = wait
            for s in range(0, len(games), a.chunk):
                ids_, deals = zip(*games[s:s + a.chunk])
                infos = [d.info(d.current) for d in deals]
                legals = [list(x.legal) for x in infos]
                with torch.no_grad():
                    x = np.concatenate([encode(i, l) for i, l in zip(infos, legals)])
                    qs = bot.model(torch.from_numpy(x).to(dev)).float().cpu().numpy()
                qs = np.split(qs, np.cumsum([len(l) for l in legals])[:-1])
                nets = [int(np.argmax(q)) for q in qs]
                picks = list(nets)
                todo = [j for j, x in enumerate(infos) if x.phase != PHASE_TRUMP]
                if todo:
                    sub = lambda v: [v[j] for j in todo]
                    g, team, ok = make_sims(bot.belief, sub(deals), sub(infos), sub(legals), [W] * len(todo),
                                            gen, dev, bot.mix)
                    assert bool(ok.all())
                    start = torch.repeat_interleave(
                        torch.tensor([infos[j].trick_no for j in todo], device=dev),
                        torch.tensor([W * len(legals[j]) for j in todo], device=dev))
                    r, tr = rollout_with_stops(bot.model, g, team, [start + d for d in DEPTHS])
                    r, tr = r.float().cpu().numpy(), [v.float().cpu().numpy() for v in tr]
                    pos = 0
                    for j in todo:
                        n = len(legals[j])
                        cut = lambda v, w: v[pos:pos + w * n].reshape(w, n).copy()
                        m = cut(r, W)
                        recs.append(dict(deal=ids_[j], phase=infos[j].phase, trick=infos[j].trick_no,
                                         net=nets[j], q=qs[j].astype(np.float32), matrix=m,
                                         trunc={d: cut(tr[d], a.sample) for d in DEPTHS}))
                        pos += W * n
                        v = m[:a.sample].mean(0); v[nets[j]] += PRIOR_BONUS       # play on like Expert
                        picks[j] = int(v.argmax())
                for d, l, p in zip(deals, legals, picks):
                    d.step(l[p])
        with open(path + ".tmp", "wb") as f:
            pickle.dump(recs, f)
        os.replace(path + ".tmp", path)
        total += len(recs)
        print(f"[{time.strftime('%H:%M')}] part {part + 1}: {total} new decisions, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
