"""Decision benchmark, version 2: like tools/search_benchmark.py, plus what is needed to test
  - skipping the search when the network is sure:   "q"  = the network's value of every legal move
  - shorter play-outs (network estimate after N tricks): "trunc" = for the first 100 worlds, the value of
    every move when the play-out stops after the current trick (depth 0), one more (1) or two more (2)
    and the network's value of the position there replaces the rest of the deal.
"matrix" holds full play-outs: worlds 0..99 for the variant, 100..499 as the independent truth.
  python -m tools.search_benchmark2 --deals 3000 --out data/searchbench2
"""
import argparse, multiprocessing as mp, os, pickle, random

DEPTHS = (0, 1, 2)


def work(args):
    ids, out, sample, truth = args
    if os.path.exists(out):
        return 0
    import numpy as np, torch
    torch.set_num_threads(1)
    from konter.bots.dmc_bot import SearchBot, match_call_rule
    from konter.engine import Deal, PHASE_TRUMP
    from konter.rl import search as S
    from konter.rl.belief import card_probs
    from konter.rl.fastfeat import rollout, encode_deal
    from konter.rl.features import encode
    dev = "cuda"
    bot = SearchBot("checkpoints/expert.pt", worlds=100, device=dev, seed=ids[0],
                    belief_path="checkpoints/belief_expert.pt")
    model = bot.model

    def value(d, team):
        r = d.result
        return r.reward(team) + 0.1 * (r.team_points[team] - r.team_points[1 - team]) / 40.0

    @torch.no_grad()
    def rollout_until(deals, stop_trick):
        active = [d for d in deals if not d.done and d.trick_no <= stop_trick]
        while active:
            feats, sizes, legals, todo = [], [], [], []
            for d in active:
                legal = d.legal_actions()
                while len(legal) == 1 and not d.done and d.trick_no <= stop_trick:
                    d.step(legal[0])
                    if d.done or d.trick_no > stop_trick:
                        break
                    legal = d.legal_actions()
                if d.done or d.trick_no > stop_trick:
                    continue
                feats.append(encode_deal(d, legal)); sizes.append(len(legal)); legals.append(legal); todo.append(d)
            if not todo:
                break
            q = model(torch.from_numpy(np.concatenate(feats)).to(dev)).float().cpu().numpy()
            off = 0
            for d, n, legal in zip(todo, sizes, legals):
                d.step(legal[int(q[off:off + n].argmax())]); off += n
            active = [d for d in todo if not d.done and d.trick_no <= stop_trick]

    @torch.no_grad()
    def leaf_values(deals, team):
        out = np.zeros(len(deals))
        feats, sizes, idx = [], [], []
        for i, d in enumerate(deals):
            if d.done:
                out[i] = value(d, team); continue
            legal = d.legal_actions()
            feats.append(encode_deal(d, legal)); sizes.append(len(legal)); idx.append(i)
        if feats:
            q = model(torch.from_numpy(np.concatenate(feats)).to(dev)).float().cpu().numpy()
            off = 0
            for i, n in zip(idx, sizes):
                v = float(q[off:off + n].max()); off += n
                out[i] = v if deals[i].current % 2 == team else -v
        return out

    recs = []
    for i in ids:
        d = Deal(random.Random(i * 7919).randrange(4))
        rng = random.Random(i)
        bot.rng = rng
        while not d.done:
            info = d.info(d.current)
            if len(info.legal) == 1 or info.phase == PHASE_TRUMP or match_call_rule(info) is not None:
                d.step(bot.act(info)); continue
            legal, team = list(info.legal), info.seat % 2
            probs = card_probs(bot.belief, info, dev)
            worlds = []
            for _ in range(sample + truth):
                w = S.sample_world(info, rng, None if rng.random() < 0.25 else probs)
                if w is not None:
                    worlds.append(w)
            with torch.no_grad():
                q = model(torch.from_numpy(encode(info, legal)).to(dev)).float().cpu().numpy().ravel()
            net = int(q.argmax())
            if len(worlds) < sample + 50:
                d.step(legal[net]); continue
            sims = []
            for w in worlds:
                for a in legal:
                    s = S.deal_from_world(info, w); s.step(a); sims.append(s)
            rollout(model, sims, dev)
            m = np.array([value(s, team) for s in sims], np.float32).reshape(len(worlds), len(legal))
            trunc = {}
            for depth in DEPTHS:
                ts = []
                for w in worlds[:sample]:
                    for a in legal:
                        s = S.deal_from_world(info, w); s.step(a); ts.append(s)
                rollout_until(ts, info.trick_no + depth)
                trunc[depth] = leaf_values(ts, team).astype(np.float32).reshape(sample, len(legal))
            recs.append(dict(deal=i, phase=info.phase, trick=info.trick_no, net=net, q=q.astype(np.float32),
                             matrix=m, trunc=trunc))
            v = m[:sample].mean(0); v[net] += S.PRIOR_BONUS
            d.step(legal[int(v.argmax())])
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(recs, f)
    os.replace(tmp, out)
    return len(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=3000)
    ap.add_argument("--first-id", type=int, default=8_000_000)
    ap.add_argument("--per-part", type=int, default=30)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--truth", type=int, default=400)
    ap.add_argument("--out", default="data/searchbench2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = list(range(a.first_id, a.first_id + a.deals))
    jobs = [(ids[k:k + a.per_part], os.path.join(a.out, f"part_{k // a.per_part:05d}.pkl"), a.sample, a.truth)
            for k in range(0, len(ids), a.per_part)]
    with mp.Pool(a.workers) as p:
        n = 0
        for k, c in enumerate(p.imap_unordered(work, jobs), 1):
            n += c
            print(f"{k}/{len(jobs)} parts, {n} new decisions", flush=True)


if __name__ == "__main__":
    main()
