"""Decision benchmark for search variants (early stop, pruning, fewer worlds, ...).

Expert plays deals against itself. At every search decision, 500 worlds are played out for every
legal move and stored:
  - worlds 0..99:   the sample a search variant gets to see (what a real 100-world search sees)
  - worlds 100..499: an independent, more accurate rating used as the "true" value of each move
A variant is then scored offline in seconds: its loss per decision = true value of the best move
minus true value of the move it picks, and its work = rollouts it needed.

  python -m tools.search_benchmark --deals 5000 --out data/searchbench       # generate (resumable)
Each part file holds: matrix (worlds x moves, float32), net pick, phase, trick, deal id.
"""
import argparse, multiprocessing as mp, os, pickle, random


def work(args):
    ids, out, sample, truth = args
    if os.path.exists(out):
        return 0
    import torch; torch.set_num_threads(1)
    import numpy as np
    from konter.bots.dmc_bot import SearchBot, match_call_rule
    from konter.engine import Deal, PHASE_TRUMP
    from konter.rl import search as S
    from konter.rl.features import encode
    bot = SearchBot("checkpoints/expert.pt", worlds=100, device="cuda", seed=ids[0],
                    belief_path="checkpoints/belief_expert.pt")
    recs = []
    for i in ids:
        d = Deal(random.Random(i * 7919).randrange(4))
        bot.rng = random.Random(i)
        while not d.done:
            info = d.info(d.current)
            if len(info.legal) == 1 or info.phase == PHASE_TRUMP or match_call_rule(info) is not None:
                d.step(bot.act(info)); continue
            pw = []
            legal, _, w = S.search_values(bot.model, info, sample + truth, bot.rng, "cuda",
                                          belief=bot.belief, mix=0.25, per_world=pw)
            with torch.no_grad():
                net = int(torch.argmax(bot.model(torch.from_numpy(encode(info, legal)).cuda())))
            if w < sample + 50:              # (almost) no consistent worlds: skip
                d.step(legal[net]); continue
            m = pw[0].astype(np.float32)
            recs.append(dict(deal=i, phase=info.phase, trick=info.trick_no, net=net, matrix=m))
            v = m[:sample].mean(0); v[net] += S.PRIOR_BONUS     # play on like Expert (100 worlds)
            d.step(legal[int(v.argmax())])
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(recs, f)
    os.replace(tmp, out)
    return len(recs)


def load(folder):
    import glob
    return [r for f in sorted(glob.glob(os.path.join(folder, "part_*.pkl")))
            for r in pickle.load(open(f, "rb"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=5000)
    ap.add_argument("--first-id", type=int, default=7_000_000)
    ap.add_argument("--per-part", type=int, default=50)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--truth", type=int, default=400)
    ap.add_argument("--out", default="data/searchbench")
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
