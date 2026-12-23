"""Collect full 100-world search matrices from Expert self-play (for the early-stop analysis)."""
import multiprocessing as mp, pickle, random, sys

def work(args):
    ids, out = args
    import torch; torch.set_num_threads(1)
    from konter.bots.dmc_bot import SearchBot
    from konter.engine import Deal, PHASE_TRUMP
    from konter.rl import search as S
    from konter.rl.features import encode
    bot = SearchBot("checkpoints/expert.pt", worlds=100, device="cuda", seed=ids[0],
                    belief_path="checkpoints/belief_expert.pt")
    recs = []
    for i in ids:
        rng = random.Random(i * 7919)
        d = Deal(rng.randrange(4))
        while not d.done:
            info = d.info(d.current)
            if len(info.legal) == 1 or info.phase == PHASE_TRUMP:
                d.step(bot.act(info)); continue
            from konter.bots.dmc_bot import match_call_rule
            if match_call_rule(info) is not None:
                d.step(bot.act(info)); continue
            pw = []
            legal, vals, w = S.search_values(bot.model, info, 100, bot.rng, "cuda",
                                             belief=bot.belief, mix=0.25, per_world=pw)
            with torch.no_grad():
                net = int(torch.argmax(bot.model(torch.from_numpy(encode(info, legal)).cuda())))
            if w:
                recs.append((info.phase, info.trick_no, net, pw[0].astype("float32")))
                v = vals.copy(); v[net] += 0.2
                d.step(legal[int(v.argmax())])
            else:
                d.step(legal[net])
    with open(out, "wb") as f:
        pickle.dump(recs, f)
    return len(recs)

if __name__ == "__main__":
    n, workers = int(sys.argv[1]), 14
    ids = list(range(500000, 500000 + n))
    jobs = [(ids[k::workers], f"experiments/earlystop/m{k}.pkl") for k in range(workers)]
    with mp.Pool(workers) as p:
        print(sum(p.map(work, jobs)), "decisions")
