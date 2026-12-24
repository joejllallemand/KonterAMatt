"""Compare two bots of any kind (incl. the slow search bot) on many CPU cores.

  python -m konter.rl.eval_bots --a search:checkpoints/best.pt --b dmc:checkpoints/best.pt --deals 2000
  python -m konter.rl.eval_bots --a search:checkpoints/best.pt:80 --b heuristic

Bot specs: heuristic | random | dmc:<checkpoint> | search:<checkpoint>[:worlds][~bonus][!early-stop z][#t1=<worlds>,prune=<z>][@<belief checkpoint>]

Long runs: add --save results.jsonl (resumable: rerun the same command to continue) and
optionally --stop-file STOP (the run ends cleanly once that file exists).
Duplicate format: every deal is played twice with the same cards, team A sitting once on
seats 0/2 and once on 1/3, so card luck cancels out.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import time

import numpy as np


def make_bot(spec: str, seed: int = 0, device: str = "cpu"):
    from ..bots import HeuristicBot, RandomBot
    from ..bots.dmc_bot import DMCBot, SearchBot
    if spec == "heuristic":
        return HeuristicBot()
    if spec == "random":
        return RandomBot(seed)
    kind, _, rest = spec.partition(":")
    if kind == "dmc":
        return DMCBot(rest, device)
    if kind == "search":
        # search:<ckpt>[:worlds][~bonus][@<belief ckpt>]   (bonus: see search.PRIOR_BONUS)
        rest, _, belief = rest.partition("@")
        # options after '#': t1=<worlds in trick 1, 0 = network only>, calls=search (t1 not for
        # the Matt/Konter calls), prune=<z>; only in eval_gpu: inner=<worlds>, plies=<turns>,
        # from=<trick> (smarter play-outs, see gpu_smart.py)
        rest, _, opts = rest.partition("#")
        opt = dict(o.split("=") for o in opts.split(",") if o)
        early = 0.0
        head, _, tail = rest.rpartition("!")
        if head and re.fullmatch(r"\d+(\.\d+)?", tail):
            rest, early = head, float(tail)
        bonus = None
        head, _, tail = rest.rpartition("~")
        if head and re.fullmatch(r"\d+(\.\d+)?", tail):
            rest, bonus = head, float(tail)
        path, worlds = rest, 40
        head, _, tail = rest.rpartition(":")
        if head and tail.isdigit():
            path, worlds = head, int(tail)
        return SearchBot(path, worlds=worlds, device=device, seed=seed,
                         belief_path=belief or None, prior_bonus=bonus, early_z=early,
                         prune_z=float(opt.get("prune", 0)),
                         trick1_worlds=int(opt["t1"]) if "t1" in opt else None,
                         search_calls=opt.get("calls") == "search",
                         inner_worlds=int(opt.get("inner", 0)),
                         inner_plies=int(opt.get("plies", 2)), inner_from=int(opt.get("from", 3)))
    raise ValueError(spec)


_BOT_CACHE: dict = {}


def _bots(spec_a, spec_b, seed, device):
    """Bots are loaded once per worker process and reseeded per job (with small jobs and a
    GPU, reloading the networks every job would cost more than the games themselves)."""
    import random as _r
    key = (spec_a, spec_b, device)
    if key not in _BOT_CACHE:
        _BOT_CACHE.clear()
        _BOT_CACHE[key] = (make_bot(spec_a, seed, device), make_bot(spec_b, seed + 1, device))
    a, b = _BOT_CACHE[key]
    for bot, s in ((a, seed), (b, seed + 1)):
        if hasattr(bot, "rng"):
            bot.rng = _r.Random(s)
    return a, b


def _worker(job):
    spec_a, spec_b, deal_ids, device, log = (*job, *("cpu", False)[len(job) - 3:])
    import torch
    torch.set_num_threads(1)
    from ..engine import Deal
    a, b = _bots(spec_a, spec_b, deal_ids[0], device)
    for bot in (a, b):
        if hasattr(bot, "decision_log"):
            bot.decision_log = [] if log else None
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
            offset: int = 0, device: str = "cpu") -> dict:
    """Duplicate match A vs B; returns avg reward/deal for A (+ stderr) and win/draw rates."""
    workers = workers or max(1, mp.cpu_count() - 2)
    ids = list(range(offset, offset + deals))
    chunk = max(1, len(ids) // (workers * 4))
    jobs = [(spec_a, spec_b, ids[i:i + chunk], device) for i in range(0, len(ids), chunk)]
    with mp.Pool(workers) as pool:
        res = [p for part in pool.map(_worker, jobs) for p in part]
    pair_r = np.array([(x[0][0] + x[1][0]) / 2 for x in res])
    games = [g for x in res for g in x]
    n = len(games)
    return dict(avg_reward=float(pair_r.mean()), stderr=float(pair_r.std() / np.sqrt(len(pair_r))),
                win_rate=sum(g[1] for g in games) / n, draw_rate=sum(g[2] for g in games) / n,
                games=n)


def _summary(res) -> str:
    pair_r = np.array([(x[0][0] + x[1][0]) / 2 for x in res])
    games = [g for x in res for g in x]
    n = len(games)
    return (f"{len(res)} duplicate deals: avg reward/deal {pair_r.mean():+.4f} "
            f"+- {pair_r.std() / np.sqrt(len(pair_r)):.4f}, "
            f"win {sum(g[1] for g in games) / n:.3f}, draw {sum(g[2] for g in games) / n:.3f}")


def _load_saved(path: str, spec_a: str, spec_b: str) -> dict:
    """Results of an earlier (interrupted) run: {deal id: pair}. Refuses a file of other bots."""
    done = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:      # line cut off when the run was killed
                continue
            if "a" in rec:
                if (rec["a"], rec["b"]) != (spec_a, spec_b):
                    raise SystemExit(f"{path} holds results of {rec['a']} vs {rec['b']}, not these bots")
                continue
            done[rec["id"]] = [tuple(g) for g in rec["pair"]]
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="heuristic")
    ap.add_argument("--deals", type=int, default=2000, help="deals (each played twice)")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--save", help="results file (JSON lines). Makes the run resumable: every finished "
                                   "deal is written at once, and running the same command again "
                                   "skips the deals already in the file.")
    ap.add_argument("--stop-file", help="the run ends cleanly (results kept) as soon as this file exists")
    ap.add_argument("--device", default="cpu",
                    help="'cuda' runs the networks on the GPU (all workers share it); the game "
                         "logic stays on the CPU")
    ap.add_argument("--decision-log",
                    help="JSON-lines file: for every search decision, what other variants (fewer "
                         "worlds, other bonus values) would have picked; read with "
                         "tools/decision_stats.py")
    args = ap.parse_args()
    if args.device != "cpu":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(f"--device {args.device}: no CUDA GPU available")
    done = _load_saved(args.save, args.a, args.b) if args.save else {}
    ids = [i for i in range(args.deals) if i not in done]
    if args.save:
        print(f"{args.a} vs {args.b}: {len(done)} of {args.deals} deals already in {args.save}, "
              f"{len(ids)} to go", flush=True)
    if ids:
        # small jobs when saving, so an interruption loses little work
        chunk = 2 if args.save else max(1, len(ids) // (args.workers * 4))
        log_on = bool(args.decision_log)
        jobs = [(args.a, args.b, ids[i:i + chunk], args.device, log_on)
                for i in range(0, len(ids), chunk)]
        t0, last = time.time(), time.time()
        new = 0
        out = open(args.save, "a", encoding="utf-8") if args.save else None
        if out and not done:
            out.write(json.dumps({"a": args.a, "b": args.b}) + "\n")
        dlog = open(args.decision_log, "a", encoding="utf-8") if log_on else None
        pool = mp.Pool(args.workers)
        stopped = False
        try:
            for job, part, logs in zip_jobs(pool, jobs):
                for i, pair in zip(job[2], part):
                    done[i] = pair
                    if out:
                        out.write(json.dumps({"id": i, "pair": pair}) + "\n")
                if out:
                    out.flush()
                if dlog and logs:
                    # one line per job: the deals it played and every search decision of bot A / B
                    dlog.write(json.dumps({"ids": job[2], "a": logs[0], "b": logs[1]}) + "\n")
                    dlog.flush()
                new += len(part)
                if time.time() - last > 300:     # progress every 5 minutes
                    last = time.time()
                    rate = new / (last - t0)
                    eta = (len(ids) - new) / rate / 3600 if rate else float("nan")
                    print(f"  [{time.strftime('%H:%M')}] {len(done)}/{args.deals} deals, "
                          f"~{eta:.1f} h left | {_summary(list(done.values()))}", flush=True)
                if args.stop_file and os.path.exists(args.stop_file):
                    stopped = True
                    break
        except KeyboardInterrupt:
            stopped = True
        finally:
            pool.terminate()
            pool.join()
            if out:
                out.close()
            if dlog:
                dlog.close()
        if stopped:
            print(f"  stopped at {len(done)}/{args.deals} deals - run the same command again to continue",
                  flush=True)
            if done:
                print(f"  so far: {_summary(list(done.values()))}", flush=True)
            raise SystemExit(3)
        print(f"  {time.time() - t0:.0f}s for {new} deals", flush=True)
    res = [done[i] for i in sorted(done) if i < args.deals]
    print(f"{args.a} vs {args.b}: {2 * len(res)} games, {_summary(res)}", flush=True)


def zip_jobs(pool, jobs):
    """(job, result) in completion order."""
    return pool.imap_unordered(_run_job, jobs)


def _run_job(job):
    """(job, results, decision logs of bot A and bot B for this job, or None)."""
    out = _worker(job)
    a, b = next(iter(_BOT_CACHE.values()))
    logs = [getattr(a, "decision_log", None), getattr(b, "decision_log", None)]
    return job, out, logs if any(x is not None for x in logs) else None


if __name__ == "__main__":
    main()
