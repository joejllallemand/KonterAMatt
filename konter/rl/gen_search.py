"""Search data for expert iteration: deals played by the search, with the search value of every
legal move stored as a training target (see docs/NETWORK_AND_TRAINING.md).

  python -m konter.rl.gen_search --net checkpoints/expert.pt --belief checkpoints/belief_expert.pt       --deals 60000 --first-id 3000000 --out data/gen4

Networks run on the GPU in every worker (--device cuda); finished parts are kept, so an interrupted
run continues where it stopped. Each part also stores the full game records.
"""
import argparse, ctypes, multiprocessing as mp, os, pickle, random, sys, time

import numpy as np

from . import features

_W = {}


def _init(net, belief, device):
    import torch
    torch.set_num_threads(1)
    from .model import load_checkpoint
    from .belief import load_belief
    _W["model"], _ = load_checkpoint(net, device)
    _W["belief"] = load_belief(belief, device) if belief else None
    _W["device"] = device


def _job(args):
    ids, worlds, eps, mix = args
    import torch
    from ..engine import Deal, PHASE_TRUMP
    from .search import search_values
    Fm = features
    model, belief, device = _W["model"], _W["belief"], _W["device"]
    X, Y, D, decisions, games = [], [], [], [], []
    for gid in ids:
        rng = random.Random(7_919 * gid + 13)
        dealer = rng.randrange(4)
        d = Deal(dealer, rng)
        hands = [list(h) for h in d.full_hands]
        actions = []
        while not d.done:
            info = d.info(d.current)
            legal = info.legal
            if len(legal) == 1:
                a = legal[0]
            elif d.phase == PHASE_TRUMP:
                with torch.no_grad():
                    q = model(torch.from_numpy(Fm.encode(info, legal)).to(device)).float().cpu().numpy()
                a = legal[int(np.argmax(q))] if rng.random() >= eps else rng.choice(legal)
            else:
                lg, vals, n = search_values(model, info, worlds, rng, device, belief=belief, mix=mix)
                if n:
                    k = len(decisions)
                    X.append(features.encode(info, lg).astype(np.float16))
                    Y.append(vals.astype(np.float32))
                    D.append(np.full(len(lg), k, np.int32))
                    decisions.append((gid, len(actions), len(lg)))
                    a = lg[int(np.argmax(vals))]
                else:
                    a = rng.choice(legal)
                if rng.random() < eps:
                    a = rng.choice(legal)
            d.step(a)
            actions.append(a)
        games.append((gid, dealer, hands, actions))
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(D), decisions, games)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--belief", default="")
    ap.add_argument("--deals", type=int, default=60000)
    ap.add_argument("--first-id", type=int, default=0)
    ap.add_argument("--job-deals", type=int, default=250)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--mix", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-file", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if sys.platform == "win32":    # stay responsive while all cores work
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    jobs = []
    for j, s in enumerate(range(a.first_id, a.first_id + a.deals, a.job_deals)):
        path = os.path.join(a.out, f"part_{j:04d}.npz")
        if not os.path.exists(path):
            jobs.append((j, list(range(s, min(s + a.job_deals, a.first_id + a.deals)))))
    print(f"[{time.strftime('%H:%M:%S')}] {len(jobs)} jobs to do ({a.deals} deals, {a.worlds} worlds, belief={bool(a.belief)})", flush=True)
    t0 = time.time(); done_deals = 0; rows = 0
    with mp.Pool(a.workers, initializer=_init, initargs=(a.net, a.belief, a.device)) as pool:
        it = pool.imap_unordered(_run, [(j, ids, a.worlds, a.eps, a.mix) for j, ids in jobs])
        for j, ids, (X, Y, D, decisions, games) in it:
            np.savez(os.path.join(a.out, f"part_{j:04d}.tmp.npz"), X=X, Y=Y, D=D)
            with open(os.path.join(a.out, f"part_{j:04d}.pkl"), "wb") as f:
                pickle.dump({"decisions": decisions, "games": games}, f)
            os.replace(os.path.join(a.out, f"part_{j:04d}.tmp.npz"), os.path.join(a.out, f"part_{j:04d}.npz"))
            done_deals += len(ids); rows += len(Y)
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] part {j}: {done_deals} deals, {rows} rows, "
                  f"{done_deals / el:.1f} deals/s", flush=True)
            if a.stop_file and os.path.exists(a.stop_file):
                print("stop file found - stopping (finished parts are kept)", flush=True)
                pool.terminate()
                break
    print(f"[{time.strftime('%H:%M:%S')}] done: {done_deals} deals in {(time.time() - t0) / 60:.1f} min", flush=True)


def _run(job):
    j, ids, worlds, eps, mix = job
    return j, ids, _job((ids, worlds, eps, mix))


if __name__ == "__main__":
    main()
