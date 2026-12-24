"""Search data for expert iteration, played out on the GPU: same files as konter/rl/gen_search.py
(dist_train.py reads both), but one process and many more worlds per decision for the same time.

  python -m konter.rl.gen_search_gpu --net checkpoints/expert.pt --belief checkpoints/belief_expert.pt \\
      --deals 60000 --first-id 3000000 --worlds 128 --out data/gen4

The deals of one part are played side by side; finished parts are kept, so an interrupted run
continues where it stopped. As in gen_search, the search picks every move by its plain average (no
head start for the network) and a share --eps of the moves is random for variety.
"""
import argparse
import os
import pickle
import random
import time

import numpy as np
import torch

from ..engine import Deal, PHASE_TRUMP
from .features import encode
from .gpu_search import search_matrices


@torch.no_grad()
def play_part(model, belief, ids, worlds, eps, mix, gen, device="cuda", max_sims=200_000, decisions_per_step=4096):
    """Play the deals `ids`; returns (X, Y, D, decisions, games) as gen_search._job."""
    class G:
        pass
    games = []
    for gid in ids:
        g = G()
        g.id, g.rng = gid, random.Random(7_919 * gid + 13)
        g.dealer = g.rng.randrange(4)
        g.deal = Deal(g.dealer, g.rng)
        g.hands = [list(h) for h in g.deal.full_hands]
        g.actions, g.recs = [], []
        games.append(g)

    def step(g, a):
        g.deal.step(a)
        g.actions.append(a)

    while True:
        wait = []
        for g in games:
            while not g.deal.done and len(legal := g.deal.legal_actions()) == 1:
                step(g, legal[0])
            if not g.deal.done:
                wait.append(g)
        if not wait:
            break
        for s in range(0, len(wait), decisions_per_step):
            gs = wait[s:s + decisions_per_step]
            infos = [g.deal.info(g.deal.current) for g in gs]
            legals = [list(i.legal) for i in infos]
            feats = [encode(i, l) for i, l in zip(infos, legals)]
            trump = [j for j, i in enumerate(infos) if i.phase == PHASE_TRUMP]
            rest = [j for j, i in enumerate(infos) if i.phase != PHASE_TRUMP]
            if trump:                                  # trump: the network decides, no search target
                q = model(torch.from_numpy(np.concatenate([feats[j] for j in trump])).to(device))
                q = q.float().cpu().numpy().reshape(len(trump), 4)
                for j, qq in zip(trump, q):
                    g = gs[j]
                    a = legals[j][int(np.argmax(qq))] if g.rng.random() >= eps else g.rng.choice(legals[j])
                    step(g, a)
            if rest:
                sub = lambda v: [v[j] for j in rest]
                ms = search_matrices(model, belief, [gs[j].deal for j in rest], sub(infos), sub(legals),
                                     worlds, gen, device, mix=mix, max_sims=max_sims)
                for j, m in zip(rest, ms):
                    g, legal = gs[j], legals[j]
                    if len(m):
                        vals = m.mean(0)
                        g.recs.append((len(g.actions), feats[j].astype(np.float16), vals.astype(np.float32)))
                        a = legal[int(np.argmax(vals))]
                    else:
                        a = g.rng.choice(legal)
                    if g.rng.random() < eps:
                        a = g.rng.choice(legal)
                    step(g, a)
    X, Y, D, decisions = [], [], [], []
    for g in games:
        for n_before, x, y in g.recs:
            D.append(np.full(len(y), len(decisions), np.int32))
            decisions.append((g.id, n_before, len(y)))
            X.append(x)
            Y.append(y)
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(D), decisions,
            [(g.id, g.dealer, g.hands, g.actions) for g in games])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--belief", default="")
    ap.add_argument("--deals", type=int, default=60000)
    ap.add_argument("--first-id", type=int, default=0)
    ap.add_argument("--part-deals", type=int, default=2000)
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--mix", type=float, default=0.25)
    ap.add_argument("--max-sims", type=int, default=200_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-file", default="")
    a = ap.parse_args()
    from .belief import load_belief
    from .model import load_checkpoint
    os.makedirs(a.out, exist_ok=True)
    model, _ = load_checkpoint(a.net, a.device)
    belief = load_belief(a.belief, a.device) if a.belief else None
    t0, deals, rows = time.time(), 0, 0
    for j, s in enumerate(range(a.first_id, a.first_id + a.deals, a.part_deals)):
        path = os.path.join(a.out, f"part_{j:04d}")
        if os.path.exists(path + ".npz"):
            continue
        ids = list(range(s, min(s + a.part_deals, a.first_id + a.deals)))
        gen = torch.Generator(a.device).manual_seed(s)
        X, Y, D, decisions, games = play_part(model, belief, ids, a.worlds, a.eps, a.mix, gen, a.device, a.max_sims)
        np.savez(path + ".tmp.npz", X=X, Y=Y, D=D)
        with open(path + ".pkl", "wb") as f:
            pickle.dump({"decisions": decisions, "games": games}, f)
        os.replace(path + ".tmp.npz", path + ".npz")
        deals += len(ids)
        rows += len(Y)
        print(f"[{time.strftime('%H:%M:%S')}] part {j}: {deals} deals, {rows} rows, "
              f"{deals / (time.time() - t0):.1f} deals/s", flush=True)
        if a.stop_file and os.path.exists(a.stop_file):
            print("stop file found - stopping (finished parts are kept)", flush=True)
            break
    print(f"[{time.strftime('%H:%M:%S')}] done: {deals} deals in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
