"""Expert iteration: the network learns from the determinized search.

  python -m konter.rl.distill --init checkpoints/best.pt --hours 5 --out distill

Each generation:
  1. CPU workers play deals in which every card / call decision is made by the search
     (current network + `--worlds` sampled card distributions). For every such decision the
     search value of *every* legal action is stored as a training target.
  2. The network is trained on the GPU to predict these search values (low-noise targets),
     mixed with ordinary Monte-Carlo self-play rows (keeps trump choice and calibration).
  3. The new plain network is compared with the previous generation and with the start
     network (duplicate deals, no search) and saved.
Better network -> better search -> better targets -> ...
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import time

import numpy as np


# ------------------------------------------------------------------ data generation (CPU)
def _gen_worker(job):
    ck_path, deal_ids, worlds, eps = job
    import torch
    torch.set_num_threads(1)
    from ..engine import Deal, PHASE_TRUMP
    from ..rl.model import load_checkpoint
    from ..rl.features import encode
    from ..rl.search import search_values
    model, _ = load_checkpoint(ck_path, "cpu")
    X, Y = [], []
    for i in deal_ids:
        rng = random.Random(7_919 * i + 13)
        d = Deal(rng.randrange(4), rng)
        while not d.done:
            info = d.info(d.current)
            legal = info.legal
            if len(legal) == 1:
                d.step(legal[0])
                continue
            if d.phase == PHASE_TRUMP:
                with torch.no_grad():
                    q = model(torch.from_numpy(encode(info, legal))).numpy()
                a = legal[int(np.argmax(q))] if rng.random() >= eps else rng.choice(legal)
                d.step(a)
                continue
            lg, vals, n = search_values(model, info, worlds, rng)
            if n:
                X.append(encode(info, lg).astype(np.float16))
                Y.append(vals.astype(np.float32))
                a = lg[int(np.argmax(vals))]
            else:
                a = rng.choice(legal)
            if rng.random() < eps:
                a = rng.choice(legal)
            d.step(a)
    if not X:
        return np.zeros((0, 1), np.float16), np.zeros(0, np.float32)
    return np.concatenate(X), np.concatenate(Y)


def generate(ck_path: str, first_id: int, n_deals: int, worlds: int, eps: float, workers: int):
    ids = list(range(first_id, first_id + n_deals))
    chunk = max(1, len(ids) // (workers * 3))
    jobs = [(ck_path, ids[i:i + chunk], worlds, eps) for i in range(0, len(ids), chunk)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_gen_worker, jobs)
    X = np.concatenate([p[0] for p in parts if len(p[1])])
    Y = np.concatenate([p[1] for p in parts if len(p[1])])
    return X, Y


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="start network (checkpoint)")
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--deals-per-gen", type=int, default=6000)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--eps", type=float, default=0.03, help="random moves for state diversity")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=float, default=3.0, help="passes over the search data per gen")
    ap.add_argument("--keep-gens", type=int, default=2, help="search data of last N gens is used")
    ap.add_argument("--mc-weight", type=float, default=0.5)
    ap.add_argument("--eval-deals", type=int, default=20000)
    ap.add_argument("--out", default="distill")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from .model import load_checkpoint, save_checkpoint
    from .selfplay import run_deals, NET
    from .eval_bots import compare

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(args.init, device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_path = os.path.join(args.out, "gen_000.pt")
    save_checkpoint(start_path, model, dict(generation=0))
    prev_path = start_path
    logf = open(os.path.join(args.out, "log.txt"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"start: init={args.init}, worlds={args.worlds}, deals/gen={args.deals_per_gen}, "
        f"workers={args.workers}, device={device}")
    t0 = time.time()
    data: list = []
    rng = random.Random(1)
    gen = 0
    best_vs_start = 0.0
    while time.time() - t0 < args.hours * 3600:
        gen += 1
        tg = time.time()
        X, Y = generate(prev_path, gen * 1_000_000, args.deals_per_gen, args.worlds, args.eps,
                        args.workers)
        data.append((torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)))
        data = data[-args.keep_gens:]
        Xs = torch.cat([d[0] for d in data])
        Ys = torch.cat([d[1] for d in data])
        t_gen = time.time() - tg

        # fresh Monte-Carlo self-play rows (all phases incl. trump choice)
        model.eval()
        mc = run_deals(8192, model, lambda i, r: (r.randrange(4), [NET] * 4), eps=0.03,
                       device=device, rng=rng, collect=True, shaping=0.1, parallel=1024)
        Xm = torch.from_numpy(mc.X).to(device)
        Ym = torch.from_numpy(mc.y).to(device)

        model.train()
        steps = max(1, int(args.epochs * len(Ys) / args.batch))
        losses = []
        for _ in range(steps):
            i = torch.randint(0, len(Ys), (args.batch,), device=device)
            j = torch.randint(0, len(Ym), (args.batch // 4,), device=device)
            loss_s = F.mse_loss(model(Xs[i].float()), Ys[i])
            loss_m = F.mse_loss(model(Xm[j]), Ym[j])
            loss = loss_s + args.mc_weight * loss_m
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            losses.append((loss_s.item(), loss_m.item()))
        model.eval()
        ls = np.mean(losses, axis=0)
        path = os.path.join(args.out, f"gen_{gen:03d}.pt")
        save_checkpoint(path, model, dict(generation=gen))

        r_prev = compare(f"dmc:{path}", f"dmc:{prev_path}", args.eval_deals, args.workers, offset=gen * 100_000)
        r_start = compare(f"dmc:{path}", f"dmc:{start_path}", args.eval_deals, args.workers, offset=gen * 100_000 + 50_000)
        log(f"gen {gen}: {len(Y)} search rows ({t_gen / 60:.1f} min), {steps} steps, "
            f"loss search {ls[0]:.4f} / mc {ls[1]:.4f} | vs prev {r_prev['avg_reward']:+.3f}"
            f"±{r_prev['stderr']:.3f} | vs start {r_start['avg_reward']:+.3f}±{r_start['stderr']:.3f} "
            f"| {(time.time() - t0) / 3600:.2f} h")
        if r_start["avg_reward"] > best_vs_start:
            best_vs_start = r_start["avg_reward"]
            save_checkpoint(os.path.join(args.out, "best.pt"), model, dict(generation=gen))
            log(f"  -> new best (vs start {best_vs_start:+.3f})")
        prev_path = path
    log("done.")


if __name__ == "__main__":
    main()
