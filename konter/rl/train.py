"""Deep Monte-Carlo self-play training (DouZero-style).

  python -m konter.rl.train --minutes 120
  python -m konter.rl.train --minutes 60 --resume checkpoints/latest.pt

Every decision of the network (trump choice, call, card) is stored as a (state, action)
feature row; once the deal ends, the row's target is the final deal reward for that
player's team. The network regresses Q(s, a) onto these Monte-Carlo returns and plays
epsilon-greedy w.r.t. Q.
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..bots import HeuristicBot
from .evaluate import evaluate
from .model import QNet, save_checkpoint, load_checkpoint
from .selfplay import run_deals, NET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60.0, help="wall-clock training budget")
    ap.add_argument("--deals-per-iter", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=1024, help="deals simulated in parallel")
    ap.add_argument("--eps", type=float, default=0.05, help="exploration rate (start)")
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=1e-5,
                    help="cosine decay of the learning rate to this value over the time budget; the end of a run "
                         "at a constant rate is noisy (decay/averaging gave +0.10 match points per deal)")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--reuse", type=float, default=2.0, help="avg times each sample is trained on")
    ap.add_argument("--buffer-iters", type=int, default=4)
    ap.add_argument("--shaping", type=float, default=0.1,
                    help="extra reward for card-point difference (x diff/40)")
    ap.add_argument("--heuristic-frac", type=float, default=0.15,
                    help="fraction of training deals played against the rule-based bot")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-deals", type=int, default=8000)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None,
                    help="start from these network weights, but fresh optimizer/counters/best")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = args.device
    rng = random.Random(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    start_iter, total_deals, best = 0, 0, -1e9
    if args.resume:
        model, ck = load_checkpoint(args.resume, device)
        start_iter = ck.get("iteration", 0)
        total_deals = ck.get("total_deals", 0)
        best = ck.get("best_eval", -1e9)
        print(f"resumed from {args.resume} (iter {start_iter}, {total_deals} deals)")
    elif args.init:
        model, _ = load_checkpoint(args.init, device)
        print(f"initialised weights from {args.init}")
    else:
        model = QNet(args.hidden, args.layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.resume and "optimizer" in ck:
        try:
            opt.load_state_dict(ck["optimizer"])
        except Exception:
            pass

    heuristic = HeuristicBot()

    def agents_for_deal(i, r):
        if r.random() < args.heuristic_frac:
            net_even = r.random() < 0.5
            agents = [NET if (s % 2 == 0) == net_even else heuristic for s in range(4)]
        else:
            agents = [NET] * 4
        return r.randrange(4), agents

    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["iter", "deals", "minutes", "loss", "rows", "eps",
                      "eval_avg_reward", "eval_win_rate", "eval_stderr"])

    buffer: collections.deque = collections.deque(maxlen=args.buffer_iters)
    t0 = time.time()
    it = start_iter
    budget = args.minutes * 60
    while time.time() - t0 < budget:
        frac = min(1.0, (time.time() - t0) / budget)
        eps = args.eps + (args.eps_end - args.eps) * frac
        for g in opt.param_groups:
            g["lr"] = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + math.cos(math.pi * frac))
        model.eval()
        tg = time.time()
        out = run_deals(args.deals_per_iter, model, agents_for_deal, eps=eps, device=device,
                        rng=rng, collect=True, shaping=args.shaping, parallel=args.parallel)
        gen_time = time.time() - tg
        total_deals += args.deals_per_iter
        buffer.append((torch.from_numpy(out.X).to(device), torch.from_numpy(out.y).to(device)))
        Xb = torch.cat([b[0] for b in buffer])
        yb = torch.cat([b[1] for b in buffer])

        model.train()
        n_updates = max(1, math.ceil(len(out.y) * args.reuse / args.batch))
        losses = []
        for _ in range(n_updates):
            idx = torch.randint(0, len(yb), (args.batch,), device=device)
            loss = F.mse_loss(model(Xb[idx]), yb[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            losses.append(loss.item())
        it += 1
        mean_loss = float(np.mean(losses))
        minutes = (time.time() - t0) / 60
        row = [it, total_deals, f"{minutes:.2f}", f"{mean_loss:.4f}", len(out.y), f"{eps:.3f}", "", "", ""]
        msg = (f"iter {it:5d} | deals {total_deals:9d} | {minutes:6.1f} min | loss {mean_loss:.4f} | "
               f"rows {len(out.y)} | gen {gen_time:.1f}s")

        extra = dict(iteration=it, total_deals=total_deals, best_eval=best,
                     optimizer=opt.state_dict())
        if it % args.eval_every == 0:
            model.eval()
            ev = evaluate(model, heuristic, args.eval_deals, device, seed=it, parallel=args.parallel)
            row[6:9] = [f"{ev['avg_reward']:.4f}", f"{ev['win_rate']:.4f}", f"{ev['stderr']:.4f}"]
            msg += (f" || vs heuristic: reward {ev['avg_reward']:+.3f} ± {ev['stderr']:.3f}, "
                    f"win {ev['win_rate']:.3f}")
            if ev["avg_reward"] > best:
                best = ev["avg_reward"]
                extra["best_eval"] = best
                save_checkpoint(os.path.join(args.out, "best.pt"), model, extra)
                msg += " (new best)"
            save_checkpoint(os.path.join(args.out, f"iter_{it:06d}.pt"), model, extra)
        save_checkpoint(os.path.join(args.out, "latest.pt"), model, extra)
        print(msg, flush=True)
        log.writerow(row)
        logf.flush()
    logf.close()
    print("done.")


if __name__ == "__main__":
    main()
