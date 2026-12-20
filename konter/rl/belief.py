"""Belief network: who holds which hidden card?

From one player's point of view, for every card that is neither in his hand nor played yet,
the network estimates the probability that it sits with relative seat 1 (next player, left),
2 (partner) or 3 (previous player, right). It sees everything that player has seen, including
the full trick history (who led, who played what in which order, who won), so it can learn
soft clues such as "did not take an expensive trick although he could have".

Hard facts (voids, hand sizes, cards a caller must hold) are applied as a mask, so the network
only has to learn the soft part. The search uses the probabilities to sample plausible
card distributions instead of uniformly random ones.

  python -m konter.rl.belief --policy checkpoints/best.pt --deals 80000 --out checkpoints/belief.pt
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

from ..cards import MATT, HIGH_KONTER, SMALL_KONTER
from ..engine import InfoState, PHASE_TRUMP
from .features import encode_state, encode_strategy_state, STATE_DIM, STRAT_STATE_DIM

HIST_DIM = 6 * 4 * 24 + 6 * 4 + 6 * 4     # cards per trick & relative seat, leader, winner
BELIEF_IN = STATE_DIM + STRAT_STATE_DIM + HIST_DIM
NEG = -1e4


# ------------------------------------------------------------------ encoding
def eligibility(info: InfoState) -> tuple[np.ndarray, np.ndarray]:
    """hidden[24]: card is held by one of the other three players.
    mask[24, 3]: relative seat 1..3 may hold the card (voids, hand sizes, called queens)."""
    me = info.seat
    ctx = info.ctx
    hidden = np.zeros(24, dtype=bool)
    mask = np.zeros((24, 3), dtype=bool)
    left = [6 - len(info.played_by[(me + r) % 4]) for r in (1, 2, 3)]
    forced = {}
    if info.matt_caller is not None and info.matt_caller != me:
        forced[MATT] = (info.matt_caller - me) % 4
    if info.konter_caller is not None and info.konter_caller != me:
        forced[HIGH_KONTER] = forced[SMALL_KONTER] = (info.konter_caller - me) % 4
    for c in info.unseen():
        hidden[c] = True
        if c in forced:
            mask[c, forced[c] - 1] = True
            continue
        for r in (1, 2, 3):
            s = (me + r) % 4
            if left[r - 1] > 0 and not info.voids[s][ctx.eff_suit[c]]:
                mask[c, r - 1] = True
    return hidden, mask


def encode_belief(info: InfoState) -> np.ndarray:
    me = info.seat
    h = np.zeros(HIST_DIM, dtype=np.float32)
    tricks = [(leader, plays, winner) for leader, plays, winner in info.history]
    if info.trick:
        tricks.append((info.leader, info.trick, None))
    lead_off = 6 * 4 * 24
    win_off = lead_off + 24
    for t, (leader, plays, winner) in enumerate(tricks[:6]):
        for s, c in plays:
            h[(t * 4 + (s - me) % 4) * 24 + c] = 1.0
        h[lead_off + t * 4 + (leader - me) % 4] = 1.0
        if winner is not None:
            h[win_off + t * 4 + (winner - me) % 4] = 1.0
    return np.concatenate([encode_state(info), encode_strategy_state(info), h])


# ------------------------------------------------------------------ network
class BeliefNet(nn.Module):
    def __init__(self, hidden: int = 512, layers: int = 3):
        super().__init__()
        dims = [BELIEF_IN] + [hidden] * layers
        mods = []
        for i in range(layers):
            mods += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        mods.append(nn.Linear(hidden, 24 * 3))
        self.net = nn.Sequential(*mods)
        self.hidden, self.layers = hidden, layers

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked log-probabilities, shape (N, 24, 3)."""
        logits = self.net(x).view(-1, 24, 3)
        logits = logits.masked_fill(~mask, NEG)
        return torch.log_softmax(logits, dim=-1)


def save_belief(path, model: BeliefNet, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "hidden": model.hidden,
                "layers": model.layers, **(extra or {})}, path)


def load_belief(path, device="cpu") -> BeliefNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = BeliefNet(ck.get("hidden", 512), ck.get("layers", 3))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


@torch.no_grad()
def card_probs(model: BeliefNet, info: InfoState, device: str = "cpu") -> np.ndarray:
    """probs[card, absolute seat] for the hidden cards (0 for all others)."""
    hidden, mask = eligibility(info)
    x = torch.from_numpy(encode_belief(info)).to(device)[None]
    m = torch.from_numpy(mask).to(device)[None]
    p = model(x, m).exp()[0].cpu().numpy()
    out = np.zeros((24, 4))
    for r in (1, 2, 3):
        out[:, (info.seat + r) % 4] = p[:, r - 1]
    out[~hidden] = 0.0
    return out


def baseline_probs(info: InfoState) -> np.ndarray:
    """Reference without soft clues: proportional to the remaining hand size among eligible seats."""
    hidden, mask = eligibility(info)
    left = np.array([6 - len(info.played_by[(info.seat + r) % 4]) for r in (1, 2, 3)], float)
    p = mask * left[None, :]
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
    return p


# ------------------------------------------------------------------ data generation
def _owner_rel(d, me: int) -> np.ndarray:
    """True owner (relative seat 1..3 -> class 0..2) of every card, -1 if not hidden."""
    y = np.full(24, -1, dtype=np.int8)
    for r in (1, 2, 3):
        for c in d.hands[(me + r) % 4]:
            y[c] = r - 1
    return y


def _gen_worker(job):
    policy_path, deal_ids = job
    torch.set_num_threads(1)
    from ..bots import HeuristicBot
    from ..engine import Deal
    from .features import encode
    from .model import load_checkpoint
    model, _ = load_checkpoint(policy_path, "cpu")
    heur = HeuristicBot()
    X, M, Y, L = [], [], [], []
    for i in deal_ids:
        rng = random.Random(104_729 * i + 7)
        d = Deal(rng.randrange(4), rng)
        # varied players, so the beliefs do not rely on one exact style of play
        style = rng.random()
        eps = 0.03 if style < 0.6 else 0.15
        heur_seats = {s for s in range(4) if style >= 0.85 and rng.random() < 0.5}
        while not d.done:
            seat = d.current
            info = d.info(seat)
            legal = info.legal
            if d.phase != PHASE_TRUMP:
                hidden, mask = eligibility(info)
                if hidden.any():
                    X.append(encode_belief(info).astype(np.float16))
                    M.append(mask)
                    Y.append(_owner_rel(d, seat))
                    L.append([len(d.hands[(seat + r) % 4]) for r in (1, 2, 3)])
            if len(legal) == 1:
                a = legal[0]
            elif seat in heur_seats:
                a = heur.act(info)
            elif rng.random() < eps:
                a = rng.choice(legal)
            else:
                with torch.no_grad():
                    q = model(torch.from_numpy(encode(info, legal))).numpy()
                a = legal[int(np.argmax(q))]
            d.step(a)
    return np.stack(X), np.stack(M), np.stack(Y), np.asarray(L, dtype=np.int8)


def generate(policy_path: str, n_deals: int, first_id: int = 0, workers: int = 14):
    import multiprocessing as mp
    ids = list(range(first_id, first_id + n_deals))
    chunk = max(1, len(ids) // (workers * 4))
    jobs = [(policy_path, ids[i:i + chunk]) for i in range(0, len(ids), chunk)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_gen_worker, jobs)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


# ------------------------------------------------------------------ training
def _nll(model, X, M, Y, idx):
    """Mean negative log-likelihood (nats) of the true owner over hidden cards."""
    logp = model(X[idx].float(), M[idx])
    y = Y[idx].long()
    hid = y >= 0
    picked = logp.gather(2, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return -(picked * hid).sum() / hid.sum()


def main():
    import argparse
    import multiprocessing as mp
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="checkpoints/best.pt", help="network that plays the data deals")
    ap.add_argument("--deals", type=int, default=80000)
    ap.add_argument("--val-deals", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--out", default="checkpoints/belief.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    X, M, Y, _ = generate(args.policy, args.deals, 0, args.workers)
    Xv, Mv, Yv, Lv = generate(args.policy, args.val_deals, 10_000_000, args.workers)
    print(f"data: {len(X)} train / {len(Xv)} val samples in {time.time() - t0:.0f}s", flush=True)

    # baseline (hand size + hard facts only) on the validation set
    Mv_t = torch.from_numpy(Mv)
    Yv_t = torch.from_numpy(Yv).long()
    hidv = Yv_t >= 0

    # reference = what the search did so far: allowed seats, weighted by remaining hand size
    w = Mv_t.float() * torch.from_numpy(Lv).float()[:, None, :]
    pb = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
    pt = pb.gather(2, Yv_t.clamp(min=0).unsqueeze(-1)).squeeze(-1).clamp(min=1e-6)
    base = float((-torch.log(pt) * hidv).sum() / hidv.sum())
    print(f"baseline NLL (allowed seats x hand size): {base:.4f} nats/card", flush=True)

    X, M, Y = (torch.from_numpy(a).to(device) for a in (X, M, Y))
    Xv, Mv, Yv = (torch.from_numpy(a).to(device) for a in (Xv, Mv, Yv))
    model = BeliefNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = len(Y) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps_per_epoch)
    best = 1e9
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Y), device=device)
        tot = 0.0
        for k in range(steps_per_epoch):
            idx = perm[k * args.batch:(k + 1) * args.batch]
            loss = _nll(model, X, M, Y, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            vl = np.mean([_nll(model, Xv, Mv, Yv, torch.arange(i, min(i + 8192, len(Yv)), device=device)).item()
                          for i in range(0, len(Yv), 8192)])
        print(f"epoch {ep + 1}: train NLL {tot / steps_per_epoch:.4f}, val NLL {vl:.4f} nats/card "
              f"({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best = vl
            save_belief(args.out, model, dict(val_nll=float(vl), policy=args.policy))
    print(f"saved {args.out} (val NLL {best:.4f})")


if __name__ == "__main__":
    main()
