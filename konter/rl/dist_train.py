"""Expert-iteration training on search data made by konter.rl.gen_search.

  python -m konter.rl.dist_train --data data/gen1,data/gen2,data/gen3 --init checkpoints/best.pt       --loss adv --adv-weight 30 --epochs 6 --out runs/new

Each decision stores the search value of every legal move. Loss: MSE over all moves
(+ optional extra weight on the differences between moves of one decision = "adv"),
plus Monte-Carlo self-play rows (trump choice and calibration, as distill.py).
Cosine learning rate, running weight average (EMA). Validation on held-out games.
"""
import argparse, copy, ctypes, glob, math, os, pickle, random, sys, time

import numpy as np
import torch


from .model import load_checkpoint, save_checkpoint, QNet
from .selfplay import run_deals, NET

args = None


def widen(m, H2):
    """Function-preserving widening: new units get small random inputs and zero outputs."""
    import torch.nn as nn
    lin = [l for l in m.net if isinstance(l, nn.Linear)]
    w = QNet(H2, len(lin) - 1)
    wl = [l for l in w.net if isinstance(l, nn.Linear)]
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for k, (a, b) in enumerate(zip(lin, wl)):
            o, i = a.weight.shape
            b.weight.zero_(); b.bias.zero_()
            if k < len(lin) - 1:     # new output units: small random incoming weights
                b.weight[o:, :] = torch.randn(b.weight.shape[0] - o, b.weight.shape[1], generator=g) * 0.01
            b.weight[:o, :i] = a.weight.cpu()
            b.bias[:o] = a.bias.cpu()
            if k > 0:                # columns from new units of the layer below stay zero
                b.weight[:o, i:] = 0.0
    return w


def load(dirs):
    Xs, Ys, starts, lens, gids = [], [], [], [], []
    off = 0
    for dd in dirs:
        for p in sorted(glob.glob(os.path.join(dd, "part_*.npz"))):
            if ".tmp." in p:
                continue
            z = np.load(p)
            meta = pickle.load(open(p[:-4] + ".pkl", "rb"))
            X, Y, D = z["X"], z["Y"], z["D"]
            cnt = np.bincount(D, minlength=len(meta["decisions"]))
            st = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            Xs.append(X); Ys.append(Y)
            starts.append(st + off); lens.append(cnt)
            gids.append(np.array([g for g, _, _ in meta["decisions"]]))
            off += len(Y)
    return (np.concatenate(Xs), np.concatenate(Ys), np.concatenate(starts), np.concatenate(lens),
            np.concatenate(gids))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="comma-separated data dirs")
    ap.add_argument("--init", required=True)
    ap.add_argument("--loss", default="adv", choices=["mse", "adv"])
    ap.add_argument("--adv-weight", type=float, default=30.0)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-dec", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=1e-5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--mc-deals", type=int, default=32768)
    ap.add_argument("--mc-batch", type=int, default=512)
    ap.add_argument("--select", default="adv", choices=["adv", "mse", "none"], help="keep the EMA snapshot with the best validation value")
    ap.add_argument("--mc-weight", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=0, help="0 = keep the init network's size; >0 = fresh wider net")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--widen", type=int, default=0, help=">0: widen the init network to this many units per layer, same function")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    global args
    args = parse_args()
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(m):
        m = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0 = time.time()
    X, Y, st, ln, gid = load(args.data.split(","))
    dev = "cuda"
    log(f"data: {len(Y)} rows, {len(st)} decisions, input {X.shape[1]} ({time.time() - t0:.0f}s) args={vars(args)}")
    K = int(ln.max())
    idx = st[:, None] + np.arange(K)[None, :]
    idx[np.arange(K)[None, :] >= ln[:, None]] = -1
    val = (gid % 20) == 0
    Xg = torch.from_numpy(X).to(dev); Yg = torch.from_numpy(Y).to(dev)
    I_tr = torch.from_numpy(idx[~val]).to(dev); I_va = torch.from_numpy(idx[val]).to(dev)
    del X
    if args.hidden:
        model = QNet(args.hidden, args.layers).to(dev)
    else:
        model, _ = load_checkpoint(args.init, dev)
    if args.widen:
        model = widen(model, args.widen).to(dev)
    init_model, _ = load_checkpoint(args.init, dev)
    mc = run_deals(args.mc_deals, init_model, lambda i, r: (r.randrange(4), [NET] * 4), eps=0.03,
                   device=dev, rng=random.Random(args.seed + 1), collect=True, shaping=0.1, parallel=1024)
    Xm = torch.from_numpy(mc.X).to(dev); Ym = torch.from_numpy(mc.y).to(dev)
    log(f"mc rows {len(Ym)} ({time.time() - t0:.0f}s)")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    B = args.batch_dec
    steps = int(args.epochs * len(I_tr) / B)

    def batch_loss(net, I):
        mask = I >= 0
        rows = I[mask]
        pred = net(Xg[rows].float())
        y = Yg[rows]
        mse = ((pred - y) ** 2).mean()
        P = torch.zeros(I.shape, device=dev); T = torch.zeros(I.shape, device=dev)
        P[mask] = pred; T[mask] = y
        cnt = mask.sum(1, keepdim=True).clamp(min=1)
        A = (P - P.sum(1, keepdim=True) / cnt) - (T - T.sum(1, keepdim=True) / cnt)
        adv = (A[mask] ** 2).mean()
        Pm = P.masked_fill(~mask, -1e9); Tm = T.masked_fill(~mask, -1e9)
        agree = (Pm.argmax(1) == Tm.argmax(1)).float().mean()
        return mse, adv, agree

    @torch.no_grad()
    def validate(net):
        tot = np.zeros(3); n = 0
        for k in range(0, len(I_va), 8192):
            I = I_va[k:k + 8192]
            m, a, g = batch_loss(net, I)
            tot += np.array([m.item(), a.item(), g.item()]) * len(I); n += len(I)
        return tot / n

    v = validate(init_model)
    best_key = {"adv": v[1], "mse": v[0], "none": 0.0}[args.select]
    best_step, best_state = 0, {k: t.detach().clone() for k, t in ema.state_dict().items()}
    log(f"init on val: mse {v[0]:.4f} adv {v[1]:.4f} agree-with-search {v[2]:.3f} | {steps} steps planned")
    for step in range(1, steps + 1):
        frac = step / steps
        lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        I = I_tr[torch.randint(0, len(I_tr), (B,), device=dev)]
        mse, adv, _ = batch_loss(model, I)
        loss = mse + (args.adv_weight * adv if args.loss == "adv" else 0.0)
        j = torch.randint(0, len(Ym), (args.mc_batch,), device=dev)
        loss = loss + args.mc_weight * ((model(Xm[j]) - Ym[j]) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
        if step % max(1, steps // 24) == 0 or step == steps:
            v = validate(ema)
            key = {"adv": v[1], "mse": v[0], "none": -step}[args.select]
            mark = ""
            if key < best_key:
                best_key, best_step = key, step
                best_state = {k: t.detach().clone() for k, t in ema.state_dict().items()}
                mark = " *"
            log(f"step {step}/{steps} lr {lr:.1e} | val (EMA): mse {v[0]:.4f} adv {v[1]:.4f} agree {v[2]:.3f}{mark}")
    save_checkpoint(os.path.join(args.out, "raw.pt"), model, dict(steps=steps))
    save_checkpoint(os.path.join(args.out, "ema_last.pt"), ema, dict(steps=steps, ema=args.ema))
    ema.load_state_dict(best_state)
    save_checkpoint(os.path.join(args.out, "ema.pt"), ema, dict(steps=best_step, ema=args.ema, select=args.select))
    log(f"best EMA snapshot by val {args.select}: step {best_step}")
    log(f"saved ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
