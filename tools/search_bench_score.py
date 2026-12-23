"""Score search variants on the decision benchmark (tools/search_benchmark.py).

For every decision a variant sees the first 100 worlds; the other 400 worlds give the "true" value of
each move. Reported per variant:
  loss    average true value lost per decision vs the truly best move (match points; lower = better)
  vs full loss minus the loss of the full 100-world search: the strength cost of the variant
  work    rollout time compared with the full search (weighted by tricks left to play)
  same    share of decisions where it picks the same move as the full search
  python -m tools.search_bench_score --data data/searchbench
"""
import argparse
import numpy as np
from konter.rl.search import PRIOR_BONUS, early_stop_worlds, prune_pick
from tools.search_benchmark import load

S = 100   # worlds a variant may use


def full(m, net):
    v = m[:S].mean(0); v[net] += PRIOR_BONUS
    return int(v.argmax()), S * m.shape[1]


def network(m, net):
    return net, 0


def fixed(w):
    def f(m, net):
        v = m[:w].mean(0); v[net] += PRIOR_BONUS
        return int(v.argmax()), w * m.shape[1]
    return f


def early(z):
    def f(m, net):
        u = early_stop_worlds(m[:S], net, PRIOR_BONUS, z)
        v = m[:u].mean(0); v[net] += PRIOR_BONUS
        return int(v.argmax()), u * m.shape[1]
    return f


def prune(z):
    return lambda m, net: prune_pick(m[:S], net, PRIOR_BONUS, z)


def trick1(first, rest):
    """`first` for decisions in the first trick, `rest` for the others."""
    return lambda m, net, trick: (first if trick == 0 else rest)(m, net)


VARIANTS = {
    "full search (100 worlds)": full,
    "network alone": network,
    "fixed 30 worlds": fixed(30),
    "fixed 50 worlds": fixed(50),
    **{f"early stop z {z}": early(z) for z in (1.5, 2, 2.5, 3)},
    **{f"prune z {z}": prune(z) for z in (1.5, 2, 2.5, 3)},
    "trick 1: network alone": trick1(network, full),
    "trick 1: 20 worlds": trick1(fixed(20), full),
    "trick 1: 40 worlds": trick1(fixed(40), full),
    "trick 1: prune z 2": trick1(prune(2), full),
    "prune z 2 + trick 1 network": trick1(network, prune(2)),
    "prune z 2.5 + trick 1 network": trick1(network, prune(2.5)),
    "prune z 2 + early stop z 2": lambda m, n: _prune_early(m, n, 2, 2),
}


def _prune_early(m, net, zp, ze):
    # pruning already ends when one move is left; with early stop it also ends when the leader is clear
    u = early_stop_worlds(m[:S], net, PRIOR_BONUS, ze)
    return prune_pick(m[:u], net, PRIOR_BONUS, zp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/searchbench")
    a = ap.parse_args()
    recs = load(a.data)
    truth = [r["matrix"][S:].mean(0) for r in recs]
    cost = [6 - r["trick"] for r in recs]
    full_work = sum(c * S * r["matrix"].shape[1] for c, r in zip(cost, recs))
    full_pick = [full(r["matrix"], r["net"])[0] for r in recs]
    deals = len({r["deal"] for r in recs})
    print(f"{len(recs)} decisions from {deals} deals; loss in match points per decision "
          f"(x{len(recs) / deals / 2:.1f} decisions per deal for one team)")
    print(f"{'variant':32s} {'loss':>7s} {'vs full':>8s} {'+-':>6s} {'per deal':>9s} {'work':>6s} {'same':>7s}")
    base = None
    for name, f in VARIANTS.items():
        loss, work, same = [], 0, 0
        for r, t, c, fp in zip(recs, truth, cost, full_pick):
            m, net = r["matrix"], r["net"]
            p, w = f(m, net, r["trick"]) if f.__code__.co_argcount == 3 else f(m, net)
            loss.append(t.max() - t[p]); work += c * w; same += p == fp
        loss = np.array(loss)
        if base is None:
            base = loss
        d = loss - base
        print(f"{name:32s} {loss.mean():7.4f} {d.mean():8.4f} {d.std() / np.sqrt(len(d)):6.4f} "
              f"{d.mean() * len(recs) / deals / 2:9.4f} {work / full_work:6.1%} {same / len(recs):7.2%}")


if __name__ == "__main__":
    main()
