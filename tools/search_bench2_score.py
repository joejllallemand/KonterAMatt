"""Score search variants on benchmark v2 (tools/search_benchmark2.py): skipping the search when the
network is sure, shorter play-outs, and combinations with the early stop / first-trick rules.
Columns as in tools/search_bench_score.py. Work = estimated play-out time vs the full search
(a full play-out costs the tricks left; a shortened one the tricks it plays + ~1/4 for the
network's estimate at the end).
  python -m tools.search_bench2_score --data data/searchbench2
"""
import argparse, glob, os, pickle
import numpy as np
from konter.engine import PHASE_CALL
from konter.rl.search import PRIOR_BONUS, early_stop_worlds

S = 100


def load(folder):
    return [r for f in sorted(glob.glob(os.path.join(folder, "part_*.pkl"))) for r in pickle.load(open(f, "rb"))]


def pick_from(vals, net):
    v = vals.mean(0).copy(); v[net] += PRIOR_BONUS
    return int(v.argmax())


def full_cost(r):
    return (6 - r["trick"]) * r["matrix"].shape[1] * S


def variant_full(r):
    return pick_from(r["matrix"][:S], r["net"]), full_cost(r)


def variant_net(r):
    return r["net"], 0


def trunc(depth):
    def f(r):
        left = 6 - r["trick"]
        per = min(depth + 1, left) + (0.25 if depth + 1 < left else 0)
        return pick_from(r["trunc"][depth], r["net"]), per * r["matrix"].shape[1] * S
    return f


def early(z, base=None):
    def f(r):
        m = r["matrix"][:S] if base is None else r["trunc"][base]
        u = early_stop_worlds(m, r["net"], PRIOR_BONUS, z)
        p = pick_from(m[:u], r["net"])
        _, c = (variant_full(r) if base is None else trunc(base)(r))
        return p, c * u / S
    return f


def confident(gap, inner):
    """network pick without search when its favourite is ahead of the next move by more than `gap`"""
    def f(r):
        q = np.sort(r["q"])
        if len(q) > 1 and q[-1] - q[-2] > gap:
            return r["net"], 0
        return inner(r)
    return f


def t1cards(inner):
    """first-trick cards by the network, calls and later tricks by `inner`"""
    def f(r):
        if r["trick"] == 0 and r["phase"] != PHASE_CALL:
            return r["net"], 0
        return inner(r)
    return f


VARIANTS = {
    "full search (100 worlds)": variant_full,
    "network alone": variant_net,
    **{f"network sure (gap > {g})": confident(g, variant_full) for g in (0.1, 0.2, 0.3, 0.5, 1.0)},
    **{f"play-out {d + 1} trick(s) + network": trunc(d) for d in (0, 1, 2)},
    "early stop z 3": early(3),
    "t1 cards network + early 3": t1cards(early(3)),
    "t1 cards network + early 3 + sure 0.3": t1cards(confident(0.3, early(3))),
    "t1 cards network + early 3 + sure 0.5": t1cards(confident(0.5, early(3))),
    "play-out 3 tricks + early 3": early(3, base=2),
    "t1 cards network + play-out 3 + early 3": t1cards(early(3, base=2)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/searchbench2")
    a = ap.parse_args()
    recs = load(a.data)
    deals = len({r["deal"] for r in recs})
    truth = [r["matrix"][S:].mean(0) for r in recs]
    total = sum(full_cost(r) for r in recs)
    fp = [variant_full(r)[0] for r in recs]
    print(f"{len(recs)} decisions from {deals} deals; 'per deal' = match points per deal for one team")
    print(f"{'variant':42s} {'per deal':>9s} {'+-':>7s} {'work':>6s} {'same':>7s}")
    base = None
    for name, f in VARIANTS.items():
        loss, work, same = [], 0.0, 0
        for r, t, p0 in zip(recs, truth, fp):
            p, w = f(r)
            loss.append(t.max() - t[p]); work += w; same += p == p0
        loss = np.array(loss)
        base = loss if base is None else base
        d = loss - base
        k = len(recs) / deals / 2
        print(f"{name:42s} {d.mean() * k:9.4f} {d.std() / np.sqrt(len(d)) * k:7.4f} {work / total:6.1%} {same / len(recs):7.2%}")


if __name__ == "__main__":
    main()
