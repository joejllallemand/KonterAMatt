"""Where does a small search pay off? Gain over the network alone, per trick and number of worlds.

Uses the decision benchmark (tools/search_benchmark.py): the search sees the first 8..100 worlds, its
move is rated with worlds 101-500. Points per deal for one team, +- one standard error.
  python -m tools.search_bench_by_trick --data data/searchbench
"""
import argparse
from collections import defaultdict
import numpy as np
from konter.engine import PHASE_CALL
from konter.rl.search import PRIOR_BONUS
from tools.search_benchmark import load

SAMPLE = 100
WORLDS = (8, 16, 30, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/searchbench")
    ap.add_argument("--bonus", type=float, default=PRIOR_BONUS, help="head start of the network's move")
    a = ap.parse_args()
    recs = load(a.data)
    deals = len({r["deal"] for r in recs})
    gains = defaultdict(list)
    for r in recs:
        m, net = r["matrix"], r["net"]
        truth = m[SAMPLE:].mean(0)
        row = []
        for w in WORLDS:
            v = m[:w].mean(0)
            v[net] += a.bonus
            row.append(truth[int(v.argmax())] - truth[net])
        gains["calls" if r["phase"] == PHASE_CALL else f"trick {r['trick'] + 1}"].append(row)
        gains["whole deal"].append(row)
    print(f"{len(recs)} decisions from {deals} deals, head start {a.bonus}")
    print(f"{'':10s} {'decisions':>9s} " + " ".join(f"{w:>9d} worlds" for w in WORLDS))
    for k in sorted(gains):
        x = np.array(gains[k])
        f = len(x) / deals / 2
        print(f"{k:10s} {len(x):9d} " + " ".join(
            f"{g * f:+.4f}+-{s * f:.4f}" for g, s in zip(x.mean(0), x.std(0) / len(x) ** 0.5)))


if __name__ == "__main__":
    main()
