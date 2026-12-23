import glob, pickle, numpy as np
from konter.rl.search import early_stop_worlds
recs = [r for f in sorted(glob.glob("experiments/earlystop/m*.pkl")) for r in pickle.load(open(f, "rb"))]
def pick(m, net, w):
    v = m[:w].mean(0); v[net] += 0.2; return int(v.argmax())
full_rows = sum(m.shape[0] * m.shape[1] for _, _, _, m in recs)
print(f"{len(recs)} decisions, avg legal {np.mean([m.shape[1] for *_, m in recs]):.2f}")
print("variant              worlds  work   same move as 100")
for wmin, step in ((12, 6), (18, 6), (24, 6)):
    for z in (1.0, 1.5, 2.0, 2.5, 3.0):
        rows = same = ws = 0
        for _, _, net, m in recs:
            w = early_stop_worlds(m, net, 0.2, z, wmin, step)
            ws += w; rows += w * m.shape[1]
            same += pick(m, net, w) == pick(m, net, m.shape[0])
        print(f"min {wmin:2d} z {z:.1f}        {ws/len(recs):5.1f}  {rows/full_rows:5.1%}  {same/len(recs):6.2%}")
for w in (30, 50):
    rows = sum(min(w, m.shape[0]) * m.shape[1] for *_, m in recs)
    same = np.mean([pick(m, n, w) == pick(m, n, m.shape[0]) for _, _, n, m in recs])
    print(f"fixed {w} worlds        {w:5d}  {rows/full_rows:5.1%}  {same:6.2%}")
