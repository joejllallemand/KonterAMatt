"""Summarise a decision log of konter.rl.eval_bots (--decision-log).

For every search decision the log holds what each variant would have picked: the first W of
the sampled worlds (W = 15, 30, 60, 100 up to the bot's own count) x head-start bonus
(0, ties->net, 0.1, 0.2, 0.3). This prints, per bot:
  * how often each variant plays a different move than the plain search with the same world
    count, where exact ties go to the network ("ties->net", bonus 1e-9) - so choosing between
    equally good moves does not count (= how often the bonus really changes something),
  * how often each variant differs from the full world count with the same bonus
    (= what fewer worlds, e.g. a slow phone, change),
  * how often each variant overrides the network's own favourite.
Only decisions with a real choice count (the search is not called otherwise).

  python tools/decision_stats.py validation/strength_b0.2_w30.decisions.jsonl
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from konter.rl.search import LOG_BONUSES as BONUSES  # noqa: E402
LABEL = {0.0: "0", 1e-9: "ties->net"}


def parse(rec: str):
    phase, trick, n, net, act, ws, digits = rec.split(":")
    ws = [int(w) for w in ws.split(",")]
    picks = {}
    for i, w in enumerate(ws):
        for j, b in enumerate(BONUSES):
            picks[(w, b)] = int(digits[i * len(BONUSES) + j])
    return dict(phase=phase, trick=int(trick), n=int(n), net=int(net), act=int(act),
                full=ws[-1], picks=picks)


def summarise(name: str, recs: list[str]) -> None:
    ds = [parse(r) for r in recs]
    if not ds:
        return
    full = collections.Counter(d["full"] for d in ds).most_common(1)[0][0]
    ds = [d for d in ds if d["full"] == full]      # rare searches with fewer valid worlds left out
    ws = sorted({w for d in ds for (w, _) in d["picks"]})
    n = len(ds)
    phases = collections.Counter(d["phase"] for d in ds)
    print(f"\n=== bot {name}: {n} search decisions ({dict(phases)}), {full} worlds")

    def table(title, ref):
        print(f"  {title}")
        print("    worlds " + "".join(f"{'bonus ' + LABEL.get(b, str(b)):>17}" for b in BONUSES))
        for w in ws:
            cells = []
            for b in BONUSES:
                diff = sum(d["picks"][(w, b)] != ref(d, w, b) for d in ds)
                cells.append(f"{100 * diff / n:16.2f}%")
            print(f"    {w:6d} " + "".join(cells))

    table("differs from the same worlds, plain search with ties to the network "
          "(what the bonus really changes):",
          lambda d, w, b: d["picks"][(w, 1e-9)])
    table(f"differs from {full} worlds with the same bonus (what fewer worlds change):",
          lambda d, w, b: d["picks"][(full, b)])
    table("overrides the network's own favourite:",
          lambda d, w, b: d["net"])


def main(path: str) -> None:
    logs = {"a": [], "b": []}
    deals = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:      # line cut off when the run was stopped
                continue
            deals += len(rec["ids"])
            for k in logs:
                logs[k].extend(rec.get(k) or [])
    print(f"{path}: {deals} duplicate deals")
    for k in logs:
        summarise(k.upper(), logs[k])


if __name__ == "__main__":
    main(sys.argv[1])
