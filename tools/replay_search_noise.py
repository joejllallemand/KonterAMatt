"""Replay of a deal where the "KI+" bot made a clearly bad move, to measure search noise.

Deal (from a screenshot of the phone version), trump = diamonds (Karo), dealer = Jeanny:
  Du (0): AS QS 10H 9S 9C JH      Tun (1):  KD 9D QC KS 10C JC
  Jeanny (2): JD KH 9H 10S KC AC  Lily (3): JS AD AH QH QD 10D
Trick 1: Lily JS, Du AS, Tun KD -> Jeanny (last to play) may play JD or 10S.
JD cannot win the trick (KD is higher), gives the opponents 1 point and wastes her only trump.

Findings (Dec 2026):
  * Not a rule bug: plain suit led -> follow suit OR trump, so JD is legal.
  * The Q-network alone always prefers 10S.
  * The determinized search picks JD in a noticeable share of runs, because the value gap
    (~0.1) is smaller than the sampling noise. With fewer worlds (phone: time-limited,
    ~30) it gets worse: JD in ~25-40% of runs at 30 worlds.
  * Proposed fix (not yet done): in search_action (konter/rl/search.py) and SearchBot.act
    (phone engine.js), give the network's preferred move a small bonus so it only gets
    overridden when the search's advantage is clearly larger than its noise. Tune the bonus
    and verify with konter.rl.eval_bots over many deals (seats swapped).

Run from the project folder:  python tools/replay_search_noise.py
"""
import collections
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from konter.cards import parse_cards, card_name, DIAMONDS  # noqa: E402
from konter.engine import Deal, CALL_OFFSET, TRUMP_OFFSET, PHASE_CALL  # noqa: E402
from konter.bots.dmc_bot import DMCBot, SearchBot  # noqa: E402
from konter.rl.search import search_values  # noqa: E402

CK = os.path.join(ROOT, "checkpoints")
HANDS = {0: "AS QS 10H 9S 9C JH", 1: "KD 9D QC KS 10C JC",
         2: "JD KH 9H 10S KC AC", 3: "JS AD AH QH QD 10D"}
hands = [parse_cards(HANDS[s]) for s in range(4)]


def setup(lily_call: int, du_call: int, scores=(9, 6)) -> Deal:
    """State right before Jeanny's card in trick 1 (calls unknown from the screenshot)."""
    d = Deal(dealer=2, hands=hands)
    d.match_scores = scores
    d.step(TRUMP_OFFSET + DIAMONDS)
    for c in ("JS", "AS", "KD"):
        if d.phase == PHASE_CALL:
            d.step(CALL_OFFSET + (lily_call if d.current == 3 else du_call if d.current == 0 else 0))
        d.step(parse_cards(c)[0])
    return d


BONUSES = (0.0, 0.1, 0.2, 0.3)   # head start for the network's move (search.PRIOR_BONUS)


def main(runs: int = 100) -> None:
    import torch
    torch.set_num_threads(1)
    dmc = DMCBot(os.path.join(CK, "best.pt"))
    sb = SearchBot(os.path.join(CK, "best.pt"), worlds=100,
                   belief_path=os.path.join(CK, "belief.pt"))
    print(f"Share of the bad card J♦ ({runs} runs per cell), per head-start bonus for the network's move")
    for lily_call in (0, 2):          # 0 = no call, 2 = Konter
        for du_call in (0, 1):        # 0 = no call, 1 = Matt
            info = setup(lily_call, du_call).info(2)
            q = dmc.q_values(info)
            net_card = info.legal[int(np.argmax(q))]
            print(f"Lily call={lily_call} Du call={du_call} "
                  f"legal={[card_name(c) for c in info.legal]} network Q={np.round(q, 3)} "
                  f"-> network plays {card_name(net_card)}", flush=True)
            for n in (15, 30, 60, 100):
                cnt = {b: collections.Counter() for b in BONUSES}
                for i in range(runs):
                    # same sampled worlds for every bonus, so the columns are directly comparable
                    legal, v, _ = search_values(sb.model, info, n, random.Random(i), belief=sb.belief)
                    for b in BONUSES:
                        vb = v.copy()
                        vb[legal.index(net_card)] += b
                        cnt[b][card_name(legal[int(np.argmax(vb))])] += 1
                jd = card_name(parse_cards("JD")[0])
                cells = "  ".join(f"bonus {b}: J♦ {cnt[b][jd]:3d}/{runs}" for b in BONUSES)
                print(f"   worlds={n:3d}:  {cells}", flush=True)


if __name__ == "__main__":
    main()
