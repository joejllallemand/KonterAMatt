"""Minimal text-mode game (for checking the rules quickly):  python -m konter.play_cli"""
from __future__ import annotations

import random

from .bots import HeuristicBot
from .cards import card_name, sort_hand, SUIT_SYMBOLS
from .engine import Match, PHASE_TRUMP, PHASE_CALL, TRUMP_OFFSET, CALL_OFFSET

NAMES = ["Du", "Pol", "Lis", "Fränz"]
CALLS = ["näischt", "Matt", "Konter", "Konter a Matt"]


def ask(prompt: str, options: list[tuple[str, int]]) -> int:
    for i, (label, _) in enumerate(options):
        print(f"  [{i}] {label}")
    while True:
        s = input(prompt).strip()
        if s.isdigit() and int(s) < len(options):
            return options[int(s)][1]


def main():
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    m = Match(random.Random(), record=True)
    bots = {1: HeuristicBot(), 2: HeuristicBot(), 3: HeuristicBot()}
    while not m.finished:
        d = m.new_deal()
        pos = 0
        print(f"\n=== Spill – {NAMES[d.dealer]} gëtt. Stand: Mir {m.scores[0]} – Si {m.scores[1]} ===")
        while not d.done:
            if d.current == 0:
                hand = sort_hand(d.hands[0], d.trump)
                print("\nDeng Kaarten:", " ".join(card_name(c) for c in hand))
                if d.phase == PHASE_TRUMP:
                    a = ask("Tromp? ", [(SUIT_SYMBOLS[s], TRUMP_OFFSET + s) for s in range(4)])
                elif d.phase == PHASE_CALL:
                    a = ask("Ruffen? ", [(CALLS[x - CALL_OFFSET], x) for x in d.legal_actions()])
                else:
                    if d.trick:
                        print("Um Dësch:", ", ".join(f"{NAMES[s]} {card_name(c)}" for s, c in d.trick))
                    legal = d.legal_actions()
                    a = ask("Kaart? ", [(card_name(c), c) for c in sort_hand(legal, d.trump)])
            else:
                a = bots[d.current].act(d.info(d.current))
            d.step(a)
            for ev in d.log[pos:]:
                t = ev["type"]
                if t == "trump":
                    print(f"{NAMES[ev['seat']]} mécht Tromp: {SUIT_SYMBOLS[ev['suit']]}")
                elif t == "call" and ev["call"]:
                    print(f"{NAMES[ev['seat']]} rifft {CALLS[ev['call']]}!")
                elif t == "play" and ev["seat"] != 0:
                    print(f"  {NAMES[ev['seat']]}: {card_name(ev['card'])}")
                elif t == "trick":
                    print(f"-> {NAMES[ev['winner']]} kritt de Stéch ({ev['points']} Punkten)")
            pos = len(d.log)
        r = m.finish_deal()
        print(f"\nPunkten: Mir {r.team_points[0]} – Si {r.team_points[1]};  "
              f"Stand: Mir {m.scores[0]} – Si {m.scores[1]}")
    print("\nPartie gewonnen!" if m.winner == 0 else "\nPartie verluer!")


if __name__ == "__main__":
    main()
