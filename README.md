# Konter a Matt

Luxembourgish trick-taking card game (4 players, 2 vs 2) with a browser GUI and self-learning bots.

## Quick start

```powershell
py -m venv .venv                                    # one-time setup
.venv\Scripts\pip install -r requirements.txt
.\play.bat                      # starts the server and opens http://127.0.0.1:8000
.venv\Scripts\python -m konter.play_cli    # text-mode game (rule checking)
```

In **Nei Partie** choose the bot for your partner and for the opponents:
`KI+ (rechent viraus)` (learned network + search, strongest, default), `KI (best)` / `KI (latest)`
(learned network only), `Regelen` (rule-based), `Zoufall` (random).
Card faces: **Klassesch** (public-domain "Vector Playing Cards" by Byron Knoll, see `static/cards/SOURCE.txt`)
or **Einfach** (drawn in code), switchable in the header.
The bots get random Luxembourgish names each game. With **Selwer zielen** (count yourself, on by default)
only the last trick is visible and the running point tally plus the played-card history ("Verlaf") stay hidden
until the deal ends. After each deal, **Stéch kucken** shows all 6 tricks (who led, who won, points).

## Project layout

| Path | What |
|---|---|
| `konter/cards.py` | cards, points, trump orders (clubs has the extra trump queen) |
| `konter/engine.py` | rules: dealing, trump choice, calls, follow rules, scoring, match |
| `konter/bots/` | `HeuristicBot` (rules of thumb), `RandomBot`, `DMCBot` (learned), `SearchBot` (learned + search) |
| `konter/rl/` | feature encoding, Q-network, batched self-play, training, search, evaluation |
| `konter/server/` | FastAPI server + static web client (SVG cards, Luxembourgish texts in `static/i18n.js`) |
| `tests/` | rule and RL tests (`.venv\Scripts\python -m pytest`) |

## Rules as implemented

* 24 cards (9, 10, J/Bauer, Q/Damm, K/Kinnek, A/As); A=4, K=3, Q=2, J=1 → 40 points.
* Q♠ (Matt), Q♥ (héije Konter), Q♦ (klenge Konter) are always trumps and never count as their suit.
* Trump order: trump A, Q♠, Q♥, Q♦, trump K, (trump Q if clubs), trump J, 10, 9.
* Trump led → must play trump if you have one. Plain suit led → follow suit **or** trump; otherwise anything. No obligation to beat.
* Dealer gives 3 cards each, the player left of the dealer picks trump (must pick), then 3 more cards. Trump chooser leads trick 1 and deals the next deal.
* Calls only in trick 1, on your turn before playing: Matt (holding Q♠), Konter (holding Q♥+Q♦), or both.
* Deal: 21+ points wins. Winner's score −1, +1 each for Matt called, Konter called, all 6 tricks. If the trump team lost, it gets +the same amount. 20:20 → trump team +1 only.
* Teams start at 9; the first team at 0 or below wins.
* Bots never call when their own team has 1 point left, and call everything when the opponents have 1 point left.

## Training the bots

Deep Monte-Carlo self-play (like DouZero): a network estimates Q(state, action) – the expected final
deal reward for the acting player's team – and is trained on the actual outcomes of self-played deals.
Reward per deal = own score reduction + opponent score increase (+ a small bonus for the card-point difference).

```powershell
.venv\Scripts\python -m konter.rl.train --minutes 120                    # new run -> checkpoints/
.venv\Scripts\python -m konter.rl.train --minutes 60 --resume checkpoints\latest.pt
.venv\Scripts\python -m konter.rl.evaluate --a checkpoints\best.pt --b heuristic --deals 20000
```

`checkpoints/log.csv` records loss and evaluation against the rule-based bot (average match points
won per deal, deal win rate). `best.pt` is the checkpoint with the best evaluation so far.

### Strategy features

Besides the raw information (own hand, every card played by whom, known voids, trick, points), the
network gets pre-computed strategy features: points each team still needs to reach 21, whether the
current trick decides the deal for either team, remaining / higher trumps outside, unseen cards per suit,
and per card: would my team win the trick, how many unseen cards can still beat it, does it secure 21.
Older checkpoints are loaded with zero weights for newer features.

### Search ("KI+")

Before every card or call, `SearchBot` samples possible distributions of the hidden cards that are
consistent with everything seen (hand sizes, voids, cards a caller must hold), plays every legal move
to the end of the deal with the network in each of them, and picks the move with the best average.
`SEARCH_WORLDS` in `konter/server/app.py` sets the number of sampled distributions (default 100).
The network's own favourite gets a head start of `PRIOR_BONUS` (0.2, in `konter/rl/search.py`): the search
only overrides it when its advantage is larger than that. Otherwise sampling noise lets the search pick
clearly bad moves in close spots (see `tools/replay_search_noise.py`). Compare bonus values with e.g.
`--a search:checkpoints\best.pt:100~0.2@checkpoints\belief.pt --b search:checkpoints\best.pt:100~0@checkpoints\belief.pt`.

### Belief network (who holds which card?)

```powershell
.venv\Scripts\python -m konter.rl.belief --policy checkpoints\best.pt --deals 150000 --out checkpoints\belief.pt
```

A second network estimates, for every hidden card, how likely each other player holds it, judged
from the whole trick history (who led, who played what, who did not take a trick he could have).
Hard facts (voids, hand sizes, called queens) are a mask; the network learns the soft clues.
If `checkpoints/belief.pt` exists, "KI+" draws its card distributions according to these
probabilities (25% of them stay purely random as a safety net). Measured gain of the search:
+0.04 match points per deal.

### Learning from the search (expert iteration)

```powershell
.venv\Scripts\python -m konter.rl.distill --init checkpoints\best.pt --hours 5 --out distill
```

Each generation the search plays deals and rates every legal move; the network is trained to predict
these ratings (plus ordinary self-play outcomes). `distill/log.txt` lists every generation's result
against the previous generation and against the start network.

### Comparing bots

```powershell
.venv\Scripts\python -m konter.rl.eval_bots --a search:checkpoints\best.pt --b dmc:checkpoints\best.pt --deals 2000
```

Bot specs: `heuristic`, `random`, `dmc:<checkpoint>`, `search:<checkpoint>[:worlds][~bonus][@<belief checkpoint>]`. Every deal is
played twice with the same cards and swapped seats, so card luck cancels out.
