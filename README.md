# Konter a Matt

Luxembourgish trick-taking card game (4 players, 2 vs 2) with a browser GUI and self-learning bots.

## Quick start

```powershell
py -m venv .venv                                    # one-time setup
.venv\Scripts\pip install -r requirements.txt
.\play.bat                      # starts the server and opens http://127.0.0.1:8000
.venv\Scripts\python -m konter.play_cli    # text-mode game (rule checking)
```

In **Nei Partie** choose the difficulty of your partner and of the opponents:

| Level | What plays | Files |
|---|---|---|
| **Expert** | newest network (Dec 2026 expert iteration) + search | `checkpoints/expert.pt`, `belief_expert.pt` |
| **Medium** (default) | previous network + search | `checkpoints/best.pt`, `belief.pt` |
| **Einfach** | previous network alone, no search | `checkpoints/best.pt` |

Expert and Medium think equally long. Against Medium, Expert wins +0.085 match points per deal;
as networks without search the new one is +0.166 per deal stronger. The rule-based bot is only used
when no network can be loaded. A wider 4x1024 network (`checkpoints/expert_wide.pt`) is kept for later
but not offered: it is ~3.6x slower per move.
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
| `konter/rl/` | feature encoding (`fastfeat.py`), Q-network, self-play, training, search, belief network, expert iteration (`gen_search.py`, `dist_train.py`), evaluation |
| `web/` | browser version (no server, phone-friendly), published to GitHub Pages |
| `docs/` | how the networks work and are trained; results of the Dec 2026 training run |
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
won per deal, deal win rate). The learning rate decays (cosine, `--lr-end`) over the time budget: at a
constant rate the end of a run is noisy, and that noise cost ~0.1 match points per deal. The "best"
checkpoint picked by the evaluation against the rule bot is mostly luck; compare candidates with duplicate
deals instead (see *Comparing bots*).

This was the first stage. The current networks come from expert iteration on top of it (below).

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
clearly bad moves in close spots (see `tools/replay_search_noise.py`). Validated in Dec 2026 on 20,000
duplicate deals each: at 30 worlds (slow phone) bonus 0.1 / 0.2 / 0.3 gain +0.05 / +0.08 / +0.06 match points
per deal over no bonus; at 100 worlds 0.2 changes nothing (-0.007 +- 0.008). Compare bonus values with e.g.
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

This older version (small rounds, plain loss) is superseded by the two scripts below. The search is much
stronger than the network alone, so the search labels positions and the network learns to predict its
judgement. One round:

```powershell
# search data: every legal move of every decision rated by the search (GPU in every worker, resumable)
.venv\Scripts\python -m konter.rl.gen_search --net checkpoints\expert.pt --belief checkpoints\belief_expert.pt --deals 60000 --first-id 3000000 --out data\gen4
# training: value error + 30x error on the differences between moves + self-play anchor; best held-out snapshot kept
.venv\Scripts\python -m konter.rl.dist_train --data data\gen1,data\gen2,data\gen3,data\gen4 --init checkpoints\expert.pt --epochs 6 --out runs\next
# belief network for the new network
.venv\Scripts\python -m konter.rl.belief --policy runs\next\ema.pt --deals 150000 --out runs\belief_next.pt
```

Three rounds of 60,000 deals made the Expert network. Details on the network, the losses and the data:
[docs/NETWORK_AND_TRAINING.md](docs/NETWORK_AND_TRAINING.md); every result of that run:
[docs/EXPERIMENTS_2026-12.md](docs/EXPERIMENTS_2026-12.md).

Feature encoding uses `konter/rl/fastfeat.py`: card sets as bitmasks, bit-identical to the original
(`features.encode_reference`, checked by `tests/test_fastfeat.py`), which makes the search ~1.6x faster on the GPU.

### Web version

```powershell
.venv\Scripts\python web\export_nets.py           # checkpoints -> web/*.json (fp16)
.venv\Scripts\python -m http.server -d web 8010     # then open http://localhost:8010
```

Pushing changes in `web/` to `main` publishes them on GitHub Pages. The Expert files are only downloaded
when a game uses Expert.

### Comparing bots

```powershell
.venv\Scripts\python -m konter.rl.eval_bots --a search:checkpoints\best.pt --b dmc:checkpoints\best.pt --deals 2000
```

**With an NVIDIA GPU use `eval_gpu` instead**: same bots, deals and `--save` files, ~10x faster for searching
bots (12,000 deals in ~10 minutes on an RTX 4080 instead of ~90) and it leaves the processor free.

```powershell
.venv\Scripts\python -m konter.rl.eval_gpu --a "search:checkpoints/expert.pt:100~0.2!2@checkpoints/belief_expert.pt" --b "search:checkpoints/expert.pt:100~0.2@checkpoints/belief_expert.pt" --deals 12000 --games 2048 --max-sims 200000 --save runs\x.jsonl
```

It plays thousands of games side by side and runs rules, input encoding, card sampling and play-outs as
tensors (`gpu_engine.py`, `gpu_search.py`); details and validation in [docs/GPU_EVALUATION.md](docs/GPU_EVALUATION.md).

Bot specs: `heuristic`, `random`, `dmc:<checkpoint>`, `search:<checkpoint>[:worlds][~bonus][!early z][#t1=0,calls=search,prune=<z>][@<belief checkpoint>]`
(`!` and `#` = cheaper search variants, see [docs/SEARCH_SPEED.md](docs/SEARCH_SPEED.md)). Every deal is
played twice with the same cards and swapped seats, so card luck cancels out. One standard error is ~0.007 per deal
with 20,000 deals (networks alone) and ~0.009 with 12,000 deals (with search); trust differences above two of them.
