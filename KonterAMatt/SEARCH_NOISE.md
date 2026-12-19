# Search noise: "KI+" sometimes plays clearly bad cards

Hand-over notes (Dec 2026) so this can be picked up on the PC. Code: branch `claude/eloquent-wozniak-u4gw9r`.

## The observed error

Phone version, trump = Karo, trick 1: Lily leads J♠, Du A♠, Tun K♦ (trump), then **Jeanny plays J♦**
although she holds 10♠. J♦ cannot win (K♦ is higher), gives the opponents 1 point and wastes her only trump.

Full deal (all 24 cards, from the "All Stéch" screen), dealer = Jeanny:

| Seat | Hand |
|---|---|
| Du (0) | A♠ Q♠ 10♥ 9♠ 9♣ J♥ |
| Tun (1) | K♦ 9♦ Q♣ K♠ 10♣ J♣ |
| Jeanny (2) | J♦ K♥ 9♥ 10♠ K♣ A♣ |
| Lily (3) | J♠ A♦ A♥ Q♥ Q♦ 10♦ |

Calls are not visible in the screenshot, so all 4 combinations (Lily Konter yes/no, Du Matt yes/no) were tested.

## Diagnosis

* **Not a rule bug.** Plain suit led → follow suit *or* trump, so J♦ is legal.
* **The network is right**: the Q-network alone picks 10♠ in all 4 cases.
* **The search is noisy**: it averages random card distributions ("worlds"). J♦ is on average only
  ~0.1 worse than 10♠, but the spread per world is ~1.0–1.3, so with 100 worlds the uncertainty (~0.1–0.13)
  is as big as the real gap and the search overrides the network by chance.
* **PC and phone compute the same thing**: identical network values (3 decimals), identical belief
  probabilities, fp16 weights on the phone change nothing (mean gap PC −0.104 ± 0.027 vs phone −0.084 ± 0.029,
  Konter case, 2000 worlds).
* **Phone speed**: the phone limits the search by time (max 100 worlds, ~2.5 s). In the cloud test machine
  100 worlds at trick 1 took ~2.3 s, so a fast phone gets close to 100; a slower one fewer. Not measured on the real phone.

## Results without the fix (share of J♦, 100 replays per cell, PC/Python)

| Calls (Lily / Du) | 15 worlds | 30 | 60 | 100 |
|---|---|---|---|---|
| none / none | 25% | 23% | 12% | 9% |
| none / Matt | 17% | 8% | 2% | 0% |
| Konter / none | 42% | 39% | 26% | 19% |
| Konter / Matt | 46% | 46% | 39% | 40% |

Phone engine: same picture (e.g. Konter / Matt at 100 worlds: 61/150 = 41%; Konter / none at 100: 37/150 = 25%).

More worlds alone does not fix it: Konter / none needs ~400 worlds to get under 5% (≈4× thinking time:
fine on PC, ~10 s per move on the phone).

## The fix: head start for the network's move (`PRIOR_BONUS = 0.2`)

The network's favourite gets +0.2 (reward units) before the search may override it. No game rule, no extra time.

* PC: `konter/rl/search.py` (`PRIOR_BONUS`, `search_action(prior_bonus=...)`), `SearchBot(prior_bonus=...)`
  in `konter/bots/dmc_bot.py`, bot spec `search:<ckpt>[:worlds][~bonus][@<belief>]` in `konter/rl/eval_bots.py`.
* Phone: artifact "Konter a Matt", `engine.js`, `SearchBot` constructor `priorBonus = 0.2` (version 1797722290-b91f).
* Training (`distill.py`) uses `search_values` and is **not** affected.

Expected effect (bootstrap from 2000 worlds, Du no call):

| Bonus | none/none 30 w. | none/none 100 w. | Konter/none 30 w. | Konter/none 100 w. |
|---|---|---|---|---|
| 0 | 16% | 4% | 30% | 19% |
| 0.1 | 6% | 0% | 17% | 5% |
| 0.2 | 2% | 0% | 8% | 1% |
| 0.3 | 0% | 0% | 4% | 0% |

Measured with the fix at 30 worlds (60 replays each):

| Calls (Lily / Du) | PC before → after | Phone after |
|---|---|---|
| none / none | – | 2/60 (3%) |
| Konter / none | 21/60 → 3/60 | 10/60 (17%) |
| Konter / Matt | 28/60 → 17/60 | 13/60 (22%) |

Konter / Matt is the hardest case and is only partly fixed at 0.2; at 100 worlds it should be better. Tests: 25/25 pass.

## Possible downsides (why it must be measured)

1. Real but small search gains get blocked (search adds only ~+0.04 match points/deal overall).
2. Small blind spots of the network are no longer corrected.
3. Bonus too high → search effectively off (plain "KI", just slower); too low → no effect.
4. Bots become slightly more predictable.

## To do on the PC

1. Get the branch:
   ```powershell
   git fetch origin claude/eloquent-wozniak-u4gw9r
   git checkout claude/eloquent-wozniak-u4gw9r
   ```
2. Re-run the replay (a few minutes per call combination):
   ```powershell
   .venv\Scripts\python tools\replay_search_noise.py
   ```
3. **Strength test** (the important open point) – bonus 0.2 vs no bonus, same cards, seats swapped. Use many deals,
   differences of a few hundredths per deal need tens of thousands:
   ```powershell
   .venv\Scripts\python -m konter.rl.eval_bots --a search:checkpoints\best.pt:100~0.2@checkpoints\belief.pt --b search:checkpoints\best.pt:100~0@checkpoints\belief.pt --deals 20000
   ```
   Optionally also `~0.1` and `~0.3`, and with `:30` worlds to mimic a slow phone.
4. Decide the value. If it changes, update **both** `PRIOR_BONUS` in `konter/rl/search.py` and the default
   `priorBonus` in the phone's `engine.js` (artifact).
5. If bonus 0.2 loses strength: set it to 0 on both sides (that restores the old behaviour exactly).

## Phone replay (optional)

`tools/phone_replay.js` runs the same position with the phone engine. Download `engine.js`, `qnet.json` and
`belief.json` from the artifact into a folder (e.g. `phone/`), then:
```powershell
node tools\phone_replay.js phone 2 1 30 60
```
