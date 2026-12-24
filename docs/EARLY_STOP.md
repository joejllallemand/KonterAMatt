# Early stop for the search (battery saver) - tested, not shipped

Status (23 Dec 2026): implemented and measured, **not enabled** in the game. Main and the phone app
still use the full search. Kept for later, in case players report battery drain or slow phones.

## Idea
Medium and Expert sample up to 100 card distributions ("worlds") per decision, limited to 2.5 s.
Most decisions are clear long before that. After 12 worlds, and then every 6 worlds (one batch on the
phone), the search stops if the leading move (head start `PRIOR_BONUS` included) is ahead of every other
move by more than `z` standard errors of the per-world difference. The moves are compared in the same
worlds, so that difference is much less noisy than each value.

Code:
- Python: `early_stop_worlds` and `search_action(..., early_z=...)` in `konter/rl/search.py`;
  bot spec `search:<ckpt>:100~0.2!2@<belief>` (`!z`) in `konter/rl/eval_bots.py`. Default `early_z = 0` (off).
- Phone/web: `clearLeader` and `EARLY_Z` in `web/engine.js`. On this branch the browser search has it
  **on** with z = 2. The JS stops at exactly the same world as the Python version (checked on 1,778 decisions).

## Offline analysis
25,271 search decisions from 1,400 Expert self-play deals, each with the full 100-world matrix
(`tools/earlystop_collect.py`, `tools/earlystop_analyze.py`). "Work" = network rollouts compared with always 100 worlds.

| Variant | Avg worlds | Work | Same move as 100 worlds |
|---|---|---|---|
| early stop, min 12, z 1.0 | 25.0 | 29% | 94.4% |
| early stop, min 12, z 1.5 | 35.3 | 42% | 98.1% |
| **early stop, min 12, z 2.0** | 43.8 | **51%** | **99.1%** |
| early stop, min 12, z 2.5 | 50.7 | 59% | 99.4% |
| early stop, min 12, z 3.0 | 55.9 | 64% | 99.5% |
| fixed 30 worlds | 30 | 30% | 86.9% |
| fixed 50 worlds | 50 | 50% | 91.5% |

## Playing strength (duplicate deals, Expert with early stop vs Expert with full 100-world search)

| z | Deals | Result per deal |
|---|---|---|
| 1.5 | 4,000 | -0.026 +- 0.015 |
| 2.0 | 12,000 | **-0.023 +- 0.009** |

So z = 2 halves the search work (and roughly the battery use while bots think) for a small but real loss
of ~0.023 match points per deal. For scale: Expert beats Medium by +0.085 per deal. On phones that
cannot reach 100 worlds within 2.5 s anyway, both the saving and the loss are smaller.

Follow-up (24 Dec 2026): z = 3 combined with "no search for first-trick cards" costs Expert only 0.003 +- 0.004 at ~41%
of the work, less than z = 2 alone. All later results: [SEARCH_SPEED.md](SEARCH_SPEED.md).

Reproduce:
```
.venv\Scripts\python -m konter.rl.eval_bots --a "search:checkpoints/expert.pt:100~0.2!2@checkpoints/belief_expert.pt" --b "search:checkpoints/expert.pt:100~0.2@checkpoints/belief_expert.pt" --deals 12000 --workers 14 --device cuda
```
