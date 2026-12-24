# Evaluating bots on the GPU

`konter/rl/eval_gpu.py` replaces `eval_bots.py` for tests with searching bots. In `eval_bots` the GPU only
computed the network; the rules, the network inputs and the card sampling of every play-out ran in Python, so
all processor cores were at 100% while the GPU was at ~35%.

| | `eval_bots` (14 processes) | `eval_gpu` (1 process) |
|---|---|---|
| 12,000 duplicate deals, 100 worlds, both teams searching | ~85 min | ~8 min alone, 11-14 min next to other work |
| processor load | 100% | one core |

(RTX 4080, 16 cores)

## Parts
- `gpu_engine.py`: `GBatch` holds B deals as tensors; `slots` (legal moves), `encode_rows` (network inputs),
  `step` (rules), `rewards` (scoring), `rollout_rewards` (play all deals to the end; finished deals are
  dropped on the way). Only the call and card phases exist: trump is chosen by the network without search.
- `gpu_search.py`: `sample_owners` draws hidden hands for all worlds at once, `search_matrices` returns the
  (worlds x moves) ratings of many decisions.
- `eval_gpu.py`: plays e.g. 2,048 games side by side, collects all waiting decisions, and applies the
  options of the bot specs (`choose`, `worlds_for`).
- `gpu_smart.py`: experiment with smarter play-outs (option `#inner=16,plies=2,from=3`). It brought no gain, see
  [EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md). There is no CPU version; `eval_bots` refuses the option.

`sample_owners` draws from the same distribution as `search.sample_world`. That function deals card by card and
backtracks when it gets stuck. This is the same as choosing only among seats that leave the rest solvable, which
can be tested directly: for every group of seats, the cards that only fit there must not exceed its free places.

## Validation
Automatic (`tests/test_gpu_engine.py`, `tests/test_gpu_search.py`):
- legal moves, state and network inputs identical (inputs bit for bit) at every step of 1,500 random games
- scoring for every combination of winner / 20:20, all tricks, Matt and Konter
- play-outs identical card for card; sampled worlds have the same distribution (chi-square tests)
- move ratings agree within sampling noise; every search option picks the same move from the same ratings

Whole matches against the full Expert search, same deals in both programs:

| Bot | `eval_gpu` | `eval_bots` | difference |
|---|---|---|---|
| network alone in trick 1 | -0.012 +- 0.009 | -0.007 +- 0.008 | 0.5 standard errors |
| early stop z 2 | -0.016 +- 0.009 | -0.023 +- 0.009 | 0.6 |
| network without search | -0.255 +- 0.009 | -0.248 +- 0.016 | 1.7 |

**When the rules, the network inputs or the search change, change the GPU version too and run
`python -m pytest tests`.** A new search option has to be added in `search.search_action` and in
`eval_gpu.choose` / `worlds_for`; `test_same_choice_as_search_action` compares both.

## Next steps
- Done: `gen_search_gpu.py` makes the training data for expert iteration with the same parts and writes the same files as
  `gen_search.py`. 60,000 deals with 128 worlds per decision took 31 minutes (33 deals/s); `gen_search.py` managed
  ~13.5 deals/s with 32 worlds. What it brought: [EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md), follow-up.
- The GPU is now the limit. Half precision for the network would be the next thing to try.
