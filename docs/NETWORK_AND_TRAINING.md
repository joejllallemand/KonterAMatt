# The networks behind the bots, and how they were trained

This explains the networks behind the difficulty levels: what they compute, what they see, what
they were trained to predict, and where the training data came from. The numbers come from the
training run of 20-21 Dec 2026 (full results: [EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md)).

| Level | Network | Files |
|---|---|---|
| Expert | g3_all + search | `checkpoints/expert.pt`, `checkpoints/belief_expert.pt` (web: `qnet_expert.json`, `belief_expert.json`) |
| Medium | previous network + search | `checkpoints/best.pt`, `checkpoints/belief.pt` (web: `qnet.json`, `belief.json`) |
| Einfach | previous network, no search | `checkpoints/best.pt` |
| (not offered) | g3_all_wide, 4x1024 | `checkpoints/expert_wide.pt` (web: `qnet_wide.json`, `belief_wide.json`) |

In the text below, "KI" means a network playing on its own (like Einfach) and "KI+" a network with
search (like Medium and Expert).

## 1. Two networks work together

| Network | Question it answers | Used by |
|---|---|---|
| Q-network | "How good is this move for my team?" | KI picks the move with the highest value. KI+ uses it to play out sampled card distributions. |
| Belief network | "Who holds each card I cannot see?" | KI+ only, to sample realistic card distributions. |

## 2. The Q-network

### What it computes
For one player in one situation, the network scores **each legal move separately**. It gets one input
row per move and returns one number per row:

> Q(situation, move) = expected result of the whole deal for the acting player's team, if this
> move is played and everybody plays on as the network would.

"Result" means the reward in section 4, measured in match points. KI plays the move with the
largest Q. Trump choice and Matt/Konter calls are moves like any other, with their own input rows.

### Architecture
A plain fully connected network (`QNet` in `konter/rl/model.py`):

| | Standard (Expert, Medium) | Wide (expert_wide.pt, not offered) |
|---|---|---|
| Input | 343 numbers | 343 numbers |
| Hidden layers | 4 x 512 units, ReLU | 4 x 1024 units, ReLU |
| Output | 1 number (Q) | 1 number (Q) |
| Parameters | 964,097 | 3,502,081 |
| Multiply-adds per move | ~0.96 million | ~3.5 million |

The wide network started as an exact copy of g3 with every layer widened. The new units got
small random incoming weights and zero outgoing weights, so it computed exactly the same values as
g3 (checked to 5e-7) until training started using the extra units.

### Inputs (343 numbers per move)
Everything is seen from the acting player: seats are relative (me, left opponent, partner, right
opponent). Only information that player is allowed to know is used.

| Group | Numbers | Content |
|---|---|---|
| Cards | 216 | own hand (24), unseen cards (24), cards each of the 4 players has played so far as a set (96), cards already in the current trick per other player (72) |
| Deal state | 53 | trump suit, phase (trump/call/play), who chose trump, who called Matt and Konter, known voids of the 3 others per suit incl. trump, trick number, position in the trick, card points and tricks per team, points in the trick, who is winning the trick |
| The move | 43 | move type, which card / trump / call; for a card: trump or not, rank within its suit, points, beats the current winner, highest card left in its suit; for trump and call choices: number and strength of trumps in hand |
| Strategy summary | 22 | points each team still needs for 21, whether this trick decides the deal, trumps in hand, outside and played, strongest unseen trump, unseen cards per plain suit and unseen points, who still plays after me |
| Move consequences | 9 | would my team win the trick, trick points after the move, how many unseen cards could still beat it, safe win, reaches 21, hands the opponents 21, higher unseen trumps than this card, leading a trump |

Not included: the order of past tricks (tested: it carries only 2% of the extra card-location
information) and the match score (match-aware training was tried and did worse).

## 3. The belief network

`BeliefNet` in `konter/rl/belief.py`, unchanged in design, retrained for each new Q-network.

| | |
|---|---|
| Input | 915 numbers: the 269 card and deal-state inputs above + the 22 strategy inputs + the full trick history (624: every card per trick and relative seat, leader and winner of each trick) |
| Hidden layers | 3 x 512, ReLU |
| Output | 24 cards x 3 other seats: a probability per card and seat |
| Hard facts | A mask removes impossible owners (known voids, players without cards left, called queens), so it only learns the soft clues |
| Training data | 150,000 deals played by the Q-network it belongs to, partly with extra randomness and rule-bot seats so it does not rely on one exact style |
| Loss | cross-entropy (negative log-likelihood) of the true owner of every hidden card |
| Quality | 0.948 nats per card, against 1.018 for "any allowed seat, weighted by hand size" |

Expert uses `belief_expert.pt` (trained on g3's play). Medium keeps the previous belief network.

## 4. The reward

After the 6 tricks, every team gets

    reward(team) = increase of the opponents' match score - increase of the own match score
                   + 0.1 x (own card points - opponents' card points) / 40

Examples: trump team wins with Matt called: +2 for them, -2 for the others. Trump team loses
with value 1: winners reduce by 1 and the trump team goes up by 1, so +2 for the winners and -2 for
the trump team. The small last term (at most 0.1) slightly prefers larger point margins.
All Q-values and search values are in these units.

## 5. How the networks were trained, step by step

### 5.1 Before the night: Deep Monte-Carlo self-play (`konter/rl/train.py`)
Four copies of the network play each other (15% of deals against the rule bot). Every move becomes
one row, and its target is the reward that team actually got at the end of that deal. The loss is
the squared error between Q and that single outcome, for the chosen move only. This is unbiased
but very noisy: card luck alone moves the final result by several points. Then `distill.py` ran
two short rounds of expert iteration, which produced the production network.

### 5.2 Overnight: expert iteration at scale
The idea: the search (KI+) is much stronger than the network alone (+0.351 match points per deal).
So let the search label positions, and train the network to predict the search's judgement.

Each round has two steps:

**Step A: generate search data** (`konter/rl/gen_search.py`, 14 worker processes, networks on the GPU)
1. A deal is dealt from a fixed random seed. All 4 seats are played by the search.
2. Trump choice: the network decides directly (a rollout search for trump was tested and lost).
3. Every other decision with more than one legal move gets a full search:
   - Sample 32 possible distributions of the hidden cards. Each one respects everything the player
     knows: hand sizes, known voids, queens that a Matt/Konter call reveals. 75% of them are drawn
     from the belief network's probabilities, 25% uniformly at random as a safety net.
   - In each distribution, play **every** legal move and finish the deal with the current network
     for all 4 players, each one only using its own information.
   - The search value of a move = its average reward over the 32 distributions.
4. Stored for training: the input rows of all legal moves and the search value of each one. So every
   decision gives a complete ranking, not just one noisy outcome.
5. The deal continues with the move that has the best search value (3% of moves at random, for variety).
6. The full game record is stored too, so positions can be re-encoded later with other inputs.

| Round | Deals | Decisions | Rows (moves) | Played by |
|---|---|---|---|---|
| 1 | 60,000 | 1,087,410 | 3,535,176 | production + production belief |
| 2 | 60,000 | ~1.09 M | ~3.55 M | 17,500 deals by a weight-3 net, the rest by r_w30e6 + belief_g1 |
| 3 | 60,000 | ~1.09 M | ~3.55 M | g2_base + belief_g2 |
| all 1-3 | 180,000 | 3,266,773 | 10,631,107 | used for g3_all and the expert |

**Step B: train on it** (`konter/rl/dist_train.py`)

The loss for a batch has three parts. For one decision with legal moves 1..n, network values
Q_1..Q_n and search values y_1..y_n:

1. **Value error**, as before: the average of (Q_i - y_i)^2 over all rows.
2. **Move-difference error**, the new part, weighted 30x. Subtract each decision's mean first:

       A_i = (Q_i - mean(Q)) - (y_i - mean(y))
       move-difference error = average of A_i^2

   This only cares whether the moves are ordered and spaced like the search says, not the general
   level of the position. That is the part that decides which card gets played.
3. **Self-play anchor**, weighted 0.5: the ordinary Monte-Carlo error on fresh self-play rows from
   the starting network (32,768 deals, ~600k rows). This keeps the trump choice, which has no search
   targets, and the overall value scale calibrated.

Total: loss = value error + 30 x move-difference error + 0.5 x self-play error.

Optimisation:

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-4, cosine decay to 1e-5 |
| Batch | 1,024 decisions (~3,400 rows) + 512 self-play rows |
| Gradient clipping | norm 10 |
| Weight averaging | running average of the weights, decay 0.999 |
| Validation | 5% of games held out by game id |
| Snapshot kept | the averaged weights with the lowest held-out move-difference error, checked 24 times per run; the start network counts too, so a run can never end worse than it started on held-out data |
| Passes over the data | 6 to 12 in round 1, 10 in rounds 2-3, 6 for the all-data runs |

How the recipe was found (round-1 data, all from production, played against production):

| Change | Result per deal |
|---|---|
| First attempt: 8 passes, lr 2e-4, small self-play pool reused ~27x | -0.092 (overfit) |
| Plain value error only | +0.043 |
| + move-difference error, weight 3 | +0.064 |
| weight 10 | +0.081 |
| weight 30 | +0.098 |
| weight 30, 12 passes | +0.131 |
| weight 100 | no better than 30 |

### 5.3 What training did to the held-out numbers
"Agreement" is how often the network's favourite move equals the search's favourite move on held-out
positions. The search itself is noisy with 32 distributions, so 100% is not reachable.

| Network | Trained from | Data | Value error | Move-difference error | Agreement |
|---|---|---|---|---|---|
| production | - | - | 0.449 | 0.113 | 53.9% |
| r_w30e6 | production | round 1 | 0.374 | 0.097 | 55.7% |
| g2_base | r_w30e6 | rounds 1-2 | 0.367 | 0.091 | 56.3% |
| g3 | g2_base | rounds 2-3 | 0.354 | 0.088 | 56.8% |
| g3_all | g3 | rounds 1-3 | 0.354 | 0.0875 | 56.7% |
| g3_all_wide (wide) | g3, widened | rounds 1-3 | 0.355 | 0.0865 | 57.0% |

Each row is measured on that run's own held-out games, so neighbouring rows are not exactly the same
test set. The playing-strength numbers below are the real yardstick.

## 6. How strength was measured
- **Duplicate deals:** every deal is played twice with the same cards, once with each team on each
  side, so card luck cancels out. 20,000 deals per test for KI, 4,000 for KI+. Result in match points
  per deal for the first bot.
- **Duplicate matches:** full matches from 9:9, the same card sequence played twice with teams swapped.
  10,000 pairs (20,000 matches).

| Network | KI vs production | KI+ vs production (100 worlds) |
|---|---|---|
| g3_all (standard size) | +0.166 +- 0.008 | +0.085 +- 0.018 |
| g3_all_wide (wide) | +0.189 +- 0.009 | not measured; +0.012 +- 0.009 vs g3_all with search |

The expert's extra strength as KI is clear. As KI+ on a phone it has a cost: each network call is
~3.6x more work, so within the same 2.5-second budget it can sample fewer card distributions.
On this PC a search decision took ~2.0 s for the expert and ~1.1 s for normal KI+.

## 7. Limits and what would help next
- The search still beats the network by +0.236 per deal (it was +0.351). A 4th round added nothing,
  so more rounds with the same settings have flattened.
- The targets were noisy: 32 sampled distributions per decision. A test with 128 (24 Dec 2026) gained +0.02 for the
  network alone and nothing measurable with search ([EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md), follow-up).
- The wider network gained more as data grew (+0.039 over g3), so network size is starting to matter.

## 8. Running it yourself
```powershell
# 1) search data from the current network (resumable; ~75 min per 60,000 deals on 14 cores + GPU)
.venv\Scripts\python -m konter.rl.gen_search --net checkpoints\expert.pt --belief checkpoints\belief_expert.pt --deals 60000 --first-id 3000000 --out data\gen4
#    faster and with cleaner targets when an NVIDIA GPU is available (same files, ~31 min):
.venv\Scripts\python -m konter.rl.gen_search_gpu --net checkpoints\expert.pt --belief checkpoints\belief_expert.pt --deals 60000 --first-id 5000000 --worlds 128 --out data\gen5
# 2) train on all rounds kept so far
.venv\Scripts\python -m konter.rl.dist_train --data data\gen1,data\gen2,data\gen3,data\gen4 --init checkpoints\expert.pt --epochs 6 --out runs\next
# 3) a belief network for the new network
.venv\Scripts\python -m konter.rl.belief --policy runs\next\ema.pt --deals 150000 --out runs\belief_next.pt
# 4) compare with duplicate deals (KI, then KI+)
.venv\Scripts\python -m konter.rl.eval_bots --a dmc:runs\next\ema.pt --b dmc:checkpoints\expert.pt --deals 20000
.venv\Scripts\python -m konter.rl.eval_bots --a search:runs\next\ema.pt:100@runs\belief_next.pt --b search:checkpoints\expert.pt:100@checkpoints\belief_expert.pt --deals 4000 --device cuda
```
The search data of the 2026-12 run (data/gen1-4, ~8 GB) is not in the repository.
