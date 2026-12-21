"""Feature encoding for the Deep Monte-Carlo (DMC) agent.

Everything is encoded from the acting player's perspective using *relative* seats:
  0 = me, 1 = next player (left, opponent), 2 = partner, 3 = previous player (right, opponent)
Only information visible to the acting player is used.
"""
from __future__ import annotations

import numpy as np

from ..cards import TRUMP_CTX, CARD_POINTS, TRUMP, ACE, rank_of, suit_of
from ..engine import InfoState, PHASE_TRUMP, PHASE_CALL, PHASE_PLAY, TRUMP_OFFSET, CALL_OFFSET

# ---- state layout
_S = {}
_off = 0
for _name, _size in [
    ("hand", 24), ("played", 96), ("trick", 72), ("trump", 4), ("phase", 3),
    ("chooser", 4), ("matt", 4), ("konter", 4), ("voids", 15), ("trick_no", 6),
    ("trick_pos", 4), ("score", 4), ("trick_pts", 1), ("trick_winner", 4), ("unseen", 24),
]:
    _S[_name] = _off
    _off += _size
STATE_DIM = _off

# ---- action layout
_A = {}
_off = 0
for _name, _size in [
    ("type", 3), ("card", 24), ("trump", 4), ("call", 4), ("card_feat", 5), ("trump_feat", 3),
]:
    _A[_name] = _off
    _off += _size
ACTION_DIM = _off



def encode_state(d: InfoState) -> np.ndarray:
    seat = d.seat
    x = np.zeros(STATE_DIM, dtype=np.float32)
    for c in d.hand:
        x[_S["hand"] + c] = 1.0
    in_trick = {c for _, c in d.trick}
    for s in range(4):
        r = (s - seat) % 4
        base = _S["played"] + r * 24
        for c in d.played_by[s]:
            if c not in in_trick:
                x[base + c] = 1.0
    for s, c in d.trick:
        r = (s - seat) % 4
        if r > 0:
            x[_S["trick"] + (r - 1) * 24 + c] = 1.0
    if d.trump is not None:
        x[_S["trump"] + d.trump] = 1.0
    x[_S["phase"] + {PHASE_TRUMP: 0, PHASE_CALL: 1, PHASE_PLAY: 2}.get(d.phase, 2)] = 1.0
    x[_S["chooser"] + (d.chooser - seat) % 4] = 1.0
    if d.matt_caller is not None:
        x[_S["matt"] + (d.matt_caller - seat) % 4] = 1.0
    if d.konter_caller is not None:
        x[_S["konter"] + (d.konter_caller - seat) % 4] = 1.0
    for r in (1, 2, 3):
        v = d.voids[(seat + r) % 4]
        for k in range(5):
            if v[k]:
                x[_S["voids"] + (r - 1) * 5 + k] = 1.0
    x[_S["trick_no"] + min(d.trick_no, 5)] = 1.0
    x[_S["trick_pos"] + len(d.trick)] = 1.0
    my_team = seat % 2
    x[_S["score"] + 0] = d.team_points[my_team] / 40.0
    x[_S["score"] + 1] = d.team_points[1 - my_team] / 40.0
    x[_S["score"] + 2] = d.team_tricks[my_team] / 6.0
    x[_S["score"] + 3] = d.team_tricks[1 - my_team] / 6.0
    if d.trick:
        x[_S["trick_pts"]] = sum(CARD_POINTS[c] for _, c in d.trick) / 20.0
        ws, _ = d.current_winner()
        x[_S["trick_winner"] + (ws - seat) % 4] = 1.0
    hand = set(d.hand)
    for c in range(24):
        if not d.played[c] and c not in hand:
            x[_S["unseen"] + c] = 1.0
    return x


def encode_actions(d: InfoState, actions: list[int]) -> np.ndarray:
    n = len(actions)
    a = np.zeros((n, ACTION_DIM), dtype=np.float32)
    if d.phase == PHASE_PLAY:
        ctx = d.ctx
        best = d.current_winner()
        hand = set(d.hand)
        unseen = [c for c in range(24) if not d.played[c] and c not in hand]
        cf = _A["card_feat"]
        for i, c in enumerate(actions):
            a[i, _A["type"] + 2] = 1.0
            a[i, _A["card"] + c] = 1.0
            a[i, cf + 0] = 1.0 if ctx.is_trump[c] else 0.0
            a[i, cf + 1] = ctx.strength[c]
            a[i, cf + 2] = CARD_POINTS[c] / 4.0
            a[i, cf + 3] = 1.0 if (best is None or ctx.beats(c, best[1])) else 0.0
            s = ctx.eff_suit[c]
            a[i, cf + 4] = 0.0 if any(ctx.eff_suit[u] == s and ctx.power[u] > ctx.power[c]
                                      for u in unseen) else 1.0
    elif d.phase == PHASE_TRUMP:
        hand = d.hand
        for i, act in enumerate(actions):
            t = act - TRUMP_OFFSET
            ctx = TRUMP_CTX[t]
            a[i, _A["type"] + 0] = 1.0
            a[i, _A["trump"] + t] = 1.0
            trumps = [c for c in hand if ctx.is_trump[c]]
            a[i, _A["trump_feat"] + 0] = len(trumps) / 3.0
            a[i, _A["trump_feat"] + 1] = sum(ctx.strength[c] for c in trumps) / 3.0
            a[i, _A["trump_feat"] + 2] = 1.0 if any(suit_of(c) == t and rank_of(c) == ACE
                                                    for c in hand) else 0.0
    else:  # call
        for i, act in enumerate(actions):
            a[i, _A["type"] + 1] = 1.0
            a[i, _A["call"] + act - CALL_OFFSET] = 1.0
        if d.trump is not None:
            ctx = d.ctx
            trumps = [c for c in d.hand if ctx.is_trump[c]]
            a[:, _A["trump_feat"] + 0] = len(trumps) / 6.0
            a[:, _A["trump_feat"] + 1] = sum(ctx.strength[c] for c in trumps) / 6.0
    return a


# ---- strategy features (v2), appended after the base block so that older networks
# (trained on the base features only) can be extended with zero weights.
STRAT_STATE_DIM = 22
STRAT_ACTION_DIM = 9
BASE_DIM = STATE_DIM + ACTION_DIM
INPUT_DIM = BASE_DIM + STRAT_STATE_DIM + STRAT_ACTION_DIM
WIN = 21  # card points needed to win a deal


def encode_strategy_state(d: InfoState) -> np.ndarray:
    """Deal-situation summary: points needed, trick stakes, remaining trumps / suits."""
    x = np.zeros(STRAT_STATE_DIM, dtype=np.float32)
    seat = d.seat
    my_team = seat % 2
    mine, opp = d.team_points[my_team], d.team_points[1 - my_team]
    trick_pts = sum(CARD_POINTS[c] for _, c in d.trick)
    x[0] = max(0, WIN - mine) / WIN
    x[1] = max(0, WIN - opp) / WIN
    x[2] = float(mine >= WIN)
    x[3] = float(opp >= WIN)
    x[4] = (40 - mine - opp) / 40.0
    x[5] = float(mine + trick_pts >= WIN)
    x[6] = float(opp + trick_pts >= WIN)
    unseen = d.unseen()
    x[17] = sum(CARD_POINTS[c] for c in unseen) / 40.0
    n_after = 3 - len(d.trick)
    x[18] = n_after / 3.0
    after = [(seat + k) % 4 for k in range(1, n_after + 1)]
    opp_after = [s for s in after if s % 2 != my_team]
    x[19] = len(opp_after) / 2.0
    x[20] = sum(d.voids[s][TRUMP] for s in opp_after) / 2.0
    x[21] = float(any(s % 2 == my_team for s in after))
    if d.trump is None:
        return x
    ctx = d.ctx
    unseen_tr = [c for c in unseen if ctx.is_trump[c]]
    my_tr = [c for c in d.hand if ctx.is_trump[c]]
    played_tr = sum(1 for c in range(24) if d.played[c] and ctx.is_trump[c])
    x[7] = len(unseen_tr) / 9.0
    x[8] = len(my_tr) / 6.0
    x[9] = played_tr / 9.0
    x[10] = max((ctx.strength[c] for c in unseen_tr), default=0.0)
    if my_tr:
        top = max(ctx.power[c] for c in my_tr)
        higher = sum(1 for c in unseen_tr if ctx.power[c] > top)
        x[11] = float(higher == 0)
        x[12] = higher / 9.0
    for c in unseen:
        e = ctx.eff_suit[c]
        if e != TRUMP:
            x[13 + e] += 0.2
    return x


def encode_strategy_actions(d: InfoState, actions: list[int]) -> np.ndarray:
    """Per-card consequences: who would win the trick, how safe, does it decide the deal."""
    a = np.zeros((len(actions), STRAT_ACTION_DIM), dtype=np.float32)
    if d.phase != PHASE_PLAY:
        return a
    ctx = d.ctx
    my_team = d.seat % 2
    mine, opp = d.team_points[my_team], d.team_points[1 - my_team]
    trick_pts = sum(CARD_POINTS[c] for _, c in d.trick)
    best = d.current_winner()
    unseen = d.unseen()
    unseen_tr = [u for u in unseen if ctx.is_trump[u]]
    last = len(d.trick) == 3
    for i, c in enumerate(actions):
        if best is None or ctx.beats(c, best[1]):
            w_seat, w_card = d.seat, c
        else:
            w_seat, w_card = best
        ours = w_seat % 2 == my_team
        pts = trick_pts + CARD_POINTS[c]
        threat = 0 if last else sum(1 for u in unseen if ctx.beats(u, w_card))
        a[i, 0] = float(ours)
        a[i, 1] = pts / 20.0
        a[i, 2] = threat / 18.0
        a[i, 3] = float(ours and threat == 0)
        a[i, 4] = float(ours and threat == 0 and mine + pts >= WIN)
        a[i, 5] = float((not ours) and opp + pts >= WIN)
        a[i, 6] = float(ours and mine + pts >= WIN)
        if ctx.is_trump[c]:
            a[i, 7] = sum(1 for u in unseen_tr if ctx.power[u] > ctx.power[c]) / 9.0
        a[i, 8] = float(not d.trick and ctx.is_trump[c])
    return a


def encode_reference(d: InfoState, actions: list[int]) -> np.ndarray:
    """Return (n_actions, INPUT_DIM) matrix: [state | action | strategy-state | strategy-action]."""
    n = len(actions)
    s = encode_state(d)
    a = encode_actions(d, actions)
    ss = encode_strategy_state(d)
    sa = encode_strategy_actions(d, actions)
    return np.concatenate([np.broadcast_to(s, (n, STATE_DIM)), a,
                           np.broadcast_to(ss, (n, STRAT_STATE_DIM)), sa], axis=1)


# The fast implementation (konter/rl/fastfeat.py) gives bit-identical output, ~1.7x faster.
from .fastfeat import encode  # noqa: E402,F401
