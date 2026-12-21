"""Fast, bit-identical feature encoder (replaces the per-card Python loops of features.py).

Card sets are 24-bit integers and per-trump lookup tables answer "which cards beat this one".
`features.encode` and `search.rollout` use this module; `features.encode_reference` keeps the
original implementation, and tests/test_fastfeat.py checks that both give identical output.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cards import TRUMP_CTX, CARD_POINTS, TRUMP, ACE, rank_of, suit_of
from ..engine import PHASE_TRUMP, PHASE_CALL, PHASE_PLAY, TRUMP_OFFSET, CALL_OFFSET
from . import features as F

_S, _A = F._S, F._A
STATE_DIM, ACTION_DIM = F.STATE_DIM, F.ACTION_DIM
SS_DIM, SA_DIM = F.STRAT_STATE_DIM, F.STRAT_ACTION_DIM
INPUT_DIM = F.INPUT_DIM
A0, SS0 = STATE_DIM, STATE_DIM + ACTION_DIM
SA0 = SS0 + SS_DIM
WIN = F.WIN
ALL = (1 << 24) - 1
O_HAND, O_PLAYED, O_TRICK = _S["hand"], _S["played"], _S["trick"]
O_TRUMP, O_PHASE, O_CHOOSER = _S["trump"], _S["phase"], _S["chooser"]
O_MATT, O_KONTER, O_VOIDS = _S["matt"], _S["konter"], _S["voids"]
O_TRICKNO, O_TRICKPOS, O_SCORE = _S["trick_no"], _S["trick_pos"], _S["score"]
O_TPTS, O_TWIN, O_UNSEEN = _S["trick_pts"], _S["trick_winner"], _S["unseen"]
O_TYPE, O_CARD, O_ATRUMP = A0 + _A["type"], A0 + _A["card"], A0 + _A["trump"]
O_CALL, O_CF, O_TF = A0 + _A["call"], A0 + _A["card_feat"], A0 + _A["trump_feat"]
PHASE_IDX = {PHASE_TRUMP: 0, PHASE_CALL: 1, PHASE_PLAY: 2}

# x[13+e] += 0.2 repeated k times, with exactly numpy's float32 semantics
_acc = np.zeros(1, np.float32)
ACC02 = []
for _k in range(25):
    ACC02.append(float(_acc[0]))
    _acc[0] += 0.2


class _Tab:
    pass


TAB = []
for _t in range(4):
    ctx = TRUMP_CTX[_t]
    tb = _Tab()
    tb.ctx = ctx
    tb.is_trump = ctx.is_trump
    tb.eff = ctx.eff_suit
    tb.power = ctx.power
    tb.strength = ctx.strength
    tb.beaters = [sum(1 << u for u in range(24) if ctx.beats(u, w)) for w in range(24)]
    tb.higher_same = [sum(1 << u for u in range(24)
                          if ctx.eff_suit[u] == ctx.eff_suit[c] and ctx.power[u] > ctx.power[c])
                      for c in range(24)]
    tb.trump_mask = sum(1 << c for c in range(24) if ctx.is_trump[c])
    tb.plain_masks = [sum(1 << c for c in range(24) if ctx.eff_suit[c] == e) for e in range(4)]
    TAB.append(tb)
PTS = CARD_POINTS


def _winner(trick, tb):
    best = trick[0]
    for sc in trick[1:]:
        if (tb.beaters[best[1]] >> sc[1]) & 1:
            best = sc
    return best


def _encode(seat, hand, trick, trump, played_by, chooser, matt_caller, konter_caller, voids,
            trick_no, tp, tt, phase, actions):
    n = len(actions)
    tb = TAB[trump] if trump is not None else None
    out = np.zeros((n, INPUT_DIM), dtype=np.float32)
    flat = out.reshape(-1)
    ones = []            # flat indices set to 1.0
    vi, vv = [], []      # flat indices / values of non-binary features (row 0 for state blocks)

    # ---------------- state block (row 0)
    hand_mask = 0
    for c in hand:
        hand_mask |= 1 << c
        ones.append(O_HAND + c)
    trick_mask = 0
    for _, c in trick:
        trick_mask |= 1 << c
    played_mask = 0
    for ps in range(4):
        base = O_PLAYED + ((ps - seat) % 4) * 24
        for c in played_by[ps]:
            played_mask |= 1 << c
            if not (trick_mask >> c) & 1:
                ones.append(base + c)
    for ps, c in trick:
        r = (ps - seat) % 4
        if r > 0:
            ones.append(O_TRICK + (r - 1) * 24 + c)
    if trump is not None:
        ones.append(O_TRUMP + trump)
    ones.append(O_PHASE + PHASE_IDX.get(phase, 2))
    ones.append(O_CHOOSER + (chooser - seat) % 4)
    if matt_caller is not None:
        ones.append(O_MATT + (matt_caller - seat) % 4)
    if konter_caller is not None:
        ones.append(O_KONTER + (konter_caller - seat) % 4)
    for r in (1, 2, 3):
        v = voids[(seat + r) % 4]
        b = O_VOIDS + (r - 1) * 5
        for k in range(5):
            if v[k]:
                ones.append(b + k)
    ones.append(O_TRICKNO + (trick_no if trick_no < 5 else 5))
    ones.append(O_TRICKPOS + len(trick))
    unseen_mask = ALL & ~(hand_mask | played_mask)
    unseen = []
    m = unseen_mask
    while m:
        low = m & -m
        c = low.bit_length() - 1
        unseen.append(c)
        ones.append(O_UNSEEN + c)
        m ^= low
    best = None
    if trick:
        best = _winner(trick, tb)
        ones.append(O_TWIN + (best[0] - seat) % 4)
    my_team = seat % 2
    mine, opp = tp[my_team], tp[1 - my_team]
    vi += [O_SCORE, O_SCORE + 1, O_SCORE + 2, O_SCORE + 3]
    vv += [mine / 40.0, opp / 40.0, tt[my_team] / 6.0, tt[1 - my_team] / 6.0]
    trick_pts = 0
    for _, c in trick:
        trick_pts += PTS[c]
    if trick:
        vi.append(O_TPTS)
        vv.append(trick_pts / 20.0)

    # ---------------- strategy state block (row 0)
    ss = [0.0] * SS_DIM
    ss[0] = max(0, WIN - mine) / WIN
    ss[1] = max(0, WIN - opp) / WIN
    ss[2] = float(mine >= WIN)
    ss[3] = float(opp >= WIN)
    ss[4] = (40 - mine - opp) / 40.0
    ss[5] = float(mine + trick_pts >= WIN)
    ss[6] = float(opp + trick_pts >= WIN)
    up = 0
    for c in unseen:
        up += PTS[c]
    ss[17] = up / 40.0
    n_after = 3 - len(trick)
    ss[18] = n_after / 3.0
    after = [(seat + k) % 4 for k in range(1, n_after + 1)]
    opp_after = [x for x in after if x % 2 != my_team]
    ss[19] = len(opp_after) / 2.0
    ss[20] = sum(voids[x][TRUMP] for x in opp_after) / 2.0
    ss[21] = float(any(x % 2 == my_team for x in after))
    if tb is not None:
        is_tr, power, strength = tb.is_trump, tb.power, tb.strength
        ut = unseen_mask & tb.trump_mask
        my_tr = [c for c in hand if is_tr[c]]
        ss[7] = ut.bit_count() / 9.0
        ss[8] = len(my_tr) / 6.0
        ss[9] = (played_mask & tb.trump_mask).bit_count() / 9.0
        ss[10] = max((strength[c] for c in unseen if is_tr[c]), default=0.0)
        if my_tr:
            top_card = max(my_tr, key=power.__getitem__)
            higher = (ut & tb.higher_same[top_card]).bit_count()
            ss[11] = float(higher == 0)
            ss[12] = higher / 9.0
        pm = tb.plain_masks
        for e in range(4):
            k = (unseen_mask & pm[e]).bit_count()
            if k:
                ss[13 + e] = ACC02[k]
    flat[ones] = 1.0
    flat[vi] = vv
    flat[SS0:SA0] = ss
    if n > 1:
        out[1:, :A0] = out[0, :A0]
        out[1:, SS0:SA0] = out[0, SS0:SA0]

    # ---------------- action blocks
    ones = []
    vi, vv = [], []
    if phase == PHASE_PLAY:
        is_tr, strength, power = tb.is_trump, tb.strength, tb.power
        beaters, higher_same = tb.beaters, tb.higher_same
        last = len(trick) == 3
        lead = not trick
        for i, c in enumerate(actions):
            r0 = i * INPUT_DIM
            ones.append(r0 + O_TYPE + 2)
            ones.append(r0 + O_CARD + c)
            trump_c = is_tr[c]
            if trump_c:
                ones.append(r0 + O_CF)
            beats_best = best is None or (beaters[best[1]] >> c) & 1
            if beats_best:
                ones.append(r0 + O_CF + 3)
                w_seat, w_card = seat, c
            else:
                w_seat, w_card = best
            hs = unseen_mask & higher_same[c]
            if not hs:
                ones.append(r0 + O_CF + 4)
            ours = w_seat % 2 == my_team
            pts = trick_pts + PTS[c]
            threat = 0 if last else (unseen_mask & beaters[w_card]).bit_count()
            vi += [r0 + O_CF + 1, r0 + O_CF + 2, r0 + SA0 + 1, r0 + SA0 + 2]
            vv += [strength[c], PTS[c] / 4.0, pts / 20.0, threat / 18.0]
            if ours:
                ones.append(r0 + SA0)
                if threat == 0:
                    ones.append(r0 + SA0 + 3)
                    if mine + pts >= WIN:
                        ones.append(r0 + SA0 + 4)
                if mine + pts >= WIN:
                    ones.append(r0 + SA0 + 6)
            elif opp + pts >= WIN:
                ones.append(r0 + SA0 + 5)
            if trump_c:
                vi.append(r0 + SA0 + 7)
                vv.append(hs.bit_count() / 9.0)
                if lead:
                    ones.append(r0 + SA0 + 8)
    elif phase == PHASE_TRUMP:
        for i, act in enumerate(actions):
            r0 = i * INPUT_DIM
            t = act - TRUMP_OFFSET
            ctx = TRUMP_CTX[t]
            ones.append(r0 + O_TYPE)
            ones.append(r0 + O_ATRUMP + t)
            trumps = [c for c in hand if ctx.is_trump[c]]
            vi += [r0 + O_TF, r0 + O_TF + 1, r0 + O_TF + 2]
            vv += [len(trumps) / 3.0, sum(ctx.strength[c] for c in trumps) / 3.0,
                   1.0 if any(suit_of(c) == t and rank_of(c) == ACE for c in hand) else 0.0]
    else:
        for i, act in enumerate(actions):
            r0 = i * INPUT_DIM
            ones.append(r0 + O_TYPE + 1)
            ones.append(r0 + O_CALL + act - CALL_OFFSET)
        if trump is not None:
            ctx = TRUMP_CTX[trump]
            trumps = [c for c in hand if ctx.is_trump[c]]
            out[:, O_TF] = len(trumps) / 6.0
            out[:, O_TF + 1] = sum(ctx.strength[c] for c in trumps) / 6.0
    if ones:
        flat[ones] = 1.0
    if vi:
        flat[vi] = vv
    return out


def encode(d, actions):
    """Same signature and output as konter.rl.features.encode(info, actions)."""
    return _encode(d.seat, d.hand, d.trick, d.trump, d.played_by, d.chooser, d.matt_caller,
                   d.konter_caller, d.voids, d.trick_no, d.team_points, d.team_tricks, d.phase,
                   actions)


def encode_deal(d, actions):
    """Encode straight from a Deal for its current player (no InfoState copy)."""
    s = d.current
    return _encode(s, d.hands[s], d.trick, d.trump, d.played_by, d.chooser, d.matt_caller,
                   d.konter_caller, d.voids, d.trick_no, d.team_points, d.team_tricks, d.phase,
                   actions)


@torch.no_grad()
def rollout(model, deals, device="cpu"):
    """Same as konter.rl.search.rollout, without the InfoState copy and repeated legal checks."""
    active = [d for d in deals if not d.done]
    while active:
        feats, sizes, legals, todo = [], [], [], []
        for d in active:
            legal = d.legal_actions()
            while len(legal) == 1:
                d.step(legal[0])
                if d.done:
                    break
                legal = d.legal_actions()
            if d.done:
                continue
            feats.append(encode_deal(d, legal))
            sizes.append(len(legal))
            legals.append(legal)
            todo.append(d)
        if not todo:
            break
        q = model(torch.from_numpy(np.concatenate(feats)).to(device)).float().cpu().numpy()
        off = 0
        for d, n, legal in zip(todo, sizes, legals):
            d.step(legal[int(q[off:off + n].argmax())])
            off += n
        active = [d for d in todo if not d.done]
