"""Rule-based bot that plays like a sensible human. Baseline for the learned bots."""
from __future__ import annotations

from ..cards import (
    TRUMP_CTX, TRUMP, CARD_POINTS, ACE, KING, QUEEN, JACK, MATT, HIGH_KONTER, SMALL_KONTER,
    rank_of, suit_of,
)
from ..engine import (
    InfoState, match_call_rule, PHASE_TRUMP, PHASE_CALL, TRUMP_OFFSET, CALL_OFFSET,
    CALL_NONE, CALL_MATT, CALL_KONTER, CALL_BOTH, team_of, partner_of,
)
from .base import Bot


def trump_value(c: int, trump: int) -> float:
    """Rough value of a card for hand-strength estimation given a trump suit."""
    ctx = TRUMP_CTX[trump]
    if ctx.is_trump[c]:
        if c in (MATT,) or (suit_of(c) == trump and rank_of(c) == ACE):
            return 5.0
        if c == HIGH_KONTER:
            return 4.5
        if c == SMALL_KONTER:
            return 4.0
        r = rank_of(c)
        return {KING: 3.0, QUEEN: 2.5, JACK: 2.0}.get(r, 1.5)
    if rank_of(c) == ACE:
        return 1.5
    return 0.0


def hand_strength(hand, trump: int) -> float:
    return sum(trump_value(c, trump) for c in hand)


class HeuristicBot(Bot):
    name = "heuristic"

    def __init__(self, call_threshold: float = 14.0):
        self.call_threshold = call_threshold

    def act(self, info: InfoState) -> int:
        if info.phase == PHASE_TRUMP:
            return TRUMP_OFFSET + self.choose_trump(info.hand)
        if info.phase == PHASE_CALL:
            forced = match_call_rule(info)
            if forced is not None:
                return forced
            return CALL_OFFSET + self.choose_call(info)
        return self.choose_card(info)

    # ------------------------------------------------------------------ trump / calls
    def choose_trump(self, hand) -> int:
        def key(s):
            n_suit = sum(1 for c in hand if TRUMP_CTX[s].is_trump[c])
            return (hand_strength(hand, s), n_suit, -s)
        return max(range(4), key=key)

    def choose_call(self, info: InfoState) -> int:
        opts = [o - CALL_OFFSET for o in info.legal]
        strength = hand_strength(info.hand, info.trump)
        if team_of(info.seat) == team_of(info.chooser):
            strength += 1.0
        if strength < self.call_threshold:
            return CALL_NONE
        for o in (CALL_BOTH, CALL_MATT, CALL_KONTER):
            if o in opts:
                return o
        return CALL_NONE

    # ------------------------------------------------------------------ card play
    def choose_card(self, info: InfoState) -> int:
        ctx = info.ctx
        legal = info.legal
        if len(legal) == 1:
            return legal[0]
        unseen = info.unseen()
        if not info.trick:
            return self._lead(info, ctx, legal, unseen)
        return self._follow(info, ctx, legal, unseen)

    @staticmethod
    def _spend_key(ctx, c):
        """Lower = cheaper to give away."""
        return (1 if ctx.is_trump[c] else 0, ctx.power[c] if ctx.is_trump[c] else 0,
                CARD_POINTS[c], ctx.power[c])

    def _is_boss(self, ctx, c, unseen) -> bool:
        """No unseen card of the same effective suit is higher."""
        s = ctx.eff_suit[c]
        return not any(ctx.eff_suit[u] == s and ctx.power[u] > ctx.power[c] for u in unseen)

    def _opponents_can_beat(self, info, ctx, best_card, seats_after, unseen) -> bool:
        led = ctx.eff_suit[info.trick[0][1]]
        for seat in seats_after:
            if team_of(seat) == team_of(info.seat):
                continue
            v = info.voids[seat]
            for u in unseen:
                if not ctx.beats(u, best_card):
                    continue
                if ctx.is_trump[u]:
                    if not v[TRUMP]:
                        return True
                elif ctx.eff_suit[u] == led and not v[led]:
                    return True
        return False

    def _lead(self, info, ctx, legal, unseen):
        trumps = sorted((c for c in legal if ctx.is_trump[c]), key=lambda c: -ctx.power[c])
        unseen_trumps = [u for u in unseen if ctx.is_trump[u]]
        # pull trumps when strong in trump
        if trumps and unseen_trumps:
            if self._is_boss(ctx, trumps[0], unseen) and len(trumps) >= 2:
                return trumps[0]
            if len(trumps) >= 4:
                return trumps[-1]
        # cash side-suit bosses the opponents are unlikely to ruff
        opps = [(info.seat + 1) % 4, (info.seat + 3) % 4]
        for c in sorted(legal, key=lambda c: -CARD_POINTS[c]):
            if ctx.is_trump[c] or not self._is_boss(ctx, c, unseen):
                continue
            s = ctx.eff_suit[c]
            ruff_risk = any(info.voids[o][s] and not info.voids[o][TRUMP] for o in opps)
            if not ruff_risk:
                return c
        side = [c for c in legal if not ctx.is_trump[c]]
        if side:
            return min(side, key=lambda c: (CARD_POINTS[c], ctx.power[c]))
        return min(legal, key=lambda c: ctx.power[c])

    def _follow(self, info, ctx, legal, unseen):
        seat = info.seat
        pos = len(info.trick)
        best_seat, best = info.trick[0]
        for s, c in info.trick[1:]:
            if ctx.beats(c, best):
                best_seat, best = s, c
        seats_after = [(seat + k) % 4 for k in range(1, 4 - pos)]
        trick_pts = sum(CARD_POINTS[c] for _, c in info.trick)
        winners = [c for c in legal if ctx.beats(c, best)]

        if best_seat == partner_of(seat):
            safe = not self._opponents_can_beat(info, ctx, best, seats_after, unseen)
            if safe:
                # smear points onto partner's trick, but don't waste strong trumps
                side_pts = [c for c in legal if not ctx.is_trump[c] and CARD_POINTS[c] > 0]
                if side_pts:
                    return max(side_pts, key=lambda c: (CARD_POINTS[c], -ctx.power[c]))
                low_tr = [c for c in legal if ctx.is_trump[c] and rank_of(c) in (KING, JACK)
                          and c not in (MATT, HIGH_KONTER, SMALL_KONTER)
                          and ctx.power[c] < ctx.power[ctx.trump_order[0]]]
                if low_tr and pos == 3:
                    return max(low_tr, key=lambda c: CARD_POINTS[c])
            return min(legal, key=lambda c: self._spend_key(ctx, c))

        if winners:
            if pos == 3:
                side_w = [c for c in winners if not ctx.is_trump[c]]
                if side_w:
                    return max(side_w, key=lambda c: CARD_POINTS[c])
                return min(winners, key=lambda c: ctx.power[c])
            safe_w = []
            for c in winners:
                if not self._opponents_can_beat(info, ctx, c, seats_after, [u for u in unseen]):
                    safe_w.append(c)
            if safe_w:
                return min(safe_w, key=lambda c: (1 if ctx.is_trump[c] else 0, ctx.power[c]
                                                  if ctx.is_trump[c] else -CARD_POINTS[c]))
            if trick_pts >= 4:
                return max(winners, key=lambda c: ctx.power[c])
        return min(legal, key=lambda c: self._spend_key(ctx, c))
