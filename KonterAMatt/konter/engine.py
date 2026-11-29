"""Rules engine for Konter & Matt.

Seats 0..3 are arranged clockwise; teams are seats {0,2} (team 0) and {1,3} (team 1).

Terminology (as in the rules text):
  trick  ("round" in the rules)  - each player plays one card
  deal   ("set" in the rules)    - 6 tricks, the whole 24-card deck
  match  ("game" in the rules)   - deals until a team's score reaches 0 (starting at 9)

Action encoding (shared by GUI, bots and RL):
  0..23   play card
  24..27  choose trump suit (24 + suit)
  28..31  call option in trick 1 (28 + CALL_*)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .cards import (
    TRUMP_CTX, MATT, HIGH_KONTER, SMALL_KONTER, CARD_POINTS, TRUMP, sort_hand,
)

PLAY_OFFSET = 0
TRUMP_OFFSET = 24
CALL_OFFSET = 28
NUM_ACTIONS = 32

CALL_NONE, CALL_MATT, CALL_KONTER, CALL_BOTH = range(4)

PHASE_TRUMP, PHASE_CALL, PHASE_PLAY, PHASE_DONE = "trump", "call", "play", "done"

START_SCORE = 9
TRICKS_PER_DEAL = 6


def team_of(seat: int) -> int:
    return seat % 2


def partner_of(seat: int) -> int:
    return (seat + 2) % 4


@dataclass
class DealResult:
    team_points: list[int]
    team_tricks: list[int]
    trump_team: int
    winner: int | None            # None = draw (20:20)
    value: int                    # how far the winner's score is reduced
    score_delta: list[int]        # change applied to each team's match score
    matt_called: bool
    konter_called: bool
    all_tricks: bool

    def reward(self, team: int) -> float:
        """Zero-sum reward for RL: own score reduction plus opponent score increase."""
        return float(self.score_delta[1 - team] - self.score_delta[team])

    def to_dict(self) -> dict:
        return dict(team_points=self.team_points, team_tricks=self.team_tricks,
                    trump_team=self.trump_team, winner=self.winner, value=self.value,
                    score_delta=self.score_delta, matt_called=self.matt_called,
                    konter_called=self.konter_called, all_tricks=self.all_tricks)


class Deal:
    """One deal (6 tricks)."""

    def __init__(self, dealer: int, rng: random.Random | None = None,
                 hands: list[list[int]] | None = None, record: bool = False):
        """`hands[seat]` = 6 cards, the first 3 are the ones dealt in the first pass."""
        self.dealer = dealer
        self.chooser = (dealer + 1) % 4
        if hands is None:
            rng = rng or random.Random()
            deck = list(range(24))
            rng.shuffle(deck)
            # deal clockwise starting left of the dealer, 3 cards each, twice
            hands = [[] for _ in range(4)]
            for p in range(2):
                for i in range(4):
                    seat = (dealer + 1 + i) % 4
                    start = p * 12 + i * 3
                    hands[seat].extend(deck[start:start + 3])
        self.full_hands = [list(h) for h in hands]
        self.hands: list[list[int]] = [list(h[:3]) for h in hands]  # second packet after trump choice
        self.trump: int | None = None
        self.ctx = None
        self.phase = PHASE_TRUMP
        self.current = self.chooser
        self.trick: list[tuple[int, int]] = []          # (seat, card) of the trick in progress
        self.trick_no = 0
        self.leader = self.chooser
        self.history: list[tuple[int, list[tuple[int, int]], int]] = []  # (leader, plays, winner)
        self.played = [False] * 24
        self.played_by: list[list[int]] = [[] for _ in range(4)]
        self.matt_caller: int | None = None
        self.konter_caller: int | None = None
        self.call_decided = [False] * 4
        # voids[seat][eff_suit] -> seat is known to have no card of that effective suit
        self.voids = [[False] * 5 for _ in range(4)]
        self.team_points = [0, 0]
        self.team_tricks = [0, 0]
        self.result: DealResult | None = None
        self.match_scores: tuple[int, int] | None = None   # set by Match (match context)
        self.record = record
        self.log: list[dict] = []
        if record:
            self.log.append(dict(type="deal_start", dealer=dealer, chooser=self.chooser))

    # ------------------------------------------------------------------ queries
    @property
    def done(self) -> bool:
        return self.phase == PHASE_DONE

    @property
    def trump_team(self) -> int:
        return team_of(self.chooser)

    def call_options(self, seat: int) -> list[int]:
        hand = self.hands[seat]
        matt = MATT in hand
        konter = HIGH_KONTER in hand and SMALL_KONTER in hand
        opts = [CALL_NONE]
        if matt:
            opts.append(CALL_MATT)
        if konter:
            opts.append(CALL_KONTER)
        if matt and konter:
            opts.append(CALL_BOTH)
        return opts

    def legal_actions(self) -> list[int]:
        if self.phase == PHASE_PLAY:
            led = self.trick[0][1] if self.trick else None
            return self.ctx.legal_cards(self.hands[self.current], led)
        if self.phase == PHASE_TRUMP:
            return [TRUMP_OFFSET + s for s in range(4)]
        if self.phase == PHASE_CALL:
            return [CALL_OFFSET + o for o in self.call_options(self.current)]
        return []

    def current_winner(self) -> tuple[int, int] | None:
        """(seat, card) currently winning the trick in progress."""
        if not self.trick:
            return None
        best = self.trick[0]
        for sc in self.trick[1:]:
            if self.ctx.beats(sc[1], best[1]):
                best = sc
        return best

    # ------------------------------------------------------------------ actions
    def step(self, action: int) -> None:
        if self.phase == PHASE_DONE:
            raise ValueError("deal is finished")
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action} in phase {self.phase}")
        seat = self.current
        if self.phase == PHASE_TRUMP:
            self.trump = action - TRUMP_OFFSET
            self.ctx = TRUMP_CTX[self.trump]
            if self.record:
                self.log.append(dict(type="trump", seat=seat, suit=self.trump))
            for s in range(4):
                self.hands[s] = list(self.full_hands[s])
            if self.record:
                self.log.append(dict(type="deal_rest"))
            self._enter_turn(self.chooser)
        elif self.phase == PHASE_CALL:
            opt = action - CALL_OFFSET
            self.call_decided[seat] = True
            if opt in (CALL_MATT, CALL_BOTH):
                self.matt_caller = seat
            if opt in (CALL_KONTER, CALL_BOTH):
                self.konter_caller = seat
            if self.record:
                self.log.append(dict(type="call", seat=seat, call=opt))
            self.phase = PHASE_PLAY
        else:
            self._play(seat, action)

    def _enter_turn(self, seat: int) -> None:
        self.current = seat
        if self.trick_no == 0 and not self.call_decided[seat]:
            if len(self.call_options(seat)) > 1:
                self.phase = PHASE_CALL
                return
            self.call_decided[seat] = True
        self.phase = PHASE_PLAY

    def _play(self, seat: int, c: int) -> None:
        ctx = self.ctx
        if self.trick:
            led = ctx.eff_suit[self.trick[0][1]]
            if ctx.eff_suit[c] != led:
                if led == TRUMP:
                    self.voids[seat][TRUMP] = True
                elif not ctx.is_trump[c]:
                    # neither followed nor trumped: void in the led suit. Nothing is known about
                    # trumps - without the led suit any card may be played, trumps or not.
                    self.voids[seat][led] = True
                # trumped instead of following: allowed even when holding the suit -> no info
        self.hands[seat].remove(c)
        self.played[c] = True
        self.played_by[seat].append(c)
        self.trick.append((seat, c))
        if self.record:
            self.log.append(dict(type="play", seat=seat, card=c))
        if len(self.trick) < 4:
            self._enter_turn((seat + 1) % 4)
            return
        # trick complete
        cards = [x[1] for x in self.trick]
        winner = self.trick[ctx.trick_winner_index(cards)][0]
        pts = sum(CARD_POINTS[x] for x in cards)
        self.team_points[team_of(winner)] += pts
        self.team_tricks[team_of(winner)] += 1
        self.history.append((self.leader, list(self.trick), winner))
        if self.record:
            self.log.append(dict(type="trick", winner=winner, points=pts,
                                 cards=[[s, x] for s, x in self.trick]))
        self.trick = []
        self.trick_no += 1
        self.leader = winner
        if self.trick_no == TRICKS_PER_DEAL:
            self._finish()
        else:
            self._enter_turn(winner)

    def _finish(self) -> None:
        self.phase = PHASE_DONE
        tp = self.trump_team
        matt = self.matt_caller is not None
        konter = self.konter_caller is not None
        delta = [0, 0]
        if self.team_points[0] == self.team_points[1]:
            # 20:20 -> trump team loses exactly one point (score +1), calls are ignored
            winner, value, all_tricks = None, 1, False
            delta[tp] = 1
        else:
            winner = 0 if self.team_points[0] > self.team_points[1] else 1
            all_tricks = self.team_tricks[winner] == TRICKS_PER_DEAL
            value = 1 + int(matt) + int(konter) + int(all_tricks)
            delta[winner] = -value
            if winner != tp:
                delta[tp] = value
        self.result = DealResult(list(self.team_points), list(self.team_tricks), tp, winner,
                                 value, delta, matt, konter, all_tricks)
        if self.record:
            self.log.append(dict(type="deal_end", result=self.result.to_dict()))

    # ------------------------------------------------------------------ views
    def info(self, seat: int) -> "InfoState":
        """Everything `seat` is allowed to know."""
        return InfoState(
            seat=seat, hand=list(self.hands[seat]), phase=self.phase, current=self.current,
            trump=self.trump, chooser=self.chooser, dealer=self.dealer,
            trick=list(self.trick), trick_no=self.trick_no, leader=self.leader,
            history=self.history, played=self.played, played_by=self.played_by,
            matt_caller=self.matt_caller, konter_caller=self.konter_caller,
            voids=self.voids, team_points=list(self.team_points),
            team_tricks=list(self.team_tricks),
            legal=self.legal_actions() if self.current == seat else [],
            match_scores=self.match_scores,
        )


@dataclass
class InfoState:
    seat: int
    hand: list[int]
    phase: str
    current: int
    trump: int | None
    chooser: int
    dealer: int
    trick: list[tuple[int, int]]
    trick_no: int
    leader: int
    history: list
    played: list[bool]
    played_by: list[list[int]]
    matt_caller: int | None
    konter_caller: int | None
    voids: list[list[bool]]
    team_points: list[int]
    team_tricks: list[int]
    legal: list[int] = field(default_factory=list)
    match_scores: tuple[int, int] | None = None   # (team 0, team 1) before this deal

    @property
    def ctx(self):
        return TRUMP_CTX[self.trump] if self.trump is not None else None

    def current_winner(self) -> tuple[int, int] | None:
        if not self.trick:
            return None
        ctx = self.ctx
        best = self.trick[0]
        for sc in self.trick[1:]:
            if ctx.beats(sc[1], best[1]):
                best = sc
        return best

    def unseen(self) -> list[int]:
        """Cards neither in my hand nor played yet (held by the other three players)."""
        mine = set(self.hand)
        return [c for c in range(24) if not self.played[c] and c not in mine]


def match_call_rule(info: "InfoState") -> int | None:
    """Calls that are dictated by the match score (None = no rule applies, decide freely).

    - Own team has only 1 point left: any won deal ends the match anyway, so a call can only
      hurt (it raises what the opponents gain if we lose) -> never call.
    - Opponents have only 1 point left: if they win the deal they win the match regardless,
      so a call can only help us -> call everything we can.
    """
    if info.phase != PHASE_CALL or info.match_scores is None:
        return None
    team = info.seat % 2
    if info.match_scores[team] <= 1:
        return CALL_OFFSET + CALL_NONE
    if info.match_scores[1 - team] <= 1:
        return max(info.legal)   # CALL_BOTH > CALL_KONTER > CALL_MATT > CALL_NONE
    return None


class Match:
    """A full game: deals until one team's score drops to 0 or below."""

    def __init__(self, rng: random.Random | None = None, first_dealer: int | None = None,
                 scores: tuple[int, int] = (START_SCORE, START_SCORE), record: bool = True):
        self.rng = rng or random.Random()
        self.scores = list(scores)
        self.next_dealer = self.rng.randrange(4) if first_dealer is None else first_dealer
        self.deal: Deal | None = None
        self.results: list[DealResult] = []
        self.record = record

    @property
    def finished(self) -> bool:
        return min(self.scores) <= 0

    @property
    def winner(self) -> int | None:
        for t in (0, 1):
            if self.scores[t] <= 0:
                return t
        return None

    def new_deal(self) -> Deal:
        assert not self.finished
        self.deal = Deal(self.next_dealer, self.rng, record=self.record)
        self.deal.match_scores = (self.scores[0], self.scores[1])
        return self.deal

    def finish_deal(self) -> DealResult:
        d = self.deal
        assert d is not None and d.done
        res = d.result
        for t in (0, 1):
            self.scores[t] += res.score_delta[t]
        self.results.append(res)
        # the player who chose trump deals the next deal
        self.next_dealer = d.chooser
        return res


__all__ = [
    "Deal", "Match", "InfoState", "DealResult", "team_of", "partner_of",
    "PLAY_OFFSET", "TRUMP_OFFSET", "CALL_OFFSET", "NUM_ACTIONS",
    "CALL_NONE", "CALL_MATT", "CALL_KONTER", "CALL_BOTH",
    "PHASE_TRUMP", "PHASE_CALL", "PHASE_PLAY", "PHASE_DONE", "sort_hand",
]
