import random

import pytest

from konter.cards import (
    TRUMP_CTX, CLUBS, SPADES, HEARTS, DIAMONDS, MATT, HIGH_KONTER, SMALL_KONTER,
    parse_card as P, parse_cards as PS, CARD_POINTS,
)
from konter.engine import (
    Deal, Match, TRUMP_OFFSET, CALL_OFFSET, CALL_NONE, CALL_MATT, CALL_KONTER, CALL_BOTH,
    PHASE_CALL, PHASE_PLAY, PHASE_DONE,
)
from konter.bots import RandomBot, HeuristicBot


def test_deck_points_total_40():
    assert sum(CARD_POINTS) == 40


def test_trump_order_non_clubs():
    for t in (SPADES, HEARTS, DIAMONDS):
        letter = "CSHD"[t]
        expected = PS(f"A{letter} QS QH QD K{letter} J{letter} 10{letter} 9{letter}")
        assert list(TRUMP_CTX[t].trump_order) == expected


def test_trump_order_clubs():
    assert list(TRUMP_CTX[CLUBS].trump_order) == PS("AC QS QH QD KC QC JC 10C 9C")


def test_special_queens_always_trump():
    for t in range(4):
        for q in (MATT, HIGH_KONTER, SMALL_KONTER):
            assert TRUMP_CTX[t].is_trump[q]


def test_plain_order_and_beats():
    ctx = TRUMP_CTX[CLUBS]
    assert ctx.beats(P("AH"), P("KH"))
    assert not ctx.beats(P("AD"), P("9H"))      # off-suit can't win
    assert ctx.beats(P("9C"), P("AH"))          # any trump beats plain
    assert ctx.beats(P("QD"), P("KC"))          # small konter > trump king
    assert ctx.beats(P("AC"), P("QS"))          # trump ace > matt
    assert not ctx.beats(P("KH"), P("QH"))      # QH is trump here (high konter)


def test_follow_rules_queen_not_suit():
    ctx = TRUMP_CTX[CLUBS]
    # hearts led, my only "heart" is the High Konter -> it's trump, so I'm void in hearts
    hand = PS("QH 9S 10D")
    assert sorted(ctx.legal_cards(hand, P("AH"))) == sorted(hand)


def test_follow_suit_or_trump():
    ctx = TRUMP_CTX[CLUBS]
    hand = PS("KH 9H 9C AS")
    legal = ctx.legal_cards(hand, P("AH"))
    assert sorted(legal) == sorted(PS("KH 9H 9C"))   # follow or trump, not spades


def test_trump_led_must_follow_trump():
    ctx = TRUMP_CTX[HEARTS]
    hand = PS("QS AC 9D")       # matt is trump
    assert ctx.legal_cards(hand, P("9H")) == [P("QS")]
    hand2 = PS("AC 9D")
    assert sorted(ctx.legal_cards(hand2, P("9H"))) == sorted(hand2)


def _play_out(d, bots=None, rng=None):
    rng = rng or random.Random(0)
    while not d.done:
        if bots:
            a = bots[d.current].act(d.info(d.current))
        else:
            a = rng.choice(d.legal_actions())
        d.step(a)


def test_random_deals_consistent():
    rng = random.Random(1)
    for i in range(500):
        d = Deal(rng.randrange(4), rng)
        _play_out(d, rng=rng)
        r = d.result
        assert sum(r.team_points) == 40
        assert sum(r.team_tricks) == 6
        assert all(len(h) == 0 for h in d.hands)


def test_heuristic_bots_play_legally():
    rng = random.Random(2)
    bots = [HeuristicBot(), RandomBot(1), HeuristicBot(), RandomBot(2)]
    for _ in range(300):
        d = Deal(rng.randrange(4), rng)
        _play_out(d, bots=bots)


def make_deal(dealer, hands_str):
    return Deal(dealer, hands=[PS(h) for h in hands_str])


def test_deal_order_and_trump_phase():
    rng = random.Random(5)
    d = Deal(2, rng)
    assert d.chooser == 3 and d.current == 3
    assert all(len(h) == 3 for h in d.hands)
    d.step(TRUMP_OFFSET + HEARTS)
    assert all(len(h) == 6 for h in d.hands)
    assert d.current == 3  # chooser leads trick 1


def test_calls_and_scoring_trump_team_loses():
    # dealer 3 -> chooser 0 (team 0). Seat 1 holds Matt + both Konter.
    hands = [
        "9C 10C JC 9D 10D JD",
        "QS QH QD AC AH AS",
        "9H 10H JH 9S 10S JS",
        "KC KH KS KD QC AD",
    ]
    d = make_deal(3, hands)
    assert d.chooser == 0
    d.step(TRUMP_OFFSET + CLUBS)
    assert d.phase == PHASE_PLAY and d.current == 0
    d.step(P("9C"))
    assert d.phase == PHASE_CALL and d.current == 1
    assert sorted(a - CALL_OFFSET for a in d.legal_actions()) == [CALL_NONE, CALL_MATT, CALL_KONTER, CALL_BOTH]
    d.step(CALL_OFFSET + CALL_BOTH)
    assert d.matt_caller == 1 and d.konter_caller == 1
    rng = random.Random(0)
    _play_out(d, rng=rng)
    r = d.result
    assert r.trump_team == 0
    if r.winner == 1:
        extra = 1 if r.all_tricks else 0
        assert r.value == 3 + extra
        assert r.score_delta == [r.value, -r.value]


def test_call_only_in_first_trick():
    hands = [
        "QS 10C JC 9D 10D JD",
        "9S QH QD AC AH AS",
        "9H 10H JH KS 10S JS",
        "KC KH 9C KD QC AD",
    ]
    d = make_deal(3, hands)
    d.step(TRUMP_OFFSET + DIAMONDS)
    assert d.phase == PHASE_CALL and d.current == 0  # chooser holds Matt
    d.step(CALL_OFFSET + CALL_NONE)
    assert d.phase == PHASE_PLAY
    d.step(P("10C"))
    assert d.phase == PHASE_CALL and d.current == 1
    d.step(CALL_OFFSET + CALL_KONTER)
    _play_out(d)
    assert d.matt_caller is None and d.konter_caller == 1


def test_draw_scoring():
    # construct a result manually via _finish
    d = Deal(0, random.Random(0))
    d.step(TRUMP_OFFSET + CLUBS)
    d.team_points = [20, 20]
    d.team_tricks = [3, 3]
    d.matt_caller = 1
    d._finish()
    r = d.result
    assert r.winner is None
    tp = d.trump_team
    assert r.score_delta[tp] == 1 and r.score_delta[1 - tp] == 0


def test_scoring_trump_team_wins_all_tricks():
    d = Deal(0, random.Random(0))
    d.step(TRUMP_OFFSET + CLUBS)
    tp = d.trump_team
    d.team_points = [0, 0]
    d.team_points[tp] = 40
    d.team_tricks = [0, 0]
    d.team_tricks[tp] = 6
    d.matt_caller = 0
    d._finish()
    r = d.result
    assert r.winner == tp and r.value == 3
    assert r.score_delta[tp] == -3 and r.score_delta[1 - tp] == 0


def test_match_runs_to_end_and_dealer_rotation():
    rng = random.Random(3)
    m = Match(rng, first_dealer=0, record=False)
    bots = [HeuristicBot()] * 4
    prev_chooser = None
    while not m.finished:
        d = m.new_deal()
        if prev_chooser is not None:
            assert d.dealer == prev_chooser
        _play_out(d, bots=bots)
        m.finish_deal()
        prev_chooser = d.chooser
    assert m.winner in (0, 1)


def test_info_state_hides_other_hands():
    d = Deal(0, random.Random(4))
    info = d.info(2)
    assert info.hand == d.hands[2]
    assert not hasattr(info, "hands")


def _call_decision(scores):
    """Find a deal where the chooser can call both and return the bot decisions."""
    rng = random.Random(0)
    for _ in range(5000):
        d = Deal(0, rng)
        d.match_scores = scores
        d.step(TRUMP_OFFSET + HEARTS)
        if d.phase == PHASE_CALL and len(d.legal_actions()) == 4:
            return d.info(d.current)
    raise AssertionError("no deal found")


def test_match_call_rule():
    from konter.engine import match_call_rule
    from konter.bots import HeuristicBot
    # chooser = seat 1 (team 1)
    info = _call_decision((5, 1))
    assert match_call_rule(info) == CALL_OFFSET + CALL_NONE          # own team at 1: never call
    assert HeuristicBot().act(info) == CALL_OFFSET + CALL_NONE
    info = _call_decision((1, 5))
    assert match_call_rule(info) == CALL_OFFSET + CALL_BOTH          # opponents at 1: call all
    assert HeuristicBot().act(info) == CALL_OFFSET + CALL_BOTH
    info = _call_decision((5, 5))
    assert match_call_rule(info) is None
