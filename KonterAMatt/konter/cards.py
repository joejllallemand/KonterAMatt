"""Card definitions and trump orderings for Konter & Matt.

Cards are integers 0..23:  card = suit * 6 + rank
  suits: 0 = clubs (Kräiz), 1 = spades (Schëpp), 2 = hearts (Häerz), 3 = diamonds (Karo)
  ranks: 0 = 9, 1 = 10, 2 = Jack, 3 = Queen, 4 = King, 5 = Ace
"""
from __future__ import annotations

CLUBS, SPADES, HEARTS, DIAMONDS = range(4)
NINE, TEN, JACK, QUEEN, KING, ACE = range(6)

SUIT_LETTERS = "CSHD"
SUIT_SYMBOLS = "♣♠♥♦"
RANK_NAMES = ["9", "10", "J", "Q", "K", "A"]
RANK_POINTS = [0, 0, 1, 2, 3, 4]

NUM_CARDS = 24
ALL_CARDS = tuple(range(NUM_CARDS))

# "Effective suit" index used for following rules: 0..3 plain suits, 4 = trump
TRUMP = 4


def card(suit: int, rank: int) -> int:
    return suit * 6 + rank


def suit_of(c: int) -> int:
    return c // 6


def rank_of(c: int) -> int:
    return c % 6


def points(c: int) -> int:
    return RANK_POINTS[c % 6]


MATT = card(SPADES, QUEEN)          # always the 2nd highest trump
HIGH_KONTER = card(HEARTS, QUEEN)   # always the 3rd highest trump
SMALL_KONTER = card(DIAMONDS, QUEEN)  # always the 4th highest trump
SPECIAL_QUEENS = (MATT, HIGH_KONTER, SMALL_KONTER)

CARD_POINTS = tuple(points(c) for c in ALL_CARDS)


def card_name(c: int) -> str:
    return RANK_NAMES[rank_of(c)] + SUIT_SYMBOLS[suit_of(c)]


def parse_card(s: str) -> int:
    """Parse e.g. 'AS', '10H', 'QD', '9C' (rank + suit letter C/S/H/D)."""
    s = s.strip().upper()
    rank_str, suit_ch = s[:-1], s[-1]
    return card(SUIT_LETTERS.index(suit_ch), RANK_NAMES.index(rank_str))


def parse_cards(s: str) -> list[int]:
    return [parse_card(x) for x in s.split()]


class TrumpContext:
    """Precomputed card properties for one choice of trump suit."""

    def __init__(self, trump_suit: int):
        self.trump_suit = trump_suit
        # Trump order from highest to lowest
        order = [card(trump_suit, ACE), MATT, HIGH_KONTER, SMALL_KONTER, card(trump_suit, KING)]
        if trump_suit == CLUBS:
            order.append(card(CLUBS, QUEEN))
        order += [card(trump_suit, JACK), card(trump_suit, TEN), card(trump_suit, NINE)]
        self.trump_order: tuple[int, ...] = tuple(order)
        n = len(order)

        self.is_trump = [False] * NUM_CARDS
        self.eff_suit = [0] * NUM_CARDS
        # power: comparable strength. Trumps 100+, plain cards = rank (only compared within a suit)
        self.power = [0] * NUM_CARDS
        for c in ALL_CARDS:
            self.eff_suit[c] = suit_of(c)
            self.power[c] = rank_of(c)
        for i, c in enumerate(order):
            self.is_trump[c] = True
            self.eff_suit[c] = TRUMP
            self.power[c] = 100 + (n - i)
        # cards of each effective suit, highest first
        self.suit_cards: list[list[int]] = [[] for _ in range(5)]
        self.suit_cards[TRUMP] = list(order)
        for s in range(4):
            if s == trump_suit:
                continue
            self.suit_cards[s] = sorted(
                (c for c in ALL_CARDS if suit_of(c) == s and not self.is_trump[c]),
                key=lambda c: -self.power[c],
            )
        # normalised strength in [0,1] within the card's effective suit (1 = highest)
        self.strength = [0.0] * NUM_CARDS
        for s in range(5):
            cards = self.suit_cards[s]
            m = len(cards)
            for i, c in enumerate(cards):
                self.strength[c] = 1.0 - i / max(1, m - 1)

    def beats(self, new: int, best: int) -> bool:
        """Does `new` beat the currently winning card `best` (best determines led suit context)?

        `best` is either a trump or a card of the led suit, so a non-trump `new` only
        beats it when it is of the same effective suit and higher.
        """
        if self.is_trump[new]:
            return (not self.is_trump[best]) or self.power[new] > self.power[best]
        if self.is_trump[best]:
            return False
        return self.eff_suit[new] == self.eff_suit[best] and self.power[new] > self.power[best]

    def legal_cards(self, hand, led_card: int | None) -> list[int]:
        """Cards from `hand` that may be played given the first card of the trick."""
        if led_card is None:
            return list(hand)
        led = self.eff_suit[led_card]
        if led == TRUMP:
            trumps = [c for c in hand if self.is_trump[c]]
            return trumps if trumps else list(hand)
        follow = [c for c in hand if self.eff_suit[c] == led]
        if follow:
            # follow suit, or play any trump instead
            return [c for c in hand if self.eff_suit[c] == led or self.is_trump[c]]
        return list(hand)

    def trick_winner_index(self, cards: list[int]) -> int:
        best = 0
        for i in range(1, len(cards)):
            if self.beats(cards[i], cards[best]):
                best = i
        return best


TRUMP_CTX = tuple(TrumpContext(s) for s in range(4))


def sort_hand(hand, trump: int | None) -> list[int]:
    """Display order: trumps first (highest first), then plain suits."""
    if trump is None:
        return sorted(hand, key=lambda c: (suit_of(c), -rank_of(c)))
    ctx = TRUMP_CTX[trump]
    return sorted(hand, key=lambda c: (0 if ctx.is_trump[c] else 1,
                                       ctx.eff_suit[c] if not ctx.is_trump[c] else -1,
                                       -ctx.power[c]))
