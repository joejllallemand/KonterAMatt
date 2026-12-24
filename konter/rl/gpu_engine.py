"""Batched Konter engine on the GPU: thousands of deals advance in lock-step as tensors.

Used for play-outs ("rollouts") of the search, which are ~95% of the cost of an evaluation run on
the CPU. Rules and input encoding follow konter/engine.py and konter/rl/fastfeat.py exactly
(tests/test_gpu_engine.py checks the encoding bit for bit and the play-outs move for move).

Only the call and card-play phases exist here (trump is always chosen before a search starts).
A batch is created from CPU Deal objects (GBatch.from_deals); konter/rl/gpu_search.py replaces the
hidden hands by sampled ones and runs whole searches.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cards import TRUMP_CTX, CARD_POINTS, MATT, HIGH_KONTER, SMALL_KONTER
from ..engine import PHASE_CALL, PHASE_PLAY, CALL_OFFSET
from . import features as _features  # noqa: F401  (must be imported before fastfeat)
from . import fastfeat as FF

PH_CALL, PH_PLAY, PH_DONE = 1, 2, 3
K = 6                    # action slots per deal (max hand size; call options use slots 0..3)
TRUMP = 4
WIN = 21
INPUT_DIM = FF.INPUT_DIM
FIELDS = ("hand", "played_by", "voids", "call_decided", "trick_cards", "trick_len", "trump", "chooser",
          "current", "leader", "trick_no", "phase", "matt_caller", "konter_caller", "team_points",
          "team_tricks")


class Tables:
    """Per-trump card properties as tensors on one device."""
    _cache: dict = {}

    def __new__(cls, device):
        key = str(device)
        if key not in cls._cache:
            t = super().__new__(cls)
            t._build(device)
            cls._cache[key] = t
        return cls._cache[key]

    def _build(self, device):
        ctxs = TRUMP_CTX
        self.is_trump = torch.tensor([[x.is_trump[c] for c in range(24)] for x in ctxs], device=device)
        self.eff = torch.tensor([[x.eff_suit[c] for c in range(24)] for x in ctxs], device=device)
        self.power = torch.tensor([[x.power[c] for c in range(24)] for x in ctxs], device=device)
        self.strength = torch.tensor([[x.strength[c] for c in range(24)] for x in ctxs],
                                     dtype=torch.float64, device=device)
        # beats[t, new, best]
        self.beats = torch.tensor([[[x.beats(n, b) for b in range(24)] for n in range(24)] for x in ctxs],
                                  device=device)
        self.beaten_by = self.beats.transpose(1, 2).contiguous()       # [t, best, new]
        # higher_same[t, c, u]: u is of c's effective suit and stronger
        self.higher_same = torch.tensor([[[x.eff_suit[u] == x.eff_suit[c] and x.power[u] > x.power[c]
                                           for u in range(24)] for c in range(24)] for x in ctxs],
                                        device=device)
        self.plain = torch.stack([self.eff == e for e in range(4)], dim=1)       # [t, e, c]
        self.pts = torch.tensor(CARD_POINTS, device=device)
        self.acc02 = torch.tensor(FF.ACC02, dtype=torch.float64, device=device)
        self.cards = torch.arange(24, device=device)


class GBatch:
    """B deals. Seats are absolute; tensors live on `device`."""

    def __init__(self, B, device):
        self.B, self.device = B, device
        z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=device)
        self.hand = z(B, 4, 24, dt=torch.bool)
        self.played_by = z(B, 4, 24, dt=torch.bool)
        self.voids = z(B, 4, 5, dt=torch.bool)
        self.call_decided = z(B, 4, dt=torch.bool)
        self.trick_cards = torch.full((B, 4), -1, dtype=torch.long, device=device)   # by seat
        self.trick_len = z(B)
        self.trump = z(B)
        self.chooser = z(B)
        self.current = z(B)
        self.leader = z(B)
        self.trick_no = z(B)
        self.phase = z(B)
        self.matt_caller = torch.full((B,), -1, dtype=torch.long, device=device)
        self.konter_caller = torch.full((B,), -1, dtype=torch.long, device=device)
        self.team_points = z(B, 2)
        self.team_tricks = z(B, 2)
        self.T = Tables(device)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_deals(cls, deals, device):
        """Copy CPU Deal objects (in the call or play phase, trump chosen) to the GPU."""
        B = len(deals)
        hand = np.zeros((B, 4, 24), bool)
        played = np.zeros((B, 4, 24), bool)
        voids = np.zeros((B, 4, 5), bool)
        decided = np.zeros((B, 4), bool)
        trick = np.full((B, 4), -1, np.int64)
        sc = np.zeros((B, 13), np.int64)
        for b, d in enumerate(deals):
            for s in range(4):
                hand[b, s, d.hands[s]] = True
                played[b, s, d.played_by[s]] = True
                voids[b, s] = d.voids[s]
                decided[b, s] = d.call_decided[s]
            for s, c in d.trick:
                trick[b, s] = c
            ph = PH_DONE if d.done else (PH_CALL if d.phase == PHASE_CALL else PH_PLAY)
            sc[b] = (len(d.trick), d.trump, d.chooser, d.current, d.leader, d.trick_no, ph,
                     -1 if d.matt_caller is None else d.matt_caller,
                     -1 if d.konter_caller is None else d.konter_caller,
                     d.team_points[0], d.team_points[1], d.team_tricks[0], d.team_tricks[1])
        g = cls(B, device)
        t = lambda a: torch.from_numpy(a).to(device)
        g.hand, g.played_by, g.voids, g.call_decided, g.trick_cards = t(hand), t(played), t(voids), t(decided), t(trick)
        sct = t(sc)
        (g.trick_len, g.trump, g.chooser, g.current, g.leader, g.trick_no, g.phase,
         g.matt_caller, g.konter_caller) = [sct[:, i].clone() for i in range(9)]
        g.team_points = sct[:, 9:11].clone()
        g.team_tricks = sct[:, 11:13].clone()
        return g

    def done(self):
        return self.phase == PH_DONE

    # ------------------------------------------------------------------ legal moves
    def slots(self):
        """(act, valid): per deal K candidate actions (card ids, or CALL_OFFSET + option)."""
        T, B = self.T, self.B
        bi = torch.arange(B, device=self.device)
        cur = self.current
        hand = self.hand[bi, cur]                                         # (B,24)
        t = self.trump
        eff, istr = T.eff[t], T.is_trump[t]
        led = self.trick_cards[bi, self.leader]
        has_led = self.trick_len > 0
        led_eff = eff.gather(1, led.clamp(min=0)[:, None]).squeeze(1)
        trumps = hand & istr
        follow = hand & (eff == led_eff[:, None])
        on_trump = torch.where(trumps.any(1, keepdim=True), trumps, hand)
        on_plain = torch.where(follow.any(1, keepdim=True), follow | trumps, hand)
        legal = torch.where(~has_led[:, None], hand,
                            torch.where((led_eff == TRUMP)[:, None], on_trump, on_plain))
        # hand cards in ascending order -> slots
        key = torch.where(hand, T.cards, 99)
        cards = key.sort(1).values[:, :K]
        valid_play = (cards < 99) & legal.gather(1, cards.clamp(max=23))
        # call options: none, Matt, Konter, both
        matt = hand[:, MATT]
        konter = hand[:, HIGH_KONTER] & hand[:, SMALL_KONTER]
        opt_valid = torch.stack([torch.ones_like(matt), matt, konter, matt & konter], 1)
        call_act = (CALL_OFFSET + torch.arange(K, device=self.device)).expand(B, K)
        call_valid = torch.cat([opt_valid, torch.zeros(B, K - 4, dtype=torch.bool, device=self.device)], 1)
        is_call = (self.phase == PH_CALL)[:, None]
        act = torch.where(is_call, call_act, cards.clamp(max=23))
        valid = torch.where(is_call, call_valid, valid_play) & (self.phase != PH_DONE)[:, None]
        return act, valid

    # ------------------------------------------------------------------ encoding
    def _winner(self):
        """(seat, card) currently winning the trick (valid where trick_len > 0)."""
        T, B = self.T, self.B
        bi = torch.arange(B, device=self.device)
        t = self.trump
        best_seat = self.leader.clone()
        best_card = self.trick_cards[bi, best_seat]
        for p in range(1, 4):
            s = (self.leader + p) % 4
            c = self.trick_cards[bi, s]
            ok = (p < self.trick_len) & T.beats[t, c.clamp(min=0), best_card.clamp(min=0)]
            best_seat = torch.where(ok, s, best_seat)
            best_card = torch.where(ok, c, best_card)
        return best_seat, best_card

    def _encode_state(self):
        """State part of the network input (B, INPUT_DIM) for the current player of every deal.
        Values are computed in double precision and rounded once, like the reference encoder."""
        T, B, dev = self.T, self.B, self.device
        f64 = torch.float64
        bi = torch.arange(B, device=dev)
        cur, t = self.current, self.trump
        my_team = cur % 2
        rel = lambda s: (s - cur) % 4
        seat_r = (cur[:, None] + torch.arange(4, device=dev)) % 4          # (B,4) seat at relative r
        x = torch.zeros(B, INPUT_DIM, device=dev)

        hand = self.hand[bi, cur]
        trick_mask = torch.zeros(B, 24, dtype=torch.bool, device=dev)
        tc = self.trick_cards
        trick_mask.scatter_(1, tc.clamp(min=0), tc >= 0)
        trick_mask[:, 0] = (tc == 0).any(1)          # empty places are clamped to card 0: set it properly
        played_all = self.played_by.any(1)
        x[:, FF.O_HAND:FF.O_HAND + 24] = hand.float()
        pb = self.played_by[bi[:, None], seat_r] & ~trick_mask[:, None, :]    # (B,4,24) by relative seat
        x[:, FF.O_PLAYED:FF.O_PLAYED + 96] = pb.reshape(B, 96).float()
        for r in (1, 2, 3):
            c = tc[bi, seat_r[:, r]]
            row = torch.zeros(B, 24, device=dev)
            row.scatter_(1, c.clamp(min=0)[:, None], (c >= 0).float()[:, None])
            x[:, FF.O_TRICK + (r - 1) * 24:FF.O_TRICK + r * 24] = row
        x[bi, FF.O_TRUMP + t] = 1.0
        x[bi, FF.O_PHASE + torch.where(self.phase == PH_CALL, 1, 2)] = 1.0
        x[bi, FF.O_CHOOSER + rel(self.chooser)] = 1.0
        mc, kc = self.matt_caller, self.konter_caller
        x[bi, FF.O_MATT + rel(mc.clamp(min=0))] += (mc >= 0).float()
        x[bi, FF.O_KONTER + rel(kc.clamp(min=0))] += (kc >= 0).float()
        vo = self.voids[bi[:, None], seat_r[:, 1:]]                        # (B,3,5)
        x[:, FF.O_VOIDS:FF.O_VOIDS + 15] = vo.reshape(B, 15).float()
        x[bi, FF.O_TRICKNO + self.trick_no.clamp(max=5)] = 1.0
        x[bi, FF.O_TRICKPOS + self.trick_len] = 1.0
        unseen = ~(hand | played_all)
        x[:, FF.O_UNSEEN:FF.O_UNSEEN + 24] = unseen.float()
        has_trick = self.trick_len > 0
        w_seat, w_card = self._winner()
        x[bi, FF.O_TWIN + rel(w_seat)] += has_trick.float()
        tp = self.team_points.gather(1, torch.stack([my_team, 1 - my_team], 1))
        tt = self.team_tricks.gather(1, torch.stack([my_team, 1 - my_team], 1))
        mine, opp = tp[:, 0], tp[:, 1]
        x[:, FF.O_SCORE] = mine.to(f64) / 40.0
        x[:, FF.O_SCORE + 1] = opp.to(f64) / 40.0
        x[:, FF.O_SCORE + 2] = tt[:, 0].to(f64) / 6.0
        x[:, FF.O_SCORE + 3] = tt[:, 1].to(f64) / 6.0
        tpts_c = torch.where(tc >= 0, T.pts[tc.clamp(min=0)], 0)
        trick_pts = tpts_c.sum(1)
        x[:, FF.O_TPTS] = torch.where(has_trick, trick_pts.to(f64) / 20.0, torch.zeros_like(mine, dtype=f64))

        # strategy state
        S0 = FF.SS0
        x[:, S0 + 0] = (WIN - mine).clamp(min=0).to(f64) / WIN
        x[:, S0 + 1] = (WIN - opp).clamp(min=0).to(f64) / WIN
        x[:, S0 + 2] = (mine >= WIN).to(f64)
        x[:, S0 + 3] = (opp >= WIN).to(f64)
        x[:, S0 + 4] = (40 - mine - opp).to(f64) / 40.0
        x[:, S0 + 5] = (mine + trick_pts >= WIN).to(f64)
        x[:, S0 + 6] = (opp + trick_pts >= WIN).to(f64)
        x[:, S0 + 17] = (unseen * T.pts).sum(1).to(f64) / 40.0
        n_after = 3 - self.trick_len
        x[:, S0 + 18] = n_after.to(f64) / 3.0
        k1, k3 = n_after >= 1, n_after >= 3
        x[:, S0 + 19] = (k1.to(f64) + k3.to(f64)) / 2.0
        vt1 = self.voids[bi, seat_r[:, 1], TRUMP] & k1
        vt3 = self.voids[bi, seat_r[:, 3], TRUMP] & k3
        x[:, S0 + 20] = (vt1.to(f64) + vt3.to(f64)) / 2.0
        x[:, S0 + 21] = (n_after >= 2).to(f64)
        istr = T.is_trump[t]
        ut = unseen & istr
        my_tr = hand & istr
        x[:, S0 + 7] = ut.sum(1).to(f64) / 9.0
        x[:, S0 + 8] = my_tr.sum(1).to(f64) / 6.0
        x[:, S0 + 9] = (played_all & istr).sum(1).to(f64) / 9.0
        strength = T.strength[t]
        x[:, S0 + 10] = torch.where(ut, strength, torch.zeros_like(strength)).max(1).values
        power = T.power[t]
        top = torch.where(my_tr, power, -1).argmax(1)
        higher = (ut & T.higher_same[t, top]).sum(1)
        has_tr = my_tr.any(1)
        x[:, S0 + 11] = (has_tr & (higher == 0)).to(f64)
        x[:, S0 + 12] = torch.where(has_tr, higher.to(f64) / 9.0, torch.zeros_like(strength[:, 0]))
        kpl = (unseen[:, None, :] & T.plain[t]).sum(2)                    # (B,4)
        x[:, S0 + 13:S0 + 17] = T.acc02[kpl].float()

        return x, dict(hand=hand, unseen=unseen, has_trick=has_trick, w_seat=w_seat, w_card=w_card,
                       mine=mine, opp=opp, trick_pts=trick_pts, my_tr=my_tr, my_team=my_team)

    def encode_rows(self, act, valid):
        """Network inputs of the valid slots only: (deal index, slot index, rows float32)."""
        T, dev, f64 = self.T, self.device, torch.float64
        x, s = self._encode_state()
        b, k = valid.nonzero(as_tuple=True)
        X = x[b]
        M = len(b)
        m = torch.arange(M, device=dev)
        a = act[b, k]
        call = self.phase[b] == PH_CALL
        fcall, fplay = call.float(), (~call).float()
        c = a.clamp(max=23)
        t = self.trump[b]
        ht = s["has_trick"][b]
        mine, opp, my_team = s["mine"][b], s["opp"][b], s["my_team"][b]
        w_card, unseen = s["w_card"][b].clamp(min=0), s["unseen"][b]
        trump_c = T.is_trump[t, c]
        beats_best = ~ht | T.beats[t, c, w_card]
        n_hs = (unseen & T.higher_same[t, c]).sum(1)
        ws = torch.where(beats_best, self.current[b], s["w_seat"][b])
        wc = torch.where(beats_best, c, w_card)
        ours = (ws % 2) == my_team
        pts = s["trick_pts"][b] + T.pts[c]
        threat = torch.where(self.trick_len[b] == 3, 0, (unseen & T.beaten_by[t, wc]).sum(1))
        safe = ours & (threat == 0)
        win_m, win_o = mine + pts >= WIN, opp + pts >= WIN
        X[:, FF.O_TYPE + 2] = fplay
        X[:, FF.O_TYPE + 1] = fcall
        X[m, FF.O_CARD + c] = fplay
        cf = torch.stack([trump_c.to(f64), T.strength[t, c], T.pts[c].to(f64) / 4.0,
                          beats_best.to(f64), (n_hs == 0).to(f64)], 1).float()
        X[:, FF.O_CF:FF.O_CF + 5] = cf * fplay[:, None]
        sa = torch.stack([ours.to(f64), pts.to(f64) / 20.0, threat.to(f64) / 18.0, safe.to(f64),
                          (safe & win_m).to(f64), (~ours & win_o).to(f64), (ours & win_m).to(f64),
                          torch.where(trump_c, n_hs, 0).to(f64) / 9.0, (trump_c & ~ht).to(f64)], 1).float()
        X[:, FF.SA0:FF.SA0 + 9] = sa * fplay[:, None]
        # call options
        X[m, FF.O_CALL + (a - CALL_OFFSET).clamp(0, 3)] = fcall
        my_tr = s["my_tr"]
        st = torch.where(my_tr, T.strength[self.trump], 0.0).sum(1)
        X[:, FF.O_TF] = (my_tr.sum(1).to(f64) / 6.0).float()[b] * fcall
        X[:, FF.O_TF + 1] = (st / 6.0).float()[b] * fcall
        return b, k, X

    def encode(self, act, valid):
        """(B, K, INPUT_DIM) version of encode_rows (tests)."""
        b, k, X = self.encode_rows(act, valid)
        out = torch.zeros(self.B, K, INPUT_DIM, device=self.device)
        out[b, k] = X
        return out

    def take(self, idx):
        """New batch with the deals `idx` (repeats allowed)."""
        g = GBatch.__new__(GBatch)
        g.B, g.device, g.T = len(idx), self.device, self.T
        for name in FIELDS:
            setattr(g, name, getattr(self, name)[idx])
        return g

    # ------------------------------------------------------------------ moves
    def _call_options_n(self, seat):
        bi = torch.arange(self.B, device=self.device)
        h = self.hand[bi, seat]
        matt = h[:, MATT]
        konter = h[:, HIGH_KONTER] & h[:, SMALL_KONTER]
        return 1 + matt.long() + konter.long() + (matt & konter).long()

    def _enter_turn(self, mask, seat):
        bi = torch.arange(self.B, device=self.device)
        self.current = torch.where(mask, seat, self.current)
        first = mask & (self.trick_no == 0) & ~self.call_decided[bi, seat]
        need_call = first & (self._call_options_n(seat) > 1)
        self.call_decided[bi, seat] |= first & ~need_call
        self.phase = torch.where(mask, torch.where(need_call, PH_CALL, PH_PLAY), self.phase)

    def step(self, act):
        """Apply one action per deal (ignored for finished deals)."""
        T, B, dev = self.T, self.B, self.device
        bi = torch.arange(B, device=dev)
        live = self.phase != PH_DONE
        seat = self.current
        # calls
        is_call = live & (self.phase == PH_CALL)
        opt = act - CALL_OFFSET
        self.call_decided[bi, seat] |= is_call
        self.matt_caller = torch.where(is_call & ((opt == 1) | (opt == 3)), seat, self.matt_caller)
        self.konter_caller = torch.where(is_call & ((opt == 2) | (opt == 3)), seat, self.konter_caller)
        self.phase = torch.where(is_call, PH_PLAY, self.phase)
        # card plays
        pl = live & ~is_call
        c = act.clamp(0, 23)
        t = self.trump
        eff, istr = T.eff[t], T.is_trump[t]
        has_led = self.trick_len > 0
        led = self.trick_cards[bi, self.leader].clamp(min=0)
        led_eff = eff.gather(1, led[:, None]).squeeze(1)
        c_eff = eff.gather(1, c[:, None]).squeeze(1)
        c_tr = istr.gather(1, c[:, None]).squeeze(1)
        off = pl & has_led & (c_eff != led_eff)
        void_t = off & (led_eff == TRUMP)
        void_p = off & (led_eff != TRUMP) & ~c_tr
        self.voids[bi, seat, TRUMP] |= void_t
        self.voids[bi, seat, led_eff.clamp(max=4)] |= void_p
        self.hand[bi, seat, c] &= ~pl
        self.played_by[bi, seat, c] |= pl
        self.trick_cards[bi, seat] = torch.where(pl, c, self.trick_cards[bi, seat])
        self.trick_len = self.trick_len + pl.long()
        full = pl & (self.trick_len == 4)
        # trick complete
        w_seat, _ = self._winner()
        tcards = self.trick_cards.clamp(min=0)
        pts = T.pts[tcards].sum(1)
        wt = w_seat % 2
        self.team_points[bi, wt] += torch.where(full, pts, 0)
        self.team_tricks[bi, wt] += full.long()
        self.trick_cards = torch.where(full[:, None], -1, self.trick_cards)
        self.trick_len = torch.where(full, 0, self.trick_len)
        self.trick_no = self.trick_no + full.long()
        self.leader = torch.where(full, w_seat, self.leader)
        ended = full & (self.trick_no == 6)
        self.phase = torch.where(ended, PH_DONE, self.phase)
        self._enter_turn(full & ~ended, w_seat)
        self._enter_turn(pl & ~full, (seat + 1) % 4)

    def rewards(self, team, shaping=0.1):
        """Final reward of `team` (tensor (B,) of 0/1) per deal, like search.search_values."""
        tp, tt = self.team_points, self.team_tricks
        trump_team = self.chooser % 2
        matt = (self.matt_caller >= 0).long()
        konter = (self.konter_caller >= 0).long()
        draw = tp[:, 0] == tp[:, 1]
        winner = (tp[:, 1] > tp[:, 0]).long()
        bi = torch.arange(self.B, device=self.device)
        all_tricks = (tt[bi, winner] == 6).long()
        value = 1 + matt + konter + all_tricks
        delta = torch.zeros(self.B, 2, dtype=torch.long, device=self.device)
        delta[bi, winner] = -value
        lost_trump = winner != trump_team
        delta[bi, trump_team] += torch.where(lost_trump & ~draw, value, 0)
        delta = torch.where(draw[:, None], 0, delta)
        delta[bi, trump_team] += torch.where(draw, 1, 0)
        r = (delta[bi, 1 - team] - delta[bi, team]).double()
        return r + shaping * (tp[bi, team] - tp[bi, 1 - team]).double() / 40.0


@torch.no_grad()
def greedy_actions(model, g: GBatch, max_rows: int = 400_000):
    """The Q-network's move for every deal (forced moves without asking the network)."""
    act, valid = g.slots()
    pick = valid.long().argmax(1)
    need = (valid.sum(1) > 1).nonzero().squeeze(1)
    if len(need):
        sub = g.take(need)
        b, k, X = sub.encode_rows(act[need], valid[need])
        q = torch.full((sub.B, K), -float("inf"), device=g.device)
        for s in range(0, len(b), max_rows):
            e = s + max_rows
            q[b[s:e], k[s:e]] = model(X[s:e]).float().reshape(-1)
        pick[need] = q.argmax(1)
    return act.gather(1, pick[:, None]).squeeze(1)


MAX_STEPS = 40                                       # at most 24 cards + 4 calls


@torch.no_grad()
def rollout(model, g: GBatch):
    """Finish every deal greedily with the Q-network (in place), like search.rollout."""
    for _ in range(MAX_STEPS):
        if not bool((g.phase != PH_DONE).any()):
            return g
        g.step(greedy_actions(model, g))
    raise RuntimeError("play-out did not finish")


@torch.no_grad()
def rollout_rewards(model, g: GBatch, team, shaping: float = 0.1):
    """Finish every deal like rollout() and return the reward of `team` (B,) per deal. Finished
    deals are removed from the batch on the way, so deals of different length can be mixed."""
    out = torch.zeros(g.B, dtype=torch.float64, device=g.device)
    where = torch.arange(g.B, device=g.device)       # original index of every deal still in g
    for _ in range(MAX_STEPS):
        live = g.phase != PH_DONE
        n = int(live.sum())
        if n < 0.8 * g.B:
            fin = (~live).nonzero().squeeze(1)
            out[where[fin]] = g.take(fin).rewards(team[where[fin]], shaping)
            if n == 0:
                return out
            keep = live.nonzero().squeeze(1)
            g, where = g.take(keep), where[keep]
        g.step(greedy_actions(model, g))
    raise RuntimeError("play-out did not finish")
