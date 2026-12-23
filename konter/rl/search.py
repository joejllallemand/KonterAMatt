"""Determinized search ("Perfect Information Monte Carlo") on top of the Q-network.

For a decision of player `me`:
  1. sample N possible distributions of the unseen cards ("worlds") that are consistent with
     everything `me` knows: hand sizes, known voids (failed to follow suit / trump) and the
     queens a player must hold because he called Matt / Konter;
  2. in every world, play every legal action and finish the deal with the Q-network policy
     for all four players (each one only using its own information);
  3. pick the action with the best average final result for `me`'s team.

All rollouts of one decision run in lock-step so every step is one batched network call.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from ..cards import TRUMP_CTX, MATT, HIGH_KONTER, SMALL_KONTER
from ..engine import Deal, InfoState, PHASE_PLAY, PHASE_CALL
from .features import encode


# ------------------------------------------------------------------ world sampling
def sample_world(info: InfoState, rng: random.Random,
                 probs: np.ndarray | None = None) -> list[list[int]] | None:
    """Random full hands for all seats, consistent with `info` (None if impossible).

    `probs[card, seat]` (from the belief network) makes likely owners more likely to be
    drawn; hard constraints (voids, hand sizes, called queens) always hold."""
    me = info.seat
    ctx = info.ctx
    others = [s for s in range(4) if s != me]
    need = {s: 6 - len(info.played_by[s]) for s in others}
    hands = {s: [] for s in others}
    unseen = info.unseen()
    forced = {}
    if info.matt_caller is not None and info.matt_caller != me:
        forced[MATT] = info.matt_caller
    if info.konter_caller is not None and info.konter_caller != me:
        forced[HIGH_KONTER] = info.konter_caller
        forced[SMALL_KONTER] = info.konter_caller
    free = []
    for c in unseen:
        s = forced.get(c)
        if s is not None:
            hands[s].append(c)
        else:
            free.append(c)
    if any(len(hands[s]) > need[s] for s in others):
        return None
    eligible = {c: [s for s in others if not info.voids[s][ctx.eff_suit[c]]] for c in free}
    rng.shuffle(free)
    free.sort(key=lambda c: len(eligible[c]))     # most constrained first

    def place(i: int) -> bool:
        if i == len(free):
            return True
        c = free[i]
        seats = [s for s in eligible[c] if len(hands[s]) < need[s]]
        if probs is None:
            rng.shuffle(seats)
        else:
            # weighted random order (Efraimidis-Spirakis): first seat ~ probs, rest as fallback
            seats.sort(key=lambda s: -rng.random() ** (1.0 / max(probs[c, s], 0.01)))
        for s in seats:
            hands[s].append(c)
            if place(i + 1):
                return True
            hands[s].pop()
        return False

    if not place(0):
        return None
    out = [[] for _ in range(4)]
    out[me] = list(info.hand)
    for s in others:
        out[s] = hands[s]
    return out


def deal_from_world(info: InfoState, hands: list[list[int]]) -> Deal:
    """A playable Deal in exactly the public state of `info`, with the given hidden hands."""
    d = Deal.__new__(Deal)
    d.dealer = info.dealer
    d.chooser = info.chooser
    d.full_hands = [list(h) for h in hands]
    d.hands = [list(h) for h in hands]
    d.trump = info.trump
    d.ctx = TRUMP_CTX[info.trump]
    d.phase = info.phase
    d.current = info.current
    d.trick = list(info.trick)
    d.trick_no = info.trick_no
    d.leader = info.leader
    d.history = list(info.history)
    d.played = list(info.played)
    d.played_by = [list(x) for x in info.played_by]
    d.matt_caller = info.matt_caller
    d.konter_caller = info.konter_caller
    d.call_decided = [info.trick_no > 0 or len(info.played_by[s]) > 0 for s in range(4)]
    if info.phase == PHASE_PLAY:
        d.call_decided[info.current] = True
    d.voids = [list(v) for v in info.voids]
    d.team_points = list(info.team_points)
    d.team_tricks = list(info.team_tricks)
    d.result = None
    d.match_scores = info.match_scores
    d.record = False
    d.log = []
    return d


# ------------------------------------------------------------------ rollouts
@torch.no_grad()
def rollout_reference(model, deals: list[Deal], device: str = "cpu") -> None:
    """Finish all deals greedily with the Q-network (in place)."""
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
            feats.append(encode(d.info(d.current), legal))
            sizes.append(len(legal))
            legals.append(legal)
            todo.append(d)
        if not todo:
            break
        q = model(torch.from_numpy(np.concatenate(feats)).to(device)).float().cpu().numpy()
        off = 0
        for d, n, legal in zip(todo, sizes, legals):
            d.step(legal[int(np.argmax(q[off:off + n]))])
            off += n
        active = [d for d in todo if not d.done]


# Same moves as rollout_reference, encoding straight from the Deal (no InfoState copy).
from .fastfeat import rollout  # noqa: E402


def search_values(model, info: InfoState, n_worlds: int, rng: random.Random,
                  device: str = "cpu", shaping: float = 0.1, belief=None,
                  mix: float = 0.25, per_world: list | None = None
                  ) -> tuple[list[int], np.ndarray, int]:
    """Average final reward (for `info.seat`'s team) of each legal action over sampled worlds.
    With a `belief` network, worlds are drawn according to its card probabilities, except for
    a share `mix` of uniformly random worlds (robustness against unusual players).
    If `per_world` is a list, the (worlds x actions) reward matrix is appended to it."""
    legal = list(info.legal)
    team = info.seat % 2
    probs = None
    if belief is not None:
        from .belief import card_probs
        probs = card_probs(belief, info, device)
    sims, idx = [], []
    worlds = 0
    for _ in range(n_worlds):
        w = sample_world(info, rng, None if probs is None or rng.random() < mix else probs)
        if w is None:
            continue
        worlds += 1
        for k, a in enumerate(legal):
            d = deal_from_world(info, w)
            d.step(a)
            sims.append(d)
            idx.append(k)
    rollout(model, sims, device)
    total = np.zeros(len(legal))
    rewards = []
    for k, d in zip(idx, sims):
        r = d.result
        v = r.reward(team) + shaping * (r.team_points[team] - r.team_points[1 - team]) / 40.0
        total[k] += v
        rewards.append(v)
    if per_world is not None:
        # sims are world-major (each world adds one sim per legal action, in order)
        per_world.append(np.array(rewards, dtype=float).reshape(worlds, len(legal)))
    return legal, total / max(1, worlds), worlds


# The network's own favourite gets this head start (in reward units) before the search may
# override it. Without it, sampling noise lets the search pick clearly bad moves when two
# options are close (e.g. a losing trump instead of a worthless side card): with ~100 worlds
# the noise of a value is ~0.1, as large as typical real differences. 0 = plain search.
PRIOR_BONUS = 0.2


# Early stop: check after EARLY_MIN worlds and then every EARLY_STEP worlds; stop as soon as the
# leading move (bonus included) is ahead of every other move by more than `z` standard errors of
# the per-world difference (the moves are compared in the same worlds, so the difference is much
# less noisy than each value). Saves battery on phones; z = 0 disables it.
EARLY_MIN = 12
EARLY_STEP = 6
EARLY_STATS = {"decisions": 0, "worlds": 0, "full": 0, "rows": 0, "rows_full": 0}


def early_stop_worlds(matrix: np.ndarray, net_pick: int, bonus: float, z: float,
                      w_min: int = EARLY_MIN, step: int = EARLY_STEP) -> int:
    """Number of worlds (prefix of `matrix`, worlds x actions) after which the search stops."""
    worlds = matrix.shape[0]
    if z <= 0 or matrix.shape[1] < 2:
        return worlds
    cum = np.cumsum(matrix, axis=0)
    cum2 = None
    w = w_min
    while w < worlds:
        m = cum[w - 1] / w
        m[net_pick] += bonus
        lead = int(np.argmax(m))
        d = matrix[:w, lead:lead + 1] - matrix[:w]          # per-world difference to the leader
        gap = m[lead] - m                                     # includes the bonus
        se = d.std(axis=0, ddof=1) / np.sqrt(w)
        others = np.arange(matrix.shape[1]) != lead
        if np.all((gap[others] > z * se[others]) | ((se[others] == 0) & (gap[others] >= 0))):
            return w
        w += step
    return worlds


def prune_pick(matrix: np.ndarray, net_pick: int, bonus: float, z: float,
               w_min: int = EARLY_MIN, step: int = EARLY_STEP) -> tuple[int, int]:
    """Drop clearly losing moves early: after `w_min` worlds and then every `step` worlds, a move
    that is behind the leader (bonus included) by more than `z` standard errors of the per-world
    difference is no longer played out. Returns (picked action index, rollouts used), as if the
    search had really stopped playing out the dropped moves."""
    worlds, n = matrix.shape
    active = list(range(n))
    work = 0
    done = 0                                   # worlds played out by all active moves so far
    w = min(w_min, worlds)
    while True:
        work += (w - done) * len(active)
        done = w
        if len(active) == 1 or w >= worlds:
            break
        sub = matrix[:w, active]
        m = sub.mean(axis=0)
        if net_pick in active:
            m[active.index(net_pick)] += bonus
        lead = int(np.argmax(m))
        d = sub[:, lead:lead + 1] - sub
        se = d.std(axis=0, ddof=1) / np.sqrt(w)
        gap = m[lead] - m
        keep = [a for j, a in enumerate(active)
                if j == lead or not (gap[j] > z * se[j] or (se[j] == 0 and gap[j] > 0))]
        active = keep
        w = min(w + step, worlds)
    m = matrix[:done, active].mean(axis=0)
    if net_pick in active:
        m[active.index(net_pick)] += bonus
    return active[int(np.argmax(m))], work


def search_action(model, info: InfoState, n_worlds: int, rng: random.Random,
                  device: str = "cpu", belief=None, mix: float = 0.25,
                  prior_bonus: float = PRIOR_BONUS, record: list | None = None,
                  early_z: float = 0.0, prune_z: float = 0.0,
                  trick1_worlds: int | None = None, search_calls: bool = False) -> int:
    """Search pick. If `record` is a list, a compact description of what other search variants
    (fewer worlds, other bonus values) would have picked is appended (see decision_record).
    With `early_z` > 0 the pick uses only the worlds up to the early stop (see early_stop_worlds;
    all worlds are still computed here, which gives the same picks as really stopping)."""
    if (trick1_worlds is not None and info.trick_no == 0
            and not (search_calls and info.phase == PHASE_CALL)):
        if trick1_worlds <= 0:                 # first trick: the network alone
            with torch.no_grad():
                x = torch.from_numpy(encode(info, list(info.legal))).to(device)
                return info.legal[int(torch.argmax(model(x)))]
        n_worlds = trick1_worlds
    per_world = [] if (record is not None or early_z > 0 or prune_z > 0) else None
    legal, values, worlds = search_values(model, info, n_worlds, rng, device,
                                          belief=belief, mix=mix, per_world=per_world)
    with torch.no_grad():
        x = torch.from_numpy(encode(info, legal)).to(device)
        net_pick = int(torch.argmax(model(x)))
    if worlds == 0:
        return legal[net_pick]
    if prune_z > 0:
        pick, _ = prune_pick(per_world[0], net_pick, prior_bonus, prune_z)
        return legal[pick]
    if early_z > 0:
        used = early_stop_worlds(per_world[0], net_pick, prior_bonus, early_z)
        values = per_world[0][:used].mean(axis=0)
        st = EARLY_STATS
        st["decisions"] += 1
        st["worlds"] += used
        st["full"] += worlds
        st["rows"] += used * len(legal)
        st["rows_full"] += worlds * len(legal)
    values = values.copy()
    values[net_pick] += prior_bonus
    pick = int(np.argmax(values))
    if record is not None:
        record.append(decision_record(info, per_world[0], net_pick, pick))
    return legal[pick]


LOG_WORLDS = (15, 30, 60, 100)
# 1e-9 = plain search, but exact ties go to the network's favourite (separates real overrides
# from tie-breaking between equally good moves)
LOG_BONUSES = (0.0, 1e-9, 0.1, 0.2, 0.3)


def decision_record(info: InfoState, matrix: np.ndarray, net_pick: int, pick: int) -> str:
    """'phase:trick:n_legal:net_pick:actual_pick:W1,W2,..:digits' where digits holds, for every
    world count W (the first W of the sampled worlds) and every bonus in LOG_BONUSES (inner
    loop), the index of the action that variant would have picked."""
    worlds = matrix.shape[0]
    ws = [w for w in LOG_WORLDS if w < worlds] + [worlds]
    cum = np.cumsum(matrix, axis=0)            # sequential, like the running total in search_values
    digits = []
    for w in ws:
        base = cum[w - 1] / w
        for b in LOG_BONUSES:
            v = base.copy()
            v[net_pick] += b
            digits.append(str(int(np.argmax(v))))
    return (f"{info.phase}:{info.trick_no}:{matrix.shape[1]}:{net_pick}:{pick}:"
            f"{','.join(map(str, ws))}:{''.join(digits)}")
