// Konter a Matt – game engine, bots and AI, ported from the Python package `konter`
// (cards.py, engine.py, bots/*, rl/features.py, rl/search.py, rl/belief.py, server/app.py).
// Runs inside a Web Worker (worker.js) so the browser needs no server.
'use strict';

// ================================================================== helpers
function cmpKey(a, b) {             // lexicographic compare of number arrays (Python tuples)
  for (let i = 0; i < a.length; i++) { if (a[i] < b[i]) return -1; if (a[i] > b[i]) return 1; }
  return 0;
}
function maxBy(arr, key) {          // first maximal element, like Python max(key=)
  let best = arr[0], bk = key(best);
  for (let i = 1; i < arr.length; i++) { const k = key(arr[i]); if (cmpKey([].concat(k), [].concat(bk)) > 0) { best = arr[i]; bk = k; } }
  return best;
}
function minBy(arr, key) {
  let best = arr[0], bk = key(best);
  for (let i = 1; i < arr.length; i++) { const k = key(arr[i]); if (cmpKey([].concat(k), [].concat(bk)) < 0) { best = arr[i]; bk = k; } }
  return best;
}
function sortBy(arr, key) { return arr.map((v, i) => [[].concat(key(v)), i, v]).sort((a, b) => cmpKey(a[0], b[0]) || a[1] - b[1]).map((x) => x[2]); }
function argmax(a, off = 0, n = a.length) { let b = 0; for (let i = 1; i < n; i++) if (a[off + i] > a[off + b]) b = i; return b; }

// seeded PRNG (so a game can be restored from seed + moves after a page reload)
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const RNG = {
  random: Math.random,
  shuffle(arr, rnd = Math.random) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; },
  choice(arr, rnd = Math.random) { return arr[Math.floor(rnd() * arr.length)]; },
};

// ================================================================== cards
const CLUBS = 0, SPADES = 1, HEARTS = 2, DIAMONDS = 3;
const NINE = 0, TEN = 1, JACK = 2, QUEEN = 3, KING = 4, ACE = 5;
const RANK_POINTS = [0, 0, 1, 2, 3, 4];
const NUM_CARDS = 24;
const TRUMP = 4;
const card = (s, r) => s * 6 + r;
const suitOf = (c) => Math.floor(c / 6);
const rankOf = (c) => c % 6;
const MATT = card(SPADES, QUEEN), HIGH_KONTER = card(HEARTS, QUEEN), SMALL_KONTER = card(DIAMONDS, QUEEN);
const CARD_POINTS = Array.from({ length: 24 }, (_, c) => RANK_POINTS[c % 6]);
const ALL_CARDS = Array.from({ length: 24 }, (_, c) => c);

class TrumpContext {
  constructor(trumpSuit) {
    this.trump_suit = trumpSuit;
    const order = [card(trumpSuit, ACE), MATT, HIGH_KONTER, SMALL_KONTER, card(trumpSuit, KING)];
    if (trumpSuit === CLUBS) order.push(card(CLUBS, QUEEN));
    order.push(card(trumpSuit, JACK), card(trumpSuit, TEN), card(trumpSuit, NINE));
    this.trump_order = order;
    const n = order.length;
    this.is_trump = new Array(24).fill(false);
    this.eff_suit = new Array(24).fill(0);
    this.power = new Array(24).fill(0);
    for (const c of ALL_CARDS) { this.eff_suit[c] = suitOf(c); this.power[c] = rankOf(c); }
    order.forEach((c, i) => { this.is_trump[c] = true; this.eff_suit[c] = TRUMP; this.power[c] = 100 + (n - i); });
    this.suit_cards = [[], [], [], [], []];
    this.suit_cards[TRUMP] = order.slice();
    for (let s = 0; s < 4; s++) {
      if (s === trumpSuit) continue;
      this.suit_cards[s] = sortBy(ALL_CARDS.filter((c) => suitOf(c) === s && !this.is_trump[c]), (c) => -this.power[c]);
    }
    this.strength = new Array(24).fill(0);
    for (let s = 0; s < 5; s++) {
      const cards = this.suit_cards[s], m = cards.length;
      cards.forEach((c, i) => { this.strength[c] = 1 - i / Math.max(1, m - 1); });
    }
  }
  beats(nw, best) {
    if (this.is_trump[nw]) return !this.is_trump[best] || this.power[nw] > this.power[best];
    if (this.is_trump[best]) return false;
    return this.eff_suit[nw] === this.eff_suit[best] && this.power[nw] > this.power[best];
  }
  legal_cards(hand, led) {
    if (led === null || led === undefined) return hand.slice();
    const l = this.eff_suit[led];
    if (l === TRUMP) { const t = hand.filter((c) => this.is_trump[c]); return t.length ? t : hand.slice(); }
    if (hand.some((c) => this.eff_suit[c] === l)) return hand.filter((c) => this.eff_suit[c] === l || this.is_trump[c]);
    return hand.slice();
  }
  trick_winner_index(cards) {
    let best = 0;
    for (let i = 1; i < cards.length; i++) if (this.beats(cards[i], cards[best])) best = i;
    return best;
  }
}
const TRUMP_CTX = [0, 1, 2, 3].map((s) => new TrumpContext(s));

function sortHand(hand, trump) {
  if (trump === null) return sortBy(hand, (c) => [suitOf(c), -rankOf(c)]);
  const ctx = TRUMP_CTX[trump];
  return sortBy(hand, (c) => [ctx.is_trump[c] ? 0 : 1, ctx.is_trump[c] ? -1 : ctx.eff_suit[c], -ctx.power[c]]);
}

// ================================================================== engine
const TRUMP_OFFSET = 24, CALL_OFFSET = 28;
const CALL_NONE = 0, CALL_MATT = 1, CALL_KONTER = 2, CALL_BOTH = 3;
const PHASE_TRUMP = 'trump', PHASE_CALL = 'call', PHASE_PLAY = 'play', PHASE_DONE = 'done';
const START_SCORE = 9, TRICKS_PER_DEAL = 6;
const teamOf = (s) => s % 2;
const partnerOf = (s) => (s + 2) % 4;
const rewardOf = (res, team) => res.score_delta[1 - team] - res.score_delta[team];

class Deal {
  constructor(dealer, rnd, record = false) {
    if (dealer === undefined) return;   // bare object (search)
    this.dealer = dealer;
    this.chooser = (dealer + 1) % 4;
    const deck = RNG.shuffle(ALL_CARDS.slice(), rnd || Math.random);
    const hands = [[], [], [], []];
    for (let p = 0; p < 2; p++) for (let i = 0; i < 4; i++) {
      const seat = (dealer + 1 + i) % 4, start = p * 12 + i * 3;
      hands[seat].push(...deck.slice(start, start + 3));
    }
    this.full_hands = hands.map((h) => h.slice());
    this.hands = hands.map((h) => h.slice(0, 3));
    this.trump = null; this.ctx = null;
    this.phase = PHASE_TRUMP;
    this.current = this.chooser;
    this.trick = []; this.trick_no = 0; this.leader = this.chooser;
    this.history = [];
    this.played = new Array(24).fill(false);
    this.played_by = [[], [], [], []];
    this.matt_caller = null; this.konter_caller = null;
    this.call_decided = [false, false, false, false];
    this.voids = [0, 1, 2, 3].map(() => [false, false, false, false, false]);
    this.team_points = [0, 0]; this.team_tricks = [0, 0];
    this.result = null; this.match_scores = null;
    this.record = record;
    this.log = [];
    if (record) this.log.push({ type: 'deal_start', dealer, chooser: this.chooser });
  }
  get done() { return this.phase === PHASE_DONE; }
  get trump_team() { return teamOf(this.chooser); }
  call_options(seat) {
    const hand = this.hands[seat];
    const matt = hand.includes(MATT), konter = hand.includes(HIGH_KONTER) && hand.includes(SMALL_KONTER);
    const o = [CALL_NONE];
    if (matt) o.push(CALL_MATT);
    if (konter) o.push(CALL_KONTER);
    if (matt && konter) o.push(CALL_BOTH);
    return o;
  }
  legal_actions() {
    if (this.phase === PHASE_PLAY) return this.ctx.legal_cards(this.hands[this.current], this.trick.length ? this.trick[0][1] : null);
    if (this.phase === PHASE_TRUMP) return [24, 25, 26, 27];
    if (this.phase === PHASE_CALL) return this.call_options(this.current).map((o) => CALL_OFFSET + o);
    return [];
  }
  current_winner() { return currentWinner(this.ctx, this.trick); }
  step(action) {
    if (this.phase === PHASE_DONE) throw new Error('deal is finished');
    if (!this.legal_actions().includes(action)) throw new Error(`illegal action ${action} in phase ${this.phase}`);
    const seat = this.current;
    if (this.phase === PHASE_TRUMP) {
      this.trump = action - TRUMP_OFFSET;
      this.ctx = TRUMP_CTX[this.trump];
      if (this.record) this.log.push({ type: 'trump', seat, suit: this.trump });
      for (let s = 0; s < 4; s++) this.hands[s] = this.full_hands[s].slice();
      if (this.record) this.log.push({ type: 'deal_rest' });
      this._enter_turn(this.chooser);
    } else if (this.phase === PHASE_CALL) {
      const opt = action - CALL_OFFSET;
      this.call_decided[seat] = true;
      if (opt === CALL_MATT || opt === CALL_BOTH) this.matt_caller = seat;
      if (opt === CALL_KONTER || opt === CALL_BOTH) this.konter_caller = seat;
      if (this.record) this.log.push({ type: 'call', seat, call: opt });
      this.phase = PHASE_PLAY;
    } else this._play(seat, action);
  }
  _enter_turn(seat) {
    this.current = seat;
    if (this.trick_no === 0 && !this.call_decided[seat]) {
      if (this.call_options(seat).length > 1) { this.phase = PHASE_CALL; return; }
      this.call_decided[seat] = true;
    }
    this.phase = PHASE_PLAY;
  }
  _play(seat, c) {
    const ctx = this.ctx;
    if (this.trick.length) {
      const led = ctx.eff_suit[this.trick[0][1]];
      if (ctx.eff_suit[c] !== led) {
        if (led === TRUMP) this.voids[seat][TRUMP] = true;
        else if (!ctx.is_trump[c]) this.voids[seat][led] = true;
      }
    }
    const h = this.hands[seat]; h.splice(h.indexOf(c), 1);
    this.played[c] = true;
    this.played_by[seat].push(c);
    this.trick.push([seat, c]);
    if (this.record) this.log.push({ type: 'play', seat, card: c });
    if (this.trick.length < 4) { this._enter_turn((seat + 1) % 4); return; }
    const cards = this.trick.map((x) => x[1]);
    const winner = this.trick[ctx.trick_winner_index(cards)][0];
    const pts = cards.reduce((a, x) => a + CARD_POINTS[x], 0);
    this.team_points[teamOf(winner)] += pts;
    this.team_tricks[teamOf(winner)] += 1;
    this.history.push([this.leader, this.trick.slice(), winner]);
    if (this.record) this.log.push({ type: 'trick', winner, points: pts, cards: this.trick.map(([s, x]) => [s, x]) });
    this.trick = [];
    this.trick_no += 1;
    this.leader = winner;
    if (this.trick_no === TRICKS_PER_DEAL) this._finish(); else this._enter_turn(winner);
  }
  _finish() {
    this.phase = PHASE_DONE;
    const tp = this.trump_team, matt = this.matt_caller !== null, konter = this.konter_caller !== null;
    const delta = [0, 0];
    let winner, value, allTricks;
    if (this.team_points[0] === this.team_points[1]) {
      winner = null; value = 1; allTricks = false; delta[tp] = 1;
    } else {
      winner = this.team_points[0] > this.team_points[1] ? 0 : 1;
      allTricks = this.team_tricks[winner] === TRICKS_PER_DEAL;
      value = 1 + (+matt) + (+konter) + (+allTricks);
      delta[winner] = -value;
      if (winner !== tp) delta[tp] = value;
    }
    this.result = { team_points: this.team_points.slice(), team_tricks: this.team_tricks.slice(), trump_team: tp,
      winner, value, score_delta: delta, matt_called: matt, konter_called: konter, all_tricks: allTricks };
    if (this.record) this.log.push({ type: 'deal_end', result: this.result });
  }
  info(seat) {
    return new InfoState({
      seat, hand: this.hands[seat].slice(), phase: this.phase, current: this.current, trump: this.trump,
      chooser: this.chooser, dealer: this.dealer, trick: this.trick.slice(), trick_no: this.trick_no,
      leader: this.leader, history: this.history, played: this.played, played_by: this.played_by,
      matt_caller: this.matt_caller, konter_caller: this.konter_caller, voids: this.voids,
      team_points: this.team_points.slice(), team_tricks: this.team_tricks.slice(),
      legal: this.current === seat ? this.legal_actions() : [], match_scores: this.match_scores,
    });
  }
}

function currentWinner(ctx, trick) {
  if (!trick.length) return null;
  let best = trick[0];
  for (let i = 1; i < trick.length; i++) if (ctx.beats(trick[i][1], best[1])) best = trick[i];
  return best;
}

class InfoState {
  constructor(o) { Object.assign(this, o); }
  get ctx() { return this.trump !== null ? TRUMP_CTX[this.trump] : null; }
  current_winner() { return currentWinner(this.ctx, this.trick); }
  unseen() { const out = []; for (let c = 0; c < 24; c++) if (!this.played[c] && !this.hand.includes(c)) out.push(c); return out; }
}

function matchCallRule(info) {
  if (info.phase !== PHASE_CALL || !info.match_scores) return null;
  const team = info.seat % 2;
  if (info.match_scores[team] <= 1) return CALL_OFFSET + CALL_NONE;
  if (info.match_scores[1 - team] <= 1) return Math.max(...info.legal);
  return null;
}

class Match {
  constructor(rnd, record = true) {
    this.rnd = rnd;
    this.scores = [START_SCORE, START_SCORE];
    this.next_dealer = Math.floor(rnd() * 4);
    this.deal = null;
    this.record = record;
  }
  get finished() { return Math.min(...this.scores) <= 0; }
  get winner() { for (const t of [0, 1]) if (this.scores[t] <= 0) return t; return null; }
  new_deal() {
    this.deal = new Deal(this.next_dealer, this.rnd, this.record);
    this.deal.match_scores = [this.scores[0], this.scores[1]];
    return this.deal;
  }
  finish_deal() {
    const d = this.deal, r = d.result;
    for (const t of [0, 1]) this.scores[t] += r.score_delta[t];
    this.next_dealer = d.chooser;
    return r;
  }
}

// ================================================================== heuristic bot
function trumpValue(c, trump) {
  const ctx = TRUMP_CTX[trump];
  if (ctx.is_trump[c]) {
    if (c === MATT || (suitOf(c) === trump && rankOf(c) === ACE)) return 5.0;
    if (c === HIGH_KONTER) return 4.5;
    if (c === SMALL_KONTER) return 4.0;
    const r = rankOf(c);
    return r === KING ? 3.0 : r === QUEEN ? 2.5 : r === JACK ? 2.0 : 1.5;
  }
  return rankOf(c) === ACE ? 1.5 : 0.0;
}
const handStrength = (hand, trump) => hand.reduce((a, c) => a + trumpValue(c, trump), 0);

class HeuristicBot {
  constructor(threshold = 14.0) { this.call_threshold = threshold; }
  act(info) {
    if (info.phase === PHASE_TRUMP) return TRUMP_OFFSET + this.chooseTrump(info.hand);
    if (info.phase === PHASE_CALL) {
      const f = matchCallRule(info);
      if (f !== null) return f;
      return CALL_OFFSET + this.chooseCall(info);
    }
    return this.chooseCard(info);
  }
  chooseTrump(hand) {
    return maxBy([0, 1, 2, 3], (s) => [handStrength(hand, s), hand.filter((c) => TRUMP_CTX[s].is_trump[c]).length, -s]);
  }
  chooseCall(info) {
    const opts = info.legal.map((o) => o - CALL_OFFSET);
    let st = handStrength(info.hand, info.trump);
    if (teamOf(info.seat) === teamOf(info.chooser)) st += 1.0;
    if (st < this.call_threshold) return CALL_NONE;
    for (const o of [CALL_BOTH, CALL_MATT, CALL_KONTER]) if (opts.includes(o)) return o;
    return CALL_NONE;
  }
  chooseCard(info) {
    const ctx = info.ctx, legal = info.legal;
    if (legal.length === 1) return legal[0];
    const unseen = info.unseen();
    return info.trick.length ? this._follow(info, ctx, legal, unseen) : this._lead(info, ctx, legal, unseen);
  }
  static spendKey(ctx, c) {
    return [ctx.is_trump[c] ? 1 : 0, ctx.is_trump[c] ? ctx.power[c] : 0, CARD_POINTS[c], ctx.power[c]];
  }
  isBoss(ctx, c, unseen) {
    const s = ctx.eff_suit[c];
    return !unseen.some((u) => ctx.eff_suit[u] === s && ctx.power[u] > ctx.power[c]);
  }
  oppsCanBeat(info, ctx, best, seatsAfter, unseen) {
    const led = ctx.eff_suit[info.trick[0][1]];
    for (const seat of seatsAfter) {
      if (teamOf(seat) === teamOf(info.seat)) continue;
      const v = info.voids[seat];
      for (const u of unseen) {
        if (!ctx.beats(u, best)) continue;
        if (ctx.is_trump[u]) { if (!v[TRUMP]) return true; }
        else if (ctx.eff_suit[u] === led && !v[led]) return true;
      }
    }
    return false;
  }
  _lead(info, ctx, legal, unseen) {
    const trumps = sortBy(legal.filter((c) => ctx.is_trump[c]), (c) => -ctx.power[c]);
    const unseenTr = unseen.filter((u) => ctx.is_trump[u]);
    if (trumps.length && unseenTr.length) {
      if (this.isBoss(ctx, trumps[0], unseen) && trumps.length >= 2) return trumps[0];
      if (trumps.length >= 4) return trumps[trumps.length - 1];
    }
    const opps = [(info.seat + 1) % 4, (info.seat + 3) % 4];
    for (const c of sortBy(legal, (c) => -CARD_POINTS[c])) {
      if (ctx.is_trump[c] || !this.isBoss(ctx, c, unseen)) continue;
      const s = ctx.eff_suit[c];
      if (!opps.some((o) => info.voids[o][s] && !info.voids[o][TRUMP])) return c;
    }
    const side = legal.filter((c) => !ctx.is_trump[c]);
    if (side.length) return minBy(side, (c) => [CARD_POINTS[c], ctx.power[c]]);
    return minBy(legal, (c) => ctx.power[c]);
  }
  _follow(info, ctx, legal, unseen) {
    const seat = info.seat, pos = info.trick.length;
    let [bestSeat, best] = info.trick[0];
    for (const [s, c] of info.trick.slice(1)) if (ctx.beats(c, best)) { bestSeat = s; best = c; }
    const seatsAfter = []; for (let k = 1; k < 4 - pos; k++) seatsAfter.push((seat + k) % 4);
    const trickPts = info.trick.reduce((a, [, c]) => a + CARD_POINTS[c], 0);
    const winners = legal.filter((c) => ctx.beats(c, best));
    const spend = (c) => HeuristicBot.spendKey(ctx, c);
    if (bestSeat === partnerOf(seat)) {
      if (!this.oppsCanBeat(info, ctx, best, seatsAfter, unseen)) {
        const sidePts = legal.filter((c) => !ctx.is_trump[c] && CARD_POINTS[c] > 0);
        if (sidePts.length) return maxBy(sidePts, (c) => [CARD_POINTS[c], -ctx.power[c]]);
        const lowTr = legal.filter((c) => ctx.is_trump[c] && (rankOf(c) === KING || rankOf(c) === JACK)
          && c !== MATT && c !== HIGH_KONTER && c !== SMALL_KONTER && ctx.power[c] < ctx.power[ctx.trump_order[0]]);
        if (lowTr.length && pos === 3) return maxBy(lowTr, (c) => CARD_POINTS[c]);
      }
      return minBy(legal, spend);
    }
    if (winners.length) {
      if (pos === 3) {
        const sideW = winners.filter((c) => !ctx.is_trump[c]);
        if (sideW.length) return maxBy(sideW, (c) => CARD_POINTS[c]);
        return minBy(winners, (c) => ctx.power[c]);
      }
      const safeW = winners.filter((c) => !this.oppsCanBeat(info, ctx, c, seatsAfter, unseen));
      if (safeW.length) return minBy(safeW, (c) => [ctx.is_trump[c] ? 1 : 0, ctx.is_trump[c] ? ctx.power[c] : -CARD_POINTS[c]]);
      if (trickPts >= 4) return maxBy(winners, (c) => ctx.power[c]);
    }
    return minBy(legal, spend);
  }
}

class RandomBot { act(info) { return RNG.choice(info.legal); } }

// ================================================================== features (rl/features.py)
const S_LAYOUT = [['hand', 24], ['played', 96], ['trick', 72], ['trump', 4], ['phase', 3], ['chooser', 4], ['matt', 4],
  ['konter', 4], ['voids', 15], ['trick_no', 6], ['trick_pos', 4], ['score', 4], ['trick_pts', 1], ['trick_winner', 4], ['unseen', 24]];
const A_LAYOUT = [['type', 3], ['card', 24], ['trump', 4], ['call', 4], ['card_feat', 5], ['trump_feat', 3]];
function layout(l) { const o = {}; let off = 0; for (const [n, s] of l) { o[n] = off; off += s; } return [o, off]; }
const [_S, STATE_DIM] = layout(S_LAYOUT);
const [_A, ACTION_DIM] = layout(A_LAYOUT);
const STRAT_STATE_DIM = 22, STRAT_ACTION_DIM = 9;
const INPUT_DIM = STATE_DIM + ACTION_DIM + STRAT_STATE_DIM + STRAT_ACTION_DIM;
const WIN = 21;
const mod4 = (x) => ((x % 4) + 4) % 4;

function encodeState(d, x, o) {   // writes STATE_DIM values into x at offset o
  const seat = d.seat;
  for (const c of d.hand) x[o + _S.hand + c] = 1;
  const inTrick = new Set(d.trick.map((t) => t[1]));
  for (let s = 0; s < 4; s++) {
    const base = o + _S.played + mod4(s - seat) * 24;
    for (const c of d.played_by[s]) if (!inTrick.has(c)) x[base + c] = 1;
  }
  for (const [s, c] of d.trick) { const r = mod4(s - seat); if (r > 0) x[o + _S.trick + (r - 1) * 24 + c] = 1; }
  if (d.trump !== null) x[o + _S.trump + d.trump] = 1;
  x[o + _S.phase + (d.phase === PHASE_TRUMP ? 0 : d.phase === PHASE_CALL ? 1 : 2)] = 1;
  x[o + _S.chooser + mod4(d.chooser - seat)] = 1;
  if (d.matt_caller !== null) x[o + _S.matt + mod4(d.matt_caller - seat)] = 1;
  if (d.konter_caller !== null) x[o + _S.konter + mod4(d.konter_caller - seat)] = 1;
  for (const r of [1, 2, 3]) {
    const v = d.voids[(seat + r) % 4];
    for (let k = 0; k < 5; k++) if (v[k]) x[o + _S.voids + (r - 1) * 5 + k] = 1;
  }
  x[o + _S.trick_no + Math.min(d.trick_no, 5)] = 1;
  x[o + _S.trick_pos + d.trick.length] = 1;
  const my = seat % 2;
  x[o + _S.score] = d.team_points[my] / 40;
  x[o + _S.score + 1] = d.team_points[1 - my] / 40;
  x[o + _S.score + 2] = d.team_tricks[my] / 6;
  x[o + _S.score + 3] = d.team_tricks[1 - my] / 6;
  if (d.trick.length) {
    x[o + _S.trick_pts] = d.trick.reduce((a, [, c]) => a + CARD_POINTS[c], 0) / 20;
    const [ws] = d.current_winner();
    x[o + _S.trick_winner + mod4(ws - seat)] = 1;
  }
  for (let c = 0; c < 24; c++) if (!d.played[c] && !d.hand.includes(c)) x[o + _S.unseen + c] = 1;
}

function encodeStrategyState(d, x, o) {
  const seat = d.seat, my = seat % 2;
  const mine = d.team_points[my], opp = d.team_points[1 - my];
  const trickPts = d.trick.reduce((a, [, c]) => a + CARD_POINTS[c], 0);
  x[o] = Math.max(0, WIN - mine) / WIN;
  x[o + 1] = Math.max(0, WIN - opp) / WIN;
  x[o + 2] = +(mine >= WIN);
  x[o + 3] = +(opp >= WIN);
  x[o + 4] = (40 - mine - opp) / 40;
  x[o + 5] = +(mine + trickPts >= WIN);
  x[o + 6] = +(opp + trickPts >= WIN);
  const unseen = d.unseen();
  x[o + 17] = unseen.reduce((a, c) => a + CARD_POINTS[c], 0) / 40;
  const nAfter = 3 - d.trick.length;
  x[o + 18] = nAfter / 3;
  const after = []; for (let k = 1; k <= nAfter; k++) after.push((seat + k) % 4);
  const oppAfter = after.filter((s) => s % 2 !== my);
  x[o + 19] = oppAfter.length / 2;
  x[o + 20] = oppAfter.reduce((a, s) => a + (d.voids[s][TRUMP] ? 1 : 0), 0) / 2;
  x[o + 21] = +after.some((s) => s % 2 === my);
  if (d.trump === null) return;
  const ctx = d.ctx;
  const unseenTr = unseen.filter((c) => ctx.is_trump[c]);
  const myTr = d.hand.filter((c) => ctx.is_trump[c]);
  let playedTr = 0; for (let c = 0; c < 24; c++) if (d.played[c] && ctx.is_trump[c]) playedTr++;
  x[o + 7] = unseenTr.length / 9;
  x[o + 8] = myTr.length / 6;
  x[o + 9] = playedTr / 9;
  x[o + 10] = unseenTr.length ? Math.max(...unseenTr.map((c) => ctx.strength[c])) : 0;
  if (myTr.length) {
    const top = Math.max(...myTr.map((c) => ctx.power[c]));
    const higher = unseenTr.filter((c) => ctx.power[c] > top).length;
    x[o + 11] = +(higher === 0);
    x[o + 12] = higher / 9;
  }
  for (const c of unseen) { const e = ctx.eff_suit[c]; if (e !== TRUMP) x[o + 13 + e] += 0.2; }
}

// (n, INPUT_DIM) feature matrix, appended to `X` at row offset `row` (Float32Array, zeroed)
function encodeInto(d, actions, X, row) {
  const n = actions.length;
  const D = INPUT_DIM, A0 = STATE_DIM, SS0 = STATE_DIM + ACTION_DIM, SA0 = SS0 + STRAT_STATE_DIM;
  const base = row * D;
  encodeState(d, X, base);
  encodeStrategyState(d, X, base + SS0);
  for (let i = 1; i < n; i++) {
    X.copyWithin(base + i * D, base, base + A0);
    X.copyWithin(base + i * D + SS0, base + SS0, base + SA0);
  }
  const at = (i, k) => base + i * D + A0 + k;
  if (d.phase === PHASE_PLAY) {
    const ctx = d.ctx, best = d.current_winner(), unseen = d.unseen(), cf = _A.card_feat;
    actions.forEach((c, i) => {
      X[at(i, _A.type + 2)] = 1;
      X[at(i, _A.card + c)] = 1;
      X[at(i, cf)] = ctx.is_trump[c] ? 1 : 0;
      X[at(i, cf + 1)] = ctx.strength[c];
      X[at(i, cf + 2)] = CARD_POINTS[c] / 4;
      X[at(i, cf + 3)] = (best === null || ctx.beats(c, best[1])) ? 1 : 0;
      const s = ctx.eff_suit[c];
      X[at(i, cf + 4)] = unseen.some((u) => ctx.eff_suit[u] === s && ctx.power[u] > ctx.power[c]) ? 0 : 1;
    });
  } else if (d.phase === PHASE_TRUMP) {
    actions.forEach((act, i) => {
      const t = act - TRUMP_OFFSET, ctx = TRUMP_CTX[t];
      X[at(i, _A.type)] = 1;
      X[at(i, _A.trump + t)] = 1;
      const tr = d.hand.filter((c) => ctx.is_trump[c]);
      X[at(i, _A.trump_feat)] = tr.length / 3;
      X[at(i, _A.trump_feat + 1)] = tr.reduce((a, c) => a + ctx.strength[c], 0) / 3;
      X[at(i, _A.trump_feat + 2)] = d.hand.some((c) => suitOf(c) === t && rankOf(c) === ACE) ? 1 : 0;
    });
  } else {
    actions.forEach((act, i) => { X[at(i, _A.type + 1)] = 1; X[at(i, _A.call + act - CALL_OFFSET)] = 1; });
    if (d.trump !== null) {
      const ctx = d.ctx, tr = d.hand.filter((c) => ctx.is_trump[c]);
      const f0 = tr.length / 6, f1 = tr.reduce((a, c) => a + ctx.strength[c], 0) / 6;
      for (let i = 0; i < n; i++) { X[at(i, _A.trump_feat)] = f0; X[at(i, _A.trump_feat + 1)] = f1; }
    }
  }
  if (d.phase === PHASE_PLAY) {   // strategy action features
    const ctx = d.ctx, my = d.seat % 2;
    const mine = d.team_points[my], opp = d.team_points[1 - my];
    const trickPts = d.trick.reduce((a, [, c]) => a + CARD_POINTS[c], 0);
    const best = d.current_winner(), unseen = d.unseen(), unseenTr = unseen.filter((u) => ctx.is_trump[u]);
    const last = d.trick.length === 3;
    actions.forEach((c, i) => {
      let wSeat, wCard;
      if (best === null || ctx.beats(c, best[1])) { wSeat = d.seat; wCard = c; } else [wSeat, wCard] = best;
      const ours = wSeat % 2 === my, pts = trickPts + CARD_POINTS[c];
      const threat = last ? 0 : unseen.filter((u) => ctx.beats(u, wCard)).length;
      const o = base + i * D + SA0;
      X[o] = +ours; X[o + 1] = pts / 20; X[o + 2] = threat / 18;
      X[o + 3] = +(ours && threat === 0);
      X[o + 4] = +(ours && threat === 0 && mine + pts >= WIN);
      X[o + 5] = +(!ours && opp + pts >= WIN);
      X[o + 6] = +(ours && mine + pts >= WIN);
      if (ctx.is_trump[c]) X[o + 7] = unseenTr.filter((u) => ctx.power[u] > ctx.power[c]).length / 9;
      X[o + 8] = +(!d.trick.length && ctx.is_trump[c]);
    });
  }
}
function encode(d, actions) { const X = new Float32Array(actions.length * INPUT_DIM); encodeInto(d, actions, X, 0); return X; }

// ================================================================== MLP (weights from the torch checkpoints, fp16)
function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15);
  }
  return out;
}
class MLP {
  constructor(buf, dims) {   // dims: [[in,out],...]; buf: ArrayBuffer of fp16 W(in,out) then b(out) per layer
    const all = f16ToF32(new Uint16Array(buf));
    let off = 0;
    this.layers = dims.map(([i, o]) => {
      const W = all.subarray(off, off + i * o); off += i * o;
      const b = all.subarray(off, off + o); off += o;
      return { i, o, W, b };
    });
  }
  forward(X, n) {   // X: Float32Array (n, in) -> Float32Array (n, out_last)
    let x = X;
    this.layers.forEach((L, li) => {
      const { i: din, o: dout, W, b } = L;
      const y = new Float32Array(n * dout);
      for (let r = 0; r < n; r++) y.set(b, r * dout);
      for (let k = 0; k < din; k++) {
        const wo = k * dout;
        for (let r = 0; r < n; r++) {
          const v = x[r * din + k];
          if (v === 0) continue;
          const yo = r * dout;
          for (let j = 0; j < dout; j++) y[yo + j] += v * W[wo + j];
        }
      }
      if (li < this.layers.length - 1) for (let j = 0; j < y.length; j++) if (y[j] < 0) y[j] = 0;
      x = y;
    });
    return x;
  }
}
const NETS = { q: null, belief: null };
// "Expert": the newly trained network (g3_all, same size as Medium) + its belief network, loaded only when used.
// The wider 4x1024 network (qnet_wide.json, belief_wide.json) is kept in web/ for later but not used.
const NETS_EXPERT = { q: null, belief: null };

// ================================================================== DMC / search bots
class DMCBot {
  constructor(nets = NETS) { this.nets = nets; }
  q_values(info) { return this.nets.q.forward(encode(info, info.legal), info.legal.length); }
  act(info) {
    if (info.legal.length === 1) return info.legal[0];
    const f = matchCallRule(info);
    if (f !== null) return f;
    return info.legal[argmax(this.q_values(info))];
  }
}

// --- belief network (rl/belief.py)
const HIST_DIM = 6 * 4 * 24 + 6 * 4 + 6 * 4;
const BELIEF_IN = STATE_DIM + STRAT_STATE_DIM + HIST_DIM;
function eligibility(info) {
  const me = info.seat, ctx = info.ctx;
  const hidden = new Array(24).fill(false), mask = Array.from({ length: 24 }, () => [false, false, false]);
  const left = [1, 2, 3].map((r) => 6 - info.played_by[(me + r) % 4].length);
  const forced = {};
  if (info.matt_caller !== null && info.matt_caller !== me) forced[MATT] = mod4(info.matt_caller - me);
  if (info.konter_caller !== null && info.konter_caller !== me) forced[HIGH_KONTER] = forced[SMALL_KONTER] = mod4(info.konter_caller - me);
  for (const c of info.unseen()) {
    hidden[c] = true;
    if (c in forced) { mask[c][forced[c] - 1] = true; continue; }
    for (const r of [1, 2, 3]) {
      const s = (me + r) % 4;
      if (left[r - 1] > 0 && !info.voids[s][ctx.eff_suit[c]]) mask[c][r - 1] = true;
    }
  }
  return [hidden, mask];
}
function encodeBelief(info) {
  const me = info.seat, x = new Float32Array(BELIEF_IN);
  encodeState(info, x, 0);
  encodeStrategyState(info, x, STATE_DIM);
  const h = STATE_DIM + STRAT_STATE_DIM;
  const tricks = info.history.map((t) => t.slice());
  if (info.trick.length) tricks.push([info.leader, info.trick, null]);
  const leadOff = 6 * 4 * 24, winOff = leadOff + 24;
  tricks.slice(0, 6).forEach(([leader, plays, winner], t) => {
    for (const [s, c] of plays) x[h + (t * 4 + mod4(s - me)) * 24 + c] = 1;
    x[h + leadOff + t * 4 + mod4(leader - me)] = 1;
    if (winner !== null) x[h + winOff + t * 4 + mod4(winner - me)] = 1;
  });
  return x;
}
function cardProbs(info, belief = NETS.belief) {   // probs[card][absolute seat]
  const [hidden, mask] = eligibility(info);
  const logits = belief.forward(encodeBelief(info), 1);
  const out = Array.from({ length: 24 }, () => [0, 0, 0, 0]);
  for (let c = 0; c < 24; c++) {
    if (!hidden[c]) continue;
    const l = [0, 1, 2].map((k) => (mask[c][k] ? logits[c * 3 + k] : -1e4));
    const m = Math.max(...l), e = l.map((v) => Math.exp(v - m)), z = e[0] + e[1] + e[2];
    for (const r of [1, 2, 3]) out[c][(info.seat + r) % 4] = e[r - 1] / z;
  }
  return out;
}

// --- determinized search (rl/search.py)
function sampleWorld(info, rnd, probs) {
  const me = info.seat, ctx = info.ctx;
  const others = [0, 1, 2, 3].filter((s) => s !== me);
  const need = {}, hands = {};
  for (const s of others) { need[s] = 6 - info.played_by[s].length; hands[s] = []; }
  const forced = {};
  if (info.matt_caller !== null && info.matt_caller !== me) forced[MATT] = info.matt_caller;
  if (info.konter_caller !== null && info.konter_caller !== me) forced[HIGH_KONTER] = forced[SMALL_KONTER] = info.konter_caller;
  let free = [];
  for (const c of info.unseen()) { if (c in forced) hands[forced[c]].push(c); else free.push(c); }
  if (others.some((s) => hands[s].length > need[s])) return null;
  const elig = {};
  for (const c of free) elig[c] = others.filter((s) => !info.voids[s][ctx.eff_suit[c]]);
  RNG.shuffle(free, rnd);
  free = sortBy(free, (c) => elig[c].length);
  let budget = 20000;   // guard against pathological backtracking
  const place = (i) => {
    if (i === free.length) return true;
    if (--budget < 0) return false;
    const c = free[i];
    let seats = elig[c].filter((s) => hands[s].length < need[s]);
    if (!probs) RNG.shuffle(seats, rnd);
    else seats = sortBy(seats, (s) => -(rnd() ** (1 / Math.max(probs[c][s], 0.01))));
    for (const s of seats) {
      hands[s].push(c);
      if (place(i + 1)) return true;
      hands[s].pop();
    }
    return false;
  };
  if (!place(0)) return null;
  const out = [[], [], [], []];
  out[me] = info.hand.slice();
  for (const s of others) out[s] = hands[s];
  return out;
}

function dealFromWorld(info, hands) {
  const d = new Deal();
  d.dealer = info.dealer; d.chooser = info.chooser;
  d.full_hands = hands.map((h) => h.slice());
  d.hands = hands.map((h) => h.slice());
  d.trump = info.trump; d.ctx = TRUMP_CTX[info.trump];
  d.phase = info.phase; d.current = info.current;
  d.trick = info.trick.map((t) => t.slice());
  d.trick_no = info.trick_no; d.leader = info.leader;
  d.history = info.history.slice();
  d.played = info.played.slice();
  d.played_by = info.played_by.map((x) => x.slice());
  d.matt_caller = info.matt_caller; d.konter_caller = info.konter_caller;
  d.call_decided = [0, 1, 2, 3].map((s) => info.trick_no > 0 || info.played_by[s].length > 0);
  if (info.phase === PHASE_PLAY) d.call_decided[info.current] = true;
  d.voids = info.voids.map((v) => v.slice());
  d.team_points = info.team_points.slice(); d.team_tricks = info.team_tricks.slice();
  d.result = null; d.match_scores = info.match_scores;
  d.record = false; d.log = [];
  return d;
}

function rollout(deals, qnet = NETS.q) {
  let active = deals.filter((d) => !d.done);
  while (active.length) {
    const todo = [], legals = [];
    let rows = 0;
    for (const d of active) {
      let legal = d.legal_actions();
      while (legal.length === 1) { d.step(legal[0]); if (d.done) break; legal = d.legal_actions(); }
      if (d.done) continue;
      todo.push(d); legals.push(legal); rows += legal.length;
    }
    if (!todo.length) break;
    const X = new Float32Array(rows * INPUT_DIM);
    let r = 0;
    todo.forEach((d, k) => { encodeInto(d.info(d.current), legals[k], X, r); r += legals[k].length; });
    const q = qnet.forward(X, rows);
    let off = 0;
    todo.forEach((d, k) => { const n = legals[k].length; d.step(legals[k][argmax(q, off, n)]); off += n; });
    active = todo.filter((d) => !d.done);
  }
}

// ------------------------------------------------------------------ speed measurement
// Every KI+ decision is recorded: how many worlds the search managed within its time budget.
// PERF.game = decisions in real games since the page was opened; runBenchmark() plays one deal
// with four KI+ bots (as in a real game) and reports the same numbers for that deal alone.
const PERF = {
  game: [], sink: null,
  record(m) { (this.sink || this.game).push(m); if (this.game.length > 2000) this.game.shift(); },
};

function perfSummary(moves) {
  const rows = [];
  const line = (label, ms) => {
    if (!ms.length) return;
    const w = ms.map((m) => m.worlds), t = ms.map((m) => m.ms);
    const avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    rows.push({ label, n: ms.length, avgWorlds: avg(w), minWorlds: Math.min(...w), maxWorlds: Math.max(...w),
      avgMs: avg(t), capped: ms.filter((m) => m.capped).length / ms.length,
      worldsPerSec: 1000 * w.reduce((x, y) => x + y, 0) / Math.max(1, t.reduce((x, y) => x + y, 0)) });
  };
  for (let t = 0; t < 6; t++) line(`${t + 1}`, moves.filter((m) => m.trick === t && m.phase === PHASE_PLAY));
  line('call', moves.filter((m) => m.phase === PHASE_CALL));
  line('all', moves);
  return rows;
}

function runBenchmark(deals = 1) {
  const moves = [];
  PERF.sink = moves;
  const t0 = Date.now();
  try {
    for (let k = 0; k < deals; k++) {
      const d = new Deal(k % 4, Math.random);
      d.match_scores = [9, 9];
      const bots = [0, 1, 2, 3].map(() => new SearchBot());
      while (!d.done) d.step(bots[d.current].act(d.info(d.current)));
    }
  } finally { PERF.sink = null; }
  const b = new SearchBot();
  return { rows: perfSummary(moves), seconds: (Date.now() - t0) / 1000, deals,
    budgetMs: b.budgetMs, maxWorlds: b.maxWorlds, priorBonus: b.priorBonus,
    cores: (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || null,
    agent: (typeof navigator !== 'undefined' && navigator.userAgent) || 'node' };
}

class SearchBot extends DMCBot {
  // On a phone the number of sampled worlds is limited by time instead of fixed at 100.
  // priorBonus: the network's own favourite gets this head start (reward units) before the search may
  // override it, so sampling noise cannot pick clearly bad moves in close spots (rl/search.py PRIOR_BONUS).
  constructor(maxWorlds = 100, budgetMs = 2500, mix = 0.25, priorBonus = 0.2, nets = NETS, earlyZ = EARLY_Z) {
    super(nets); this.maxWorlds = maxWorlds; this.budgetMs = budgetMs; this.mix = mix; this.priorBonus = priorBonus;
    this.earlyZ = earlyZ;
  }
  act(info) {
    if (info.legal.length === 1) return info.legal[0];
    const f = matchCallRule(info);
    if (f !== null) return f;
    if (info.phase === PHASE_TRUMP) return super.act(info);
    const legal = info.legal.slice(), team = info.seat % 2;
    const probs = this.nets.belief ? cardProbs(info, this.nets.belief) : null;
    const netPick = argmax(this.q_values(info));
    const total = new Array(legal.length).fill(0);
    const rows = [];                      // per world: reward of every legal move
    const t0 = Date.now();
    let worlds = 0, tries = 0, early = false;
    const BATCH = 6;
    while (tries < this.maxWorlds && (worlds < 6 || Date.now() - t0 < this.budgetMs)) {
      const sims = [], idx = [], start = rows.length;
      for (let b = 0; b < BATCH && tries < this.maxWorlds; b++, tries++) {
        const w = sampleWorld(info, Math.random, probs === null || Math.random() < this.mix ? null : probs);
        if (!w) continue;
        worlds++;
        rows.push(new Array(legal.length).fill(0));
        legal.forEach((a, k) => { const d = dealFromWorld(info, w); d.step(a); sims.push(d); idx.push(k); });
      }
      rollout(sims, this.nets.q);
      sims.forEach((d, i) => {
        const r = d.result;
        const v = rewardOf(r, team) + 0.1 * (r.team_points[team] - r.team_points[1 - team]) / 40;
        total[idx[i]] += v;
        rows[start + Math.floor(i / legal.length)][idx[i]] = v;
      });
      if (this.earlyZ > 0 && worlds >= EARLY_MIN && clearLeader(rows, total, netPick, this.priorBonus, this.earlyZ)) {
        early = true;
        break;
      }
    }
    PERF.record({ trick: info.trick_no, phase: info.phase, worlds, ms: Date.now() - t0,
      capped: tries >= this.maxWorlds, early, budget: this.budgetMs, max: this.maxWorlds });
    if (!worlds) return legal[netPick];
    total[netPick] += this.priorBonus * worlds;   // totals are sums over worlds
    return legal[argmax(total)];
  }
}

// Early stop (rl/search.py early_stop_worlds): the search ends once the leading move (head start
// included) is ahead of every other move by more than z standard errors of the per-world
// difference. Most decisions are clear long before 100 worlds; this roughly halves the battery use.
const EARLY_MIN = 12;
const EARLY_Z = 2;
function clearLeader(rows, total, netPick, bonus, z) {
  const w = rows.length, n = total.length;
  const m = total.map((t, k) => t / w + (k === netPick ? bonus : 0));
  const lead = argmax(m);
  for (let k = 0; k < n; k++) {
    if (k === lead) continue;
    let s = 0, s2 = 0;
    for (const r of rows) { const d = r[lead] - r[k]; s += d; s2 += d * d; }
    const varD = (s2 - s * s / w) / (w - 1);
    const se = Math.sqrt(Math.max(0, varD) / w);
    const gap = m[lead] - m[k];
    if (se === 0 ? gap < 0 : gap <= z * se) return false;
  }
  return true;
}

// ================================================================== session (server/app.py)
const HUMAN = 0;
const BOT_NAMES = ['Jemp', 'Mett', 'Jhang', 'Fränz', 'Pol', 'Néckel', 'Gusty', 'Charel', 'Jos', 'Lull',
  'Pier', 'Mil', 'Tun', 'Jängi', 'Fern', 'Rom', 'Marcel', 'Théid', 'Bob', 'Roby',
  'Mimi', 'Josée', 'Malou', 'Trees', 'Léonie', 'Liss', 'Mariette', 'Jeanny', 'Fernande',
  'Tessy', 'Claudine', 'Monique', 'Marie-Jo', 'Netty', 'Lily', 'Joëlle', 'Sandy', 'Mady'];

class HttpError extends Error { constructor(status, detail) { super(detail); this.status = status; } }

function availableBots() {
  const bots = [];
  if (NETS.q) {
    bots.push({ id: 'expert', label: 'Expert' });   // newest network (g3_all) + search
    bots.push({ id: 'search', label: 'Medium' });   // previous network + search
    bots.push({ id: 'dmc', label: 'Einfach' });     // previous network, no search
  }
  // Rule-based and random bots are no longer offered. They stay in makeBot() so older saved games
  // still load, and the rule bot remains the fallback when the networks cannot be loaded.
  if (!bots.length) bots.push({ id: 'heuristic', label: 'Regelen' });
  return bots;
}
function makeBot(id) {
  if (id === 'heuristic') return new HeuristicBot();
  if (id === 'random') return new RandomBot();
  if (id === 'dmc' && NETS.q) return new DMCBot();
  if (id === 'search' && NETS.q) return new SearchBot();
  if (id === 'expert' && NETS_EXPERT.q) return new SearchBot(100, 2500, 0.25, 0.2, NETS_EXPERT);
  if (id === 'expert' && NETS.q) return new SearchBot();   // expert nets failed to load: normal KI+
  if ((id === 'dmc' || id === 'search' || id === 'expert') && !NETS.q) return new HeuristicBot();   // nets failed to load
  throw new HttpError(400, `unknown bot ${id}`);
}

let _nextSid = 0;
class Session {
  // `save` = {seed, names, partner, opponent, count_yourself, moves:[action | 'n']} (replayable)
  constructor(partnerBot, opponentBot, countYourself, seed, names) {
    this.sid = ++_nextSid;
    this.seed = seed === undefined ? Math.floor(Math.random() * 2 ** 31) : seed;
    this.count_yourself = countYourself;
    this.names = names || ['Du', ...RNG.shuffle(BOT_NAMES.slice()).slice(0, 3)];
    this.match = new Match(mulberry32(this.seed), true);
    const partner = makeBot(partnerBot), opp = makeBot(opponentBot);
    this.bots = { 1: opp, 2: partner, 3: opp };
    this.bot_ids = { partner: partnerBot, opponent: opponentBot };
    this.moves = [];
    this.log_pos = 0;
    this._applied = false;
    this.match.new_deal();
    this.deal_no = 1;
  }
  saveData() {
    return { v: 1, seed: this.seed, names: this.names, partner: this.bot_ids.partner, opponent: this.bot_ids.opponent,
      count_yourself: this.count_yourself, moves: this.moves.slice() };
  }
  static restore(s) {
    const ses = new Session(s.partner, s.opponent, s.count_yourself, s.seed, s.names);
    for (const m of s.moves) {
      if (m === 'n') ses.next_deal([]);
      else { ses.match.deal.step(m); ses.moves.push(m); ses._finish_if_done([]); }
    }
    ses.log_pos = ses.match.deal.log.length;
    return ses;
  }
  snapshot() {
    const m = this.match, d = m.deal;
    const myTurn = d.current === HUMAN && !d.done;
    const hide = this.count_yourself && !d.done;
    let lastTrick = null;
    if (d.history.length) { const [, plays, winner] = d.history[d.history.length - 1]; lastTrick = { cards: plays.map(([s, c]) => [s, c]), winner }; }
    return {
      sid: this.sid, deal_no: this.deal_no, scores: m.scores.slice(), dealer: d.dealer, chooser: d.chooser,
      trump: d.trump, phase: d.phase, current: d.current, hand: sortHand(d.hands[HUMAN], d.trump),
      hand_counts: d.hands.map((h) => h.length), trick: d.trick.map(([s, c]) => [s, c]), last_trick: lastTrick,
      trick_no: d.trick_no, team_points: hide ? null : d.team_points.slice(), count_yourself: this.count_yourself,
      names: this.names, team_tricks: d.team_tricks.slice(), matt_caller: d.matt_caller, konter_caller: d.konter_caller,
      legal: myTurn ? d.legal_actions() : [], playable: myTurn ? this._playable() : [], my_turn: myTurn,
      result: d.result,
      tricks: d.done ? d.history.map(([leader, plays, winner]) => ({ leader, winner, cards: plays.map(([s, c]) => [s, c]),
        points: plays.reduce((a, [, c]) => a + CARD_POINTS[c], 0) })) : null,
      match_finished: d.done && this._applied ? m.finished : false,
      match_winner: d.done && this._applied ? m.winner : null,
      bots: this.bot_ids,
    };
  }
  _playable() {
    const d = this.match.deal;
    if (d.phase !== PHASE_PLAY && d.phase !== PHASE_CALL) return [];
    return d.ctx.legal_cards(d.hands[HUMAN], d.trick.length ? d.trick[0][1] : null);
  }
  _drain(frames) {
    const d = this.match.deal, nw = d.log.slice(this.log_pos);
    this.log_pos = d.log.length;
    if (!nw.length) return;
    const snap = this.snapshot();
    for (const ev of nw) frames.push({ event: ev, state: snap });
  }
  _finish_if_done(frames) {
    if (this.match.deal.done && !this._applied) {
      this.match.finish_deal();
      this._applied = true;
      frames.push({ event: { type: 'score_update' }, state: this.snapshot() });
    }
  }
  _step(a) { this.match.deal.step(a); this.moves.push(a); }
  run_bots(frames, maxSteps = null) {
    const d = this.match.deal;
    this._drain(frames);
    let steps = 0;
    while (!d.done && d.current !== HUMAN && (maxSteps === null || steps < maxSteps)) {
      this._step(this.bots[d.current].act(d.info(d.current)));
      steps++;
      this._drain(frames);
    }
    this._finish_if_done(frames);
  }
  human_action(action, frames) {
    const d = this.match.deal;
    if (d.done || d.current !== HUMAN) throw new HttpError(400, 'not your turn');
    if (d.phase === PHASE_CALL && this._playable().includes(action)) this._step(CALL_OFFSET + CALL_NONE);
    if (!d.legal_actions().includes(action)) throw new HttpError(400, 'illegal action');
    this._step(action);
    this._drain(frames);
    this._finish_if_done(frames);
  }
  next_deal(frames) {
    if (!this.match.deal.done || this.match.finished) throw new HttpError(400, 'deal not finished');
    this.match.new_deal();
    this.moves.push('n');
    this.deal_no += 1;
    this.log_pos = 0;
    this._applied = false;
    this.run_bots(frames, 0);
  }
}

if (typeof module !== 'undefined') {
  module.exports = { Deal, Match, HeuristicBot, RandomBot, DMCBot, SearchBot, Session, NETS, NETS_EXPERT, MLP, encode, encodeBelief,
    cardProbs, TRUMP_CTX, sortHand, INPUT_DIM, BELIEF_IN, mulberry32, PERF, perfSummary, runBenchmark };
}
