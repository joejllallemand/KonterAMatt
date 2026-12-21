// Konter a Matt – browser client
const POS = { 0: 'bottom', 1: 'left', 2: 'top', 3: 'right' };
const TRUMP_OFFSET = 24, CALL_OFFSET = 28;

let state = null;
let busy = false;
let speed = 1;
let pendingCenter = null;   // {cards:[[seat,card]], winner}
let holdLastTrick = false;  // keep "Leschte Stéch" unchanged until the trick on the table is closed

const $ = (sel) => document.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms / speed));
const teamOf = (seat) => seat % 2;
const seatName = (s) => (state && state.names ? state.names[s] : T.names[s]);
const hideCounts = () => !!(state && state.count_yourself);

// The game logic runs in a Web Worker (worker.js + engine.js) instead of a Python server;
// api() keeps the old request/response shape so the rest of the client is unchanged.
const SAVE_KEY = 'kum_saved_game';
const worker = new Worker('worker.js');
const pending = new Map();
let reqId = 0;
worker.onmessage = (e) => {
  const { id, ok, data, error } = e.data;
  const p = pending.get(id);
  if (!p) return;
  pending.delete(id);
  if (!ok) { p.reject(new Error(error)); return; }
  if (data && data.save) {
    try { localStorage.setItem(SAVE_KEY, JSON.stringify(data.save)); } catch (err) {}
  }
  p.resolve(data);
};
function api(path, body) {
  return new Promise((resolve, reject) => {
    const id = ++reqId;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, path, body });
  });
}
function loadSaved() {
  try { return JSON.parse(localStorage.getItem(SAVE_KEY) || 'null'); } catch (e) { return null; }
}

// ------------------------------------------------------------------ static labels
function initLabels() {
  document.title = T.title;
  $('#lblUs').textContent = T.us;
  $('#lblThem').textContent = T.them;
  $('#lblTrump').textContent = T.trump + ':';
  $('#lblSpeed').textContent = T.speed;
  $('#btnNew').textContent = T.newGame;
  $('#lblDealInfo').textContent = T.deal;
  $('#lblLastTrick').textContent = T.lastTrick;
  $('#lblLog').textContent = T.log;
  $('#speed').addEventListener('input', (e) => { speed = parseFloat(e.target.value); });
  $('#btnNew').addEventListener('click', showNewGameModal);
  $('#btnLast').textContent = T.lastTrickBtn;
  $('#btnLast').addEventListener('click', showLastTrickModal);
  $('#btnMenu').addEventListener('click', showMenuModal);
  $('#lblDeck').textContent = T.deck;
  const deckSel = $('#deck');
  deckSel.innerHTML = `<option value="classic">${T.deckClassic}</option><option value="simple">${T.deckSimple}</option>`;
  deckSel.value = DECK;
  deckSel.addEventListener('change', (e) => {
    setDeck(e.target.value);
    document.querySelectorAll('#trick .slot').forEach((s) => { s.dataset.card = ''; });
    if (state) renderAll(state);
  });
  preloadCards();
}

// ------------------------------------------------------------------ rendering
function renderAll(st) {
  if (!st) return;
  $('#scoreUs').textContent = st.scores[0];
  $('#scoreThem').textContent = st.scores[1];
  $('#trumpVal').innerHTML = st.trump === null
    ? `<span style="opacity:.6">${T.noTrumpYet}</span>`
    : `${suitIcon(st.trump, 20)} ${T.suits[st.trump]}`;
  renderSeats(st);
  renderHand(st);
  renderCenter(pendingCenter ? pendingCenter.cards : st.trick, pendingCenter ? pendingCenter.winner : null);
  renderPrompt(st);
  renderDealInfo(st);
  renderLastTrick(st);
}

function renderSeats(st) {
  for (let s = 0; s < 4; s++) {
    const seatEl = document.querySelector(`.seat[data-seat="${s}"]`);
    const np = seatEl.querySelector('.nameplate');
    let html = `<span class="dot"></span>${seatName(s)}`;
    if (T.roles[s]) html += ` <span class="role">(${T.roles[s]})</span>`;
    if (st.dealer === s) html += ` <span class="badge">${T.dealer}</span>`;
    if (st.chooser === s) html += ` <span class="badge trump">${T.trumpMaker}</span>`;
    if (st.matt_caller === s && st.konter_caller === s) html += ` <span class="badge call">${T.callNames[3]}</span>`;
    else {
      if (st.matt_caller === s) html += ` <span class="badge call">${T.callNames[1]}</span>`;
      if (st.konter_caller === s) html += ` <span class="badge call">${T.callNames[2]}</span>`;
    }
    np.innerHTML = html;
    np.className = `nameplate team-${teamOf(s)}` + (st.current === s && st.phase !== 'done' ? ' active' : '');
    if (s !== 0) {
      const backs = seatEl.querySelector('.backs');
      const n = st.hand_counts[s];
      if (backs.childElementCount !== n) {
        backs.innerHTML = Array.from({ length: n }, () => `<div class="back">${cardBackSVG()}</div>`).join('');
      }
    }
  }
}

function renderHand(st) {
  const el = $('#hand');
  const canPlay = st.my_turn && (st.phase === 'play' || st.phase === 'call');
  const playable = new Set(canPlay ? (st.playable || st.legal) : []);
  const myPlayTurn = canPlay && !busy;
  el.className = 'hand' + (myPlayTurn ? ' my-turn' : '');
  el.style.setProperty('--n', Math.max(2, st.hand.length));   // phone: overlap depends on card count
  el.innerHTML = '';
  for (const c of st.hand) {
    const d = document.createElement('div');
    d.className = 'card';
    d.title = cardName(c);
    if (st.trump !== null && isTrump(c, st.trump)) d.classList.add('is-trump');
    if (myPlayTurn) d.classList.add(playable.has(c) ? 'playable' : 'disabled');
    d.innerHTML = cardFace(c);
    d.addEventListener('click', () => onCardClick(c));
    el.appendChild(d);
  }
}

function isTrump(c, trump) {
  return c === 9 || c === 15 || c === 21 || Math.floor(c / 6) === trump;
}

function renderCenter(cards, winner, fresh) {
  const trick = $('#trick');
  trick.className = 'trick';
  for (let s = 0; s < 4; s++) {
    const slot = trick.querySelector(`.slot-${s}`);
    const entry = cards.find(([seat]) => seat === s);
    slot.classList.toggle('winner', winner === s);
    if (!entry) { slot.innerHTML = ''; slot.dataset.card = ''; continue; }
    if (slot.dataset.card !== String(entry[1]) || fresh === s) {
      slot.innerHTML = `<div class="${fresh === s ? 'appear' : ''}">${cardFace(entry[1])}</div>`;
      slot.dataset.card = String(entry[1]);
    }
  }
}

function renderPrompt(st) {
  const el = $('#prompt');
  el.innerHTML = '';
  if (busy || st.phase === 'done') return;
  if (!st.my_turn) {
    el.innerHTML = `<span class="msg">${T.waiting(seatName(st.current))}</span>`;
    return;
  }
  if (st.phase === 'trump') {
    el.innerHTML = `<div class="hint">${T.chooseTrumpHint}</div><span class="msg">${T.chooseTrump}:</span>`;
    for (let s = 0; s < 4; s++) {
      const b = document.createElement('button');
      b.className = 'suit-btn';
      b.innerHTML = `${suitIcon(s, 22)} ${T.suits[s]}`;
      b.onclick = () => sendAction(TRUMP_OFFSET + s);
      el.appendChild(b);
    }
  } else if (st.phase === 'call') {
    el.innerHTML = `<div class="hint">${T.callHint}</div><span class="msg">${T.callQ}</span>`;
    for (const a of st.legal) {
      const o = a - CALL_OFFSET;
      const b = document.createElement('button');
      b.className = 'suit-btn call-btn' + (o === 0 ? ' none' : '');
      b.textContent = T.callOpts[o];
      b.onclick = () => sendAction(a);
      el.appendChild(b);
    }
  } else {
    el.innerHTML = `<span class="msg">${T.yourTurn}</span>`;
  }
}

function renderDealInfo(st) {
  $('#lblDealInfo').textContent = `${T.deal} ${st.deal_no}`;
  const pts = st.team_points || [T.hiddenPoints, T.hiddenPoints];
  $('#dealInfo').innerHTML = `
    <div class="info-grid">
      <span></span><span class="h us">${T.us}</span><span class="h them">${T.them}</span>
      <span>${T.points}</span><span>${pts[0]}</span><span>${pts[1]}</span>
      <span>${T.trick}</span><span>${st.team_tricks[0]}</span><span>${st.team_tricks[1]}</span>
      <span>${T.score}</span><span>${st.scores[0]}</span><span>${st.scores[1]}</span>
    </div>
    <div class="mode">${st.count_yourself ? T.countModeOn : T.countModeOff}</div>`;
}

function renderLastTrick(st) {
  if (holdLastTrick) return;
  const el = $('#lastTrick');
  if (!st.last_trick) { el.innerHTML = ''; return; }
  el.innerHTML = st.last_trick.cards.map(([s, c]) =>
    `<div class="mc ${st.last_trick.winner === s ? 'win' : ''}">${cardFace(c)}<div class="who">${seatName(s)}</div></div>`
  ).join('');
}

// Phone: the side panel is hidden, so the button shows the same "last trick" view in a dialog
// (while the 4th card of a trick is still on the table this is still the trick before it).
// Phone: tempo, deck and "new game" live behind the gear button.
function showMenuModal() {
  const sp = $('#speed'), dk = $('#deck');
  openModal(`<h2>${T.settings}</h2>
    <label for="mSpeed">${T.speed}</label>
    <input type="range" id="mSpeed" min="${sp.min}" max="${sp.max}" step="${sp.step}" value="${sp.value}">
    <label for="mDeck">${T.deck}</label>
    <select id="mDeck">${dk.innerHTML}</select>
    <div class="actions"><button class="btn secondary" id="mClose">${T.back}</button>
      <button class="btn" id="mNew">${T.newGame}</button></div>
    <div class="actions"><button class="btn secondary" id="mPerf">${T.perfBtn}</button></div>`);
  $('#mDeck').value = dk.value;
  $('#mSpeed').oninput = (e) => { sp.value = e.target.value; sp.dispatchEvent(new Event('input')); };
  $('#mDeck').onchange = (e) => { dk.value = e.target.value; dk.dispatchEvent(new Event('change')); };
  $('#mClose').onclick = closeModal;
  $('#mNew').onclick = showNewGameModal;
  $('#mPerf').onclick = showPerfModal;
}

// Speed of the KI+ search on this device: one benchmark deal (4x KI+) plus the real games so far.
// The plain-text block is meant to be copied and pasted back to the developer.
function perfTable(rows) {
  const c = T.perfCols;
  const lbl = (l) => (l === 'all' ? 'Ø' : l === 'call' ? T.callNames[2] + '/' + T.callNames[1] : l);
  return `<table class="perf"><tr>${c.map((h) => `<th>${h}</th>`).join('')}</tr>${rows.map((r) =>
    `<tr${r.label === 'all' ? ' class="tot"' : ''}><td>${lbl(r.label)}</td><td>${r.n}</td><td>${r.avgWorlds.toFixed(0)}</td>` +
    `<td>${r.minWorlds}</td><td>${(r.avgMs / 1000).toFixed(1)} s</td><td>${Math.round(100 * r.capped)}%</td></tr>`).join('')}</table>`;
}
function perfText(rows) {
  return rows.map((r) => `${r.label.padEnd(4)} n=${String(r.n).padStart(3)}  worlds avg ${r.avgWorlds.toFixed(1).padStart(5)}` +
    ` min ${String(r.minWorlds).padStart(3)} max ${String(r.maxWorlds).padStart(3)}  ${r.avgMs.toFixed(0).padStart(5)} ms` +
    `  ${r.worldsPerSec.toFixed(1).padStart(5)} worlds/s  capped ${Math.round(100 * r.capped)}%`).join('\n');
}
async function showPerfModal() {
  openModal(`<h2>${T.perfTitle}</h2><p class="muted">${T.perfRunning}</p><div class="spinner">…</div>`);
  let bench, game;
  try { [bench, game] = [await api('/api/bench'), await api('/api/perf')]; }
  catch (e) {
    openModal(`<h2>${T.perfTitle}</h2><p>${e.message}</p><div class="actions"><button class="btn" id="pBack">${T.back}</button></div>`);
    $('#pBack').onclick = closeModal; return;
  }
  const text = [`Konter a Matt KI+ speed test, ${new Date().toISOString()}`,
    `device: ${bench.agent}`, `cores: ${bench.cores}  budget ${bench.budgetMs} ms, max ${bench.maxWorlds} worlds, bonus ${bench.priorBonus}`,
    `benchmark (${bench.deals} deals, 4x KI+, ${bench.seconds.toFixed(0)} s):`, perfText(bench.rows),
    `real games this session:`, game.rows.length ? perfText(game.rows) : '-'].join('\n');
  openModal(`<h2>${T.perfTitle}</h2>
    <h3>${T.perfBench}</h3>${perfTable(bench.rows)}
    <h3>${T.perfGame}</h3>${game.rows.length ? perfTable(game.rows) : `<p class="muted">${T.perfNoGame}</p>`}
    <textarea id="pText" class="perf-text" readonly rows="6">${text}</textarea>
    <div class="actions"><button class="btn secondary" id="pCopy">${T.perfCopy}</button>
      <button class="btn" id="pBack">${T.back}</button></div>`, true);
  $('#pBack').onclick = closeModal;
  $('#pCopy').onclick = async () => {
    const ta = $('#pText');
    try { await navigator.clipboard.writeText(ta.value); }
    catch (e) { ta.select(); try { document.execCommand('copy'); } catch (e2) {} }
    $('#pCopy').textContent = T.perfCopied;
  };
}

function showLastTrickModal() {
  const cards = $('#lastTrick').innerHTML.trim();
  openModal(`<h2>${T.lastTrick}</h2>
    ${cards ? `<div class="mini-trick big-trick">${cards}</div>` : `<p class="muted">${T.noLastTrick}</p>`}
    <div class="actions"><button class="btn" id="btnCloseLast">${T.back}</button></div>`);
  $('#btnCloseLast').onclick = closeModal;
}

function banner(text) {
  const b = $('#banner');
  b.textContent = text;
  b.classList.toggle('show', !!text);
}

// secret = only shown once the deal is over when playing with "Selwer zielen"
function log(text, cls = '', secret = false) {
  const li = document.createElement('li');
  li.textContent = text;
  if (cls) li.className = cls;
  if (secret) li.hidden = true;
  const ol = $('#log');
  ol.appendChild(li);
  ol.parentElement.scrollTop = ol.parentElement.scrollHeight;
}

// ------------------------------------------------------------------ event playback
let playGen = 0;
let cancelContinue = null;

// Resolves on the next click (outside header / dialogs) or Enter / Space.
function waitForContinue() {
  return new Promise((resolve) => {
    const finish = () => {
      document.removeEventListener('pointerdown', onPointer, true);
      document.removeEventListener('keydown', onKey, true);
      cancelContinue = null;
      resolve();
    };
    const onPointer = (e) => {
      if (e.target.closest('header, .overlay')) return;
      e.preventDefault();
      finish();
    };
    const onKey = (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); finish(); }
    };
    document.addEventListener('pointerdown', onPointer, true);
    document.addEventListener('keydown', onKey, true);
    cancelContinue = finish;
  });
}

async function playFrames(frames, finalState) {
  const gen = ++playGen;
  busy = true;
  renderPrompt(state || finalState);
  try {
    for (const f of frames) {
      await handleEvent(f.event, f.state);
      if (gen !== playGen) return;   // a new game was started meanwhile
    }
  } finally {
    if (gen === playGen) {
      holdLastTrick = false;
      busy = false;
      pendingCenter = null;
      state = finalState;
      renderAll(state);
    }
  }
  if (gen === playGen && state.phase === 'done') showDealSummary(state);
}

async function handleEvent(ev, st) {
  switch (ev.type) {
    case 'deal_start':
      holdLastTrick = false;
      pendingCenter = { cards: [], winner: null };
      $('#log').innerHTML = '';
      log(`${T.deal} ${st.deal_no}`, 'sep');
      log(T.dealStart(seatName(ev.dealer)));
      if (st.count_yourself) log(T.logHidden, 'log-note');
      banner(T.dealStart(seatName(ev.dealer)));
      state = st; renderAll(st);
      await sleep(700);
      break;
    case 'trump': {
      const msg = T.makesTrump(seatName(ev.seat), T.suits[ev.suit]);
      log(msg); banner(msg);
      await sleep(ev.seat === 0 ? 500 : 1100);
      break;
    }
    case 'deal_rest':
      pendingCenter = { cards: [], winner: null };
      state = st; renderAll(st);
      await sleep(400);
      break;
    case 'call': {
      if (ev.call === 0) break;
      const msg = T.calls(seatName(ev.seat), T.callNames[ev.call]);
      log(msg); banner(msg);
      state = st; renderAll(st);
      await sleep(1400);
      break;
    }
    case 'play': {
      // when the 4th card completes the trick, the snapshot's trick is already empty
      const cards = st.trick.length ? st.trick : (st.last_trick ? st.last_trick.cards : []);
      pendingCenter = { cards, winner: null };
      if (!st.trick.length) holdLastTrick = true;   // 4th card: trick still on the table
      log(T.plays(seatName(ev.seat), cardName(ev.card)), '', st.count_yourself);
      banner('');
      state = st;
      renderAll(st);
      renderCenter(cards, null, ev.seat);
      await sleep(ev.seat === 0 ? 350 : 750);
      break;
    }
    case 'trick': {
      pendingCenter = { cards: ev.cards, winner: ev.winner };
      renderCenter(ev.cards, ev.winner);
      const msg = ev.points === undefined
        ? T.winsTrickHidden(ev.winner, seatName(ev.winner))
        : T.winsTrick(ev.winner, seatName(ev.winner), ev.points);
      log(msg, 'log-trick', st.count_yourself); banner(msg);
      $('#prompt').innerHTML = `<span class="msg continue">${T.clickToContinue}</span>`;
      await waitForContinue();
      $('#prompt').innerHTML = '';
      holdLastTrick = false;
      renderLastTrick(st);
      $('#trick').classList.add(`collect-${ev.winner}`);
      await sleep(450);
      pendingCenter = { cards: [], winner: null };
      renderCenter([], null);
      banner('');
      break;
    }
    case 'deal_end':
      // reveal the full record of the deal (hidden while counting yourself)
      document.querySelectorAll('#log li[hidden]').forEach((li) => { li.hidden = false; });
      document.querySelectorAll('#log li.log-note').forEach((li) => li.remove());
      state = st; renderAll(st);
      await sleep(400);
      break;
    case 'score_update':
      state = st; renderAll(st);
      break;
  }
}

// ------------------------------------------------------------------ actions
// The server answers the human's move at once and hands out bot moves one at a time
// (/api/advance). The next bot move is requested before the current frames are animated,
// so the bot "thinks" while the previous card is shown instead of before anything moves.
let flowGen = 0;
const botsToMove = (st) => st && st.phase !== 'done' && !st.my_turn;

async function runFlow(res) {
  const gen = ++flowGen;
  let next = botsToMove(res.state) ? api('/api/advance', { sid: res.state.sid }) : null;
  await playFrames(res.frames, res.state);
  while (next && gen === flowGen) {
    busy = true;
    let r;
    try { r = await next; } catch (e) {
      if (gen === flowGen) { busy = false; banner(e.message); }
      return;
    }
    if (gen !== flowGen) return;   // a new game was started meanwhile
    next = botsToMove(r.state) ? api('/api/advance', { sid: r.state.sid }) : null;
    await playFrames(r.frames, r.state);
  }
}

async function sendAction(action) {
  if (busy) return;
  busy = true;
  renderPrompt(state);
  try {
    const res = await api('/api/action', { action });
    await runFlow(res);
  } catch (e) {
    busy = false;
    banner(e.message);
    renderAll(state);
  }
}

function onCardClick(c) {
  if (busy || !state || !state.my_turn) return;
  if (state.phase !== 'play' && state.phase !== 'call') return;
  // during the call question a card click means "no call" (the server handles it)
  if (!(state.playable || state.legal).includes(c)) { banner(T.illegal); return; }
  sendAction(c);
}

// ------------------------------------------------------------------ modals
function openModal(html, wide = false) {
  $('#modal').innerHTML = html;
  $('#modal').classList.toggle('wide', wide);
  $('#overlay').hidden = false;
}
function closeModal() { $('#overlay').hidden = true; }

async function showNewGameModal() {
  openModal(`<h2>${T.newGameTitle}</h2><p class="muted">…</p>`);
  let bots = [];
  try { bots = await api('/api/bots'); } catch (e) { bots = [{ id: 'heuristic', label: 'Regelen' }]; }
  const opts = bots.map((b) => `<option value="${b.id}"${b.id === 'search' ? ' selected' : ''}>${b.label}</option>`).join('');
  openModal(`
    <h2>${T.newGameTitle}</h2>
    <p class="muted">${T.goal}</p>
    <label for="selPartner">${T.partnerBot}</label>
    <select id="selPartner">${opts}</select>
    <label for="selOpp">${T.opponentBot}</label>
    <select id="selOpp">${opts}</select>
    <label class="check"><input type="checkbox" id="chkCount" ${countPref() ? 'checked' : ''}> ${T.countYourself}</label>
    <p class="muted">${T.countYourselfHint}</p>
    <p class="muted warn" id="expertHint" hidden>${T.expertHint}</p>
    <div class="actions">
      ${state ? `<button class="btn secondary" id="btnCancel">✕</button>` : ''}
      <button class="btn" id="btnStart">${T.start}</button>
    </div>`);
  const expertCheck = () => { $('#expertHint').hidden = $('#selPartner').value !== 'expert' && $('#selOpp').value !== 'expert'; };
  $('#selPartner').onchange = expertCheck; $('#selOpp').onchange = expertCheck; expertCheck();
  if (state) $('#btnCancel').onclick = closeModal;
  $('#btnStart').onclick = async () => {
    const partner = $('#selPartner').value, opponent = $('#selOpp').value;
    const count_yourself = $('#chkCount').checked;
    playGen++;
    if (cancelContinue) cancelContinue();
    try { localStorage.setItem('kum_count_yourself', count_yourself ? '1' : '0'); } catch (e) {}
    closeModal();
    $('#log').innerHTML = '';
    const res = await api('/api/new', { partner, opponent, count_yourself });
    state = res.state;
    await runFlow(res);
  };
}

function countPref() {
  try { return localStorage.getItem('kum_count_yourself') !== '0'; } catch (e) { return true; }
}

function showDealSummary(st) {
  const r = st.result;
  if (!r) return;
  let head, cls;
  if (r.winner === null) { head = T.draw; cls = ''; }
  else if (r.winner === 0) { head = T.weWon; cls = 'win'; }
  else { head = T.weLost; cls = 'lose'; }
  const parts = [];
  if (r.winner !== null) {
    parts.push(`${T.base} +1`);
    if (r.matt_called) parts.push(`Matt +1`);
    if (r.konter_called) parts.push(`Konter +1`);
    if (r.all_tricks) parts.push(`${T.allTricks} +1`);
  }
  const fmt = (d) => (d > 0 ? `+${d}` : `${d}`);
  const reviewBtn = `<button class="btn secondary" id="btnReview">${T.reviewTricks}</button>`;
  const prev = [st.scores[0] - r.score_delta[0], st.scores[1] - r.score_delta[1]];
  let body = `
    <h2>${T.dealOver}</h2>
    <div class="big ${cls}">${head}</div>
    <div class="row"><span>${T.points}</span><span>${T.us} ${r.team_points[0]} – ${r.team_points[1]} ${T.them}</span></div>
    <div class="row"><span>${T.trick}</span><span>${T.us} ${r.team_tricks[0]} – ${r.team_tricks[1]} ${T.them}</span></div>
    <div class="row"><span>${T.trump}</span><span>${T.trumpMadeBy(r.trump_team)}</span></div>`;
  if (r.winner !== null) {
    body += `<div class="row"><span>${T.valueParts}</span><span>${parts.join(', ')} = ${r.value}</span></div>`;
  } else {
    body += `<div class="row"><span></span><span>${T.drawPenalty(r.trump_team === 0 ? T.us : T.them)}</span></div>`;
  }
  body += `
    <div class="row"><span>${T.us}</span><span>${prev[0]} → <b>${st.scores[0]}</b> (${fmt(r.score_delta[0])})</span></div>
    <div class="row"><span>${T.them}</span><span>${prev[1]} → <b>${st.scores[1]}</b> (${fmt(r.score_delta[1])})</span></div>`;
  if (st.match_finished) {
    const won = st.match_winner === 0;
    body += `<div class="big ${won ? 'win' : 'lose'}" style="margin-top:14px">${won ? T.matchWon : T.matchLost}</div>
      <div class="actions">${reviewBtn}<button class="btn" id="btnAgain">${T.newGame}</button></div>`;
    openModal(body);
    $('#btnReview').onclick = () => showTrickReview(st);
    $('#btnAgain').onclick = showNewGameModal;
  } else {
    body += `<div class="actions">${reviewBtn}<button class="btn" id="btnNext">${T.continue}</button></div>`;
    openModal(body);
    $('#btnReview').onclick = () => showTrickReview(st);
    $('#btnNext').onclick = async () => {
      closeModal();
      const res = await api('/api/next', {});
      await runFlow(res);
    };
  }
}

// All 6 tricks of the finished deal: one row per trick, one column per player
// (fixed seat order), a small "1" on the card that was led, the winning card highlighted.
function showTrickReview(st) {
  const tricks = st.tricks || [];
  const seats = [0, 1, 2, 3];
  const dot = (s) => `<span class="dot" style="background:var(--${s % 2 === 0 ? 'us' : 'them'})"></span>`;
  let html = `<h2>${T.reviewTitle}</h2>
    <div class="muted">${T.trump}: ${T.suits[st.trump]} · ${T.reviewLegend}</div>
    <div class="review"><table><thead><tr><th></th>
      ${seats.map((s) => `<th>${dot(s)} ${seatName(s)}</th>`).join('')}
      <th>${T.reviewWinner}</th></tr></thead><tbody>`;
  tricks.forEach((t, i) => {
    const bySeat = {};
    t.cards.forEach(([s, c]) => { bySeat[s] = c; });
    html += `<tr><th>${i + 1}.</th>`;
    for (const s of seats) {
      const cls = ['rc', s === t.winner ? 'win' : ''].join(' ');
      const lead = s === t.leader ? '<span class="lead-mark">1</span>' : '';
      html += `<td><div class="${cls}">${cardFace(bySeat[s])}${lead}</div></td>`;
    }
    html += `<td class="rw">${dot(t.winner)} ${seatName(t.winner)}<br><b>${t.points}</b> ${T.points}</td></tr>`;
  });
  html += `</tbody></table></div>
    <div class="actions"><button class="btn" id="btnBack">${T.back}</button></div>`;
  openModal(html, true);
  $('#btnBack').onclick = () => showDealSummary(st);
}

// ------------------------------------------------------------------ boot
(async function boot() {
  initLabels();
  try {
    const saved = loadSaved();
    if (!saved) throw new Error('no game');
    const res = await api('/api/restore', saved);
    state = res.state;
    renderAll(state);
    if (state.phase === 'done') showDealSummary(state);
    else if (botsToMove(state)) runFlow(res);   // page reloaded while bots were to move
  } catch (e) {
    showNewGameModal();
  }
})();
