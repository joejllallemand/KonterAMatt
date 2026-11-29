// SVG card rendering. Cards are ints 0..23: suit*6 + rank (suits: ♣ ♠ ♥ ♦, ranks 9 10 B D K A).
const SUIT_COLORS = ['#1b1b1b', '#1b1b1b', '#c62828', '#c62828'];

const SUIT_PATHS = [
  // clubs
  '<circle cx="50" cy="27" r="19"/><circle cx="28" cy="56" r="19"/><circle cx="72" cy="56" r="19"/>' +
  '<path d="M44 52 L36 94 L64 94 L56 52 Z"/>',
  // spades
  '<path d="M50 4 C38 24 8 40 9 62 C10 80 33 86 45 71 L37 95 L63 95 L55 71 C67 86 90 80 91 62 C92 40 62 24 50 4 Z"/>',
  // hearts
  '<path d="M50 92 C22 68 4 50 8 30 C12 12 38 6 50 28 C62 6 88 12 92 30 C96 50 78 68 50 92 Z"/>',
  // diamonds
  '<path d="M50 3 L88 50 L50 97 L12 50 Z"/>',
];

function suitShape(s, cx, cy, size, flip = false) {
  const k = size / 100;
  const rot = flip ? ` rotate(180 50 50)` : '';
  return `<g transform="translate(${cx - size / 2} ${cy - size / 2}) scale(${k})${rot}" fill="${SUIT_COLORS[s]}">${SUIT_PATHS[s]}</g>`;
}

const PIPS = {
  // rank 0 = nine, rank 1 = ten ; positions in a 100x145 card
  0: [[32, 36], [68, 36], [32, 60], [68, 60], [50, 72.5], [32, 85], [68, 85], [32, 109], [68, 109]],
  1: [[32, 36], [68, 36], [50, 48], [32, 62], [68, 62], [32, 83], [68, 83], [50, 97], [32, 109], [68, 109]],
};

function cornerIndex(s, r) {
  const col = SUIT_COLORS[s];
  const lab = T.rankLabels[r];
  const fs = lab.length > 1 ? 15 : 18;
  return `<text x="11" y="21" text-anchor="middle" font-size="${fs}" font-weight="700" fill="${col}" font-family="Georgia, 'Times New Roman', serif" letter-spacing="-1">${lab}</text>` +
    suitShape(s, 11, 32, 12);
}

function cardSVG(c) {
  const s = Math.floor(c / 6), r = c % 6;
  const col = SUIT_COLORS[s];
  let center = '';
  if (r <= 1) {
    center = PIPS[r].map(([x, y]) => suitShape(s, x, y, 19, y > 75)).join('');
  } else if (r === 5) {
    center = suitShape(s, 50, 72.5, 58);
  } else {
    // face card: framed panel with big letter and suit
    const special = T.specialBanner[c];
    const tint = s >= 2 ? '#fdecea' : '#eceff6';
    const frame = special ? '#c9a227' : col;
    center =
      `<rect x="20" y="24" width="60" height="97" rx="5" fill="${tint}" stroke="${frame}" stroke-width="${special ? 3 : 1.5}"/>` +
      `<text x="50" y="72" text-anchor="middle" font-size="42" font-weight="700" fill="${col}" font-family="Georgia, 'Times New Roman', serif">${T.rankLabels[r]}</text>` +
      suitShape(s, 50, 95, 24);
    if (r === 4) {
      center += `<path d="M36 38 L40 30 L45 36 L50 27 L55 36 L60 30 L64 38 Z" fill="#c9a227" stroke="#8a6d10" stroke-width="0.8"/>`;
    }
    if (special) {
      center += `<rect x="16" y="108" width="68" height="15" rx="3" fill="#c9a227"/>` +
        `<text x="50" y="119.5" text-anchor="middle" font-size="10" font-weight="700" fill="#2b2100" font-family="Verdana, sans-serif" letter-spacing="0.5">${special}</text>`;
      if (c === 21) center += `<text x="50" y="38" text-anchor="middle" font-size="9" fill="${col}" font-family="Verdana, sans-serif">klengen</text>`;
      if (c === 15) center += `<text x="50" y="38" text-anchor="middle" font-size="9" fill="${col}" font-family="Verdana, sans-serif">héijen</text>`;
    }
  }
  return `<svg class="card-svg" viewBox="0 0 100 145" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${cardName(c)}">` +
    `<rect x="1" y="1" width="98" height="143" rx="8" fill="#fffdf8" stroke="#555" stroke-width="1.2"/>` +
    cornerIndex(s, r) +
    `<g transform="rotate(180 50 72.5)">${cornerIndex(s, r)}</g>` +
    center + `</svg>`;
}

function cardBackSVG() {
  return `<svg class="card-svg" viewBox="0 0 100 145" xmlns="http://www.w3.org/2000/svg">` +
    `<rect x="1" y="1" width="98" height="143" rx="8" fill="#fffdf8" stroke="#555" stroke-width="1.2"/>` +
    `<rect x="7" y="7" width="86" height="131" rx="5" fill="url(#backPattern)" stroke="#7a1f1f" stroke-width="1.5"/>` +
    `<circle cx="50" cy="72.5" r="16" fill="#fffdf8" stroke="#7a1f1f" stroke-width="2"/>` +
    `<text x="50" y="78" text-anchor="middle" font-size="15" font-weight="700" fill="#7a1f1f" font-family="Georgia, serif">K&amp;M</text>` +
    `</svg>`;
}

// ---- deck selection: 'classic' = public-domain illustrated deck (static/cards/*.png), 'simple' = drawn SVG
const IMG_RANKS = ['9', '10', 'J', 'Q', 'K', 'A'];
const IMG_SUITS = ['C', 'S', 'H', 'D'];
let DECK = (() => { try { return localStorage.getItem('kum_deck') || 'classic'; } catch (e) { return 'classic'; } })();

function setDeck(d) {
  DECK = d;
  try { localStorage.setItem('kum_deck', d); } catch (e) {}
}

function cardImgSrc(c) {
  return `/static/cards/${IMG_RANKS[c % 6]}${IMG_SUITS[Math.floor(c / 6)]}.png`;
}

function preloadCards() {
  for (let c = 0; c < 24; c++) { const i = new Image(); i.src = cardImgSrc(c); }
}

function cardFace(c) {
  if (DECK === 'simple') return cardSVG(c);
  const tag = T.specialBanner[c] ? `<span class="special-tag">${T.specialBanner[c]}</span>` : '';
  return `<div class="card-face"><img class="card-img" src="${cardImgSrc(c)}" alt="${cardName(c)}" draggable="false">${tag}</div>`;
}

function cardName(c) {
  const s = Math.floor(c / 6), r = c % 6;
  if (T.specialNames[c]) return `${T.specialNames[c]} (${T.suits[s]} ${T.rankNames[r]})`;
  return `${T.suits[s]} ${T.rankNames[r]}`;
}

function suitIcon(s, size = 18) {
  return `<svg class="suit-icon" width="${size}" height="${size}" viewBox="0 0 100 100">${suitShape(s, 50, 50, 100)}</svg>`;
}
