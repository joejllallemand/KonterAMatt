// Runs the game "server" (engine.js) off the main thread, so the AI can think while cards animate.
importScripts('engine.js');
let session = null;
const ready = (async () => {
  try {
    const nets = await Promise.all(['qnet.json', 'belief.json'].map(async (f) => {
      const r = await fetch(f); if (!r.ok) throw new Error(f);
      const j = await r.json();
      const bin = atob(j.fp16_base64), u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      return new MLP(u8.buffer, j.dims);
    }));
    NETS.q = nets[0];
    NETS.belief = nets[1];
  } catch (e) { /* no AI nets: rule bots only */ }
})();

function respond(frames) { return { frames, state: session.snapshot(), save: session.saveData() }; }
function need() { if (!session) throw new HttpError(400, 'no game'); return session; }

async function handle(path, body) {
  await ready;
  switch (path) {
    case '/api/bots': return availableBots();
    case '/api/restore': session = Session.restore(body); return respond([]);
    case '/api/new': {
      session = new Session(body.partner, body.opponent, !!body.count_yourself);
      const f = []; session.run_bots(f, 0); return respond(f);
    }
    case '/api/state': need(); return respond([]);
    case '/api/action': { need(); const f = []; session.human_action(body.action, f); return respond(f); }
    case '/api/advance': {
      need(); if (body.sid !== session.sid) throw new HttpError(409, 'stale game');
      const f = []; session.run_bots(f, 1); return respond(f);
    }
    case '/api/next': { need(); const f = []; session.next_deal(f); return respond(f); }
    case '/api/perf': return { rows: perfSummary(PERF.game) };
    case '/api/bench': if (!NETS.q) throw new HttpError(400, 'no AI nets'); return runBenchmark(2);
  }
  throw new HttpError(404, 'not found');
}

onmessage = async (e) => {
  const { id, path, body } = e.data;
  try { postMessage({ id, ok: true, data: await handle(path, body) }); }
  catch (err) { postMessage({ id, ok: false, error: err.message || String(err) }); }
};
