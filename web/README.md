# Konter a Matt – browser version (no server)

The whole game runs in the browser, so it also works on a phone:

- `engine.js` – JavaScript port of `konter/` (rules, rule bot, network features, KI / KI+ search, belief network, session)
- `worker.js` – runs the engine in a Web Worker and answers the same `/api/...` calls the Python server did
- `app.js`, `cards.js`, `i18n.js`, `style.css`, `cards/` – the client from `konter/server/static`, with `api()` talking
  to the worker and a phone layout added. The game is saved in localStorage (seed + moves) and survives a reload.
- `qnet.json`, `belief.json` – the trained networks (fp16). Regenerate with `python web/export_nets.py`.

KI+ uses a time budget (about 2.5 s per move) instead of a fixed 100 worlds, so it stays responsive on a phone.
How many worlds a device really manages: ⚙ → "Geschwindegkeet moossen" plays two deals with four KI+ bots and
shows worlds per move for each trick (plus the real games since the page was opened); "Kopéieren" gives a text
version to paste into a report.

Online (no account needed): https://joejllallemand.github.io/KonterAMatt/ – published from this folder by
`.github/workflows/pages.yml` on every push to `main` that changes `web/`.

Run locally: `python -m http.server -d web 8000` and open http://localhost:8000.
