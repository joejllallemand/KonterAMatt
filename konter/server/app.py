"""Local web server for playing Konter & Matt in the browser.

  python -m konter.server.app            -> http://127.0.0.1:8000

The human always sits at seat 0 (bottom); partner at seat 2 (top); opponents at 1 (left)
and 3 (right). Play passes clockwise: 0 -> 1 -> 2 -> 3.
"""
from __future__ import annotations

import os
import random
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..bots import HeuristicBot, RandomBot
from ..cards import sort_hand, CARD_POINTS
from ..engine import Match, PHASE_CALL, PHASE_PLAY, CALL_OFFSET, CALL_NONE

HUMAN = 0
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
SEARCH_WORLDS = 100   # sampled card distributions per search decision (Expert and Medium)
# Expert = checkpoints/expert.pt (+ belief_expert.pt), Medium = best.pt (+ belief.pt), both with search;
# Einfach = best.pt without search. The search draws the distributions with the belief network
# (who probably holds which card, judged from how everyone played); 25% stay purely random.
# checkpoints/expert_wide.pt (4x1024) is kept for later experiments and is not offered.
BELIEF_FOR = {"expert.pt": "belief_expert.pt", "best.pt": "belief.pt"}


def available_bots() -> list[dict]:
    """Difficulty levels; "default" marks the preselected one in the new-game dialog."""
    bots = []
    if os.path.exists(os.path.join(CHECKPOINT_DIR, "expert.pt")):
        bots.append(dict(id="search:expert.pt", label="Expert"))
    if os.path.exists(os.path.join(CHECKPOINT_DIR, "best.pt")):
        bots.append(dict(id="search:best.pt", label="Medium", default=True))
        bots.append(dict(id="dmc:best.pt", label="Einfach"))
    if not bots:   # no networks: the rule bot keeps the game playable
        bots.append(dict(id="heuristic", label="Regelen"))
    return bots


def make_bot(bot_id: str):
    if bot_id == "heuristic":
        return HeuristicBot()
    if bot_id == "random":
        return RandomBot()
    if bot_id.startswith("dmc:"):
        from ..bots.dmc_bot import DMCBot
        path = os.path.join(CHECKPOINT_DIR, os.path.basename(bot_id[4:]))
        return DMCBot(path)
    if bot_id.startswith("search:"):
        from ..bots.dmc_bot import SearchBot
        path = os.path.join(CHECKPOINT_DIR, os.path.basename(bot_id[7:]))
        belief = os.path.join(CHECKPOINT_DIR, BELIEF_FOR.get(os.path.basename(bot_id[7:]), "belief.pt"))
        return SearchBot(path, worlds=SEARCH_WORLDS,
                         belief_path=belief if os.path.exists(belief) else None)
    raise HTTPException(400, f"unknown bot {bot_id}")


BOT_NAMES = [
    "Jemp", "Mett", "Jhang", "Fränz", "Pol", "Néckel", "Gusty", "Charel", "Jos", "Lull",
    "Pier", "Mil", "Tun", "Jängi", "Fern", "Rom", "Marcel", "Théid", "Bob", "Roby",
    "Mimi", "Josée", "Malou", "Trees", "Léonie", "Liss", "Mariette", "Jeanny", "Fernande",
    "Tessy", "Claudine", "Monique", "Marie-Jo", "Netty", "Lily", "Joëlle", "Sandy", "Mady",
]


class Session:
    _next_sid = 0

    def __init__(self, partner_bot: str, opponent_bot: str, seed: int | None = None,
                 count_yourself: bool = False):
        Session._next_sid += 1
        self.sid = Session._next_sid
        self.rng = random.Random(seed)
        self.count_yourself = count_yourself
        self.names = ["Du"] + random.sample(BOT_NAMES, 3)
        self.match = Match(self.rng, record=True)
        partner = make_bot(partner_bot)
        opp = make_bot(opponent_bot)
        self.bots = {1: opp, 2: partner, 3: opp}
        self.bot_ids = dict(partner=partner_bot, opponent=opponent_bot)
        self.log_pos = 0
        self.deal_no = 0
        self.match.new_deal()
        self.deal_no = 1

    # ---------------------------------------------------------------- view
    def snapshot(self) -> dict:
        m = self.match
        d = m.deal
        my_turn = d.current == HUMAN and not d.done
        hide = self.count_yourself and not d.done
        last_trick = None
        if d.history:
            leader, plays, winner = d.history[-1]
            last_trick = dict(cards=[[s, c] for s, c in plays], winner=winner)
        return dict(
            sid=self.sid,
            deal_no=self.deal_no,
            scores=list(m.scores),
            dealer=d.dealer,
            chooser=d.chooser,
            trump=d.trump,
            phase=d.phase,
            current=d.current,
            hand=sort_hand(d.hands[HUMAN], d.trump),
            hand_counts=[len(h) for h in d.hands],
            trick=[[s, c] for s, c in d.trick],
            last_trick=last_trick,
            trick_no=d.trick_no,
            team_points=None if hide else list(d.team_points),
            count_yourself=self.count_yourself,
            names=self.names,
            team_tricks=list(d.team_tricks),
            matt_caller=d.matt_caller,
            konter_caller=d.konter_caller,
            legal=d.legal_actions() if my_turn else [],
            playable=self._playable() if my_turn else [],
            my_turn=my_turn,
            result=d.result.to_dict() if d.result else None,
            # full trick history, only once the deal is over (for the trick review)
            tricks=[dict(leader=leader, winner=winner, cards=[[s, c] for s, c in plays],
                         points=sum(CARD_POINTS[c] for _, c in plays))
                    for leader, plays, winner in d.history] if d.done else None,
            match_finished=m.finished if d.done and self._applied else False,
            match_winner=m.winner if d.done and self._applied else None,
            bots=self.bot_ids,
        )

    _applied = False

    def _playable(self) -> list[int]:
        """Cards the human may play now (also during the call question in trick 1)."""
        d = self.match.deal
        if d.phase not in (PHASE_PLAY, PHASE_CALL):
            return []
        led = d.trick[0][1] if d.trick else None
        return d.ctx.legal_cards(d.hands[HUMAN], led)

    def _drain(self, frames: list) -> None:
        d = self.match.deal
        new = d.log[self.log_pos:]
        self.log_pos = len(d.log)
        if not new:
            return
        snap = self.snapshot()
        for ev in new:
            # trick events always carry that trick's points; only the running total is hidden
            frames.append(dict(event=ev, state=snap))

    def _finish_if_done(self, frames: list) -> None:
        if self.match.deal.done and not self._applied:
            self.match.finish_deal()
            self._applied = True
            frames.append(dict(event=dict(type="score_update"), state=self.snapshot()))

    def run_bots(self, frames: list, max_steps: int | None = None) -> None:
        """Let the bots act until it is the human's turn (at most `max_steps` bot moves).
        The client fetches bot moves one at a time, so the next bot thinks while the
        previous card is still being animated, and the human's own card appears at once."""
        d = self.match.deal
        self._drain(frames)
        steps = 0
        while not d.done and d.current != HUMAN and (max_steps is None or steps < max_steps):
            bot = self.bots[d.current]
            d.step(bot.act(d.info(d.current)))
            steps += 1
            self._drain(frames)
        self._finish_if_done(frames)

    def human_action(self, action: int, frames: list) -> None:
        d = self.match.deal
        if d.done or d.current != HUMAN:
            raise HTTPException(400, "not your turn")
        if d.phase == PHASE_CALL and action in self._playable():
            # clicking a card instead of answering the call question = no call
            d.step(CALL_OFFSET + CALL_NONE)
        if action not in d.legal_actions():
            raise HTTPException(400, "illegal action")
        d.step(action)
        self._drain(frames)
        self._finish_if_done(frames)

    def next_deal(self, frames: list) -> None:
        if not self.match.deal.done or self.match.finished:
            raise HTTPException(400, "deal not finished")
        self.match.new_deal()
        self.deal_no += 1
        self.log_pos = 0
        self._applied = False
        self.run_bots(frames, max_steps=0)


app = FastAPI(title="Konter a Matt")


@app.middleware("http")
async def no_cache(request, call_next):
    # always revalidate, so the browser never runs an outdated app.js after an update
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-cache"
    return resp
_lock = threading.Lock()
_session: Session | None = None


class NewGame(BaseModel):
    partner: str = "heuristic"
    opponent: str = "heuristic"
    count_yourself: bool = True


class Action(BaseModel):
    action: int


class Advance(BaseModel):
    sid: int


def _require() -> Session:
    if _session is None:
        raise HTTPException(400, "no game")
    return _session


@app.get("/api/bots")
def api_bots():
    return available_bots()


@app.post("/api/new")
def api_new(req: NewGame):
    global _session
    with _lock:
        _session = Session(req.partner, req.opponent, count_yourself=req.count_yourself)
        frames: list = []
        _session.run_bots(frames, max_steps=0)
        return dict(frames=frames, state=_session.snapshot())


@app.get("/api/state")
def api_state():
    with _lock:
        s = _require()
        return dict(frames=[], state=s.snapshot())


@app.post("/api/action")
def api_action(req: Action):
    with _lock:
        s = _require()
        frames: list = []
        s.human_action(req.action, frames)
        return dict(frames=frames, state=s.snapshot())


@app.post("/api/advance")
def api_advance(req: Advance):
    """One bot move (the client calls this repeatedly until it is the human's turn)."""
    with _lock:
        s = _require()
        if req.sid != s.sid:
            raise HTTPException(409, "stale game")
        frames: list = []
        s.run_bots(frames, max_steps=1)
        return dict(frames=frames, state=s.snapshot())


@app.post("/api/next")
def api_next():
    with _lock:
        s = _require()
        frames: list = []
        s.next_deal(frames)
        return dict(frames=frames, state=s.snapshot())


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main():
    import argparse
    import uvicorn
    import webbrowser
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    import socket
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", args.port))
    except OSError:
        print(f"\nFEELER: Um Port {args.port} leeft schonn e Server (wahrscheinlech eng al Versioun vu Konter a Matt).\n"
              f"Maach déi aner Fënster zou (oder stopp de Python-Prozess) a start dann nach eng Kéier.\n")
        raise SystemExit(1)
    finally:
        s.close()
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Konter a Matt läuft op {url}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
