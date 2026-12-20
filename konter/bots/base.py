from __future__ import annotations

from ..engine import InfoState


class Bot:
    """A bot sees only an InfoState (its own cards + public information)."""

    name = "bot"

    def act(self, info: InfoState) -> int:
        raise NotImplementedError
