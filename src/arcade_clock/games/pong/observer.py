"""Pong's JSONL event producer — wired into GameScene by the choreographer."""

from __future__ import annotations

import logging

from arcade_clock.games.pong.sim import PongState, RallyWon

log = logging.getLogger("clock.pong")


def log_events(events: tuple[RallyWon, ...], state: PongState) -> None:
    for event in events:
        log.info(
            "rally_won",
            extra={
                "side": event.side,
                "hits": event.hits,
                "duration_s": round(event.duration_s, 3),
                "left_score": state.left_score,
                "right_score": state.right_score,
            },
        )
