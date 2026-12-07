"""Breakout's JSONL event producer — wired into GameScene by the choreographer.

Two lines per session's worth of noise, deliberately: the wall/level
transitions and the ball losses, each with the brick count that describes
the board they left behind. What is NOT here is anything about deadlines or
timing error (spec §7). The observer's arguments are the events and the
post-tick state and nothing else, so a timing number would have to be
invented — and the director already records the real one in `boundary_hit`.
`BrickBroken` is not logged either: one line per brick would bury the two
events that actually describe the session.
"""

from __future__ import annotations

import logging

from arcade_clock.games.breakout.sim import (
    BallLost,
    BreakoutEvent,
    BreakoutState,
    WallCleared,
)

log = logging.getLogger("clock.breakout")


def log_events(events: tuple[BreakoutEvent, ...], state: BreakoutState) -> None:
    for event in events:
        if isinstance(event, WallCleared):
            log.info(
                "wall_cleared",
                extra={
                    "level_h": event.level_h,
                    "level_m": event.level_m,
                    # The NEW wall's size: the sim rebuilds inside the tick
                    # that empties the old one, so the post-tick state the
                    # scene hands over is already the next level's board.
                    "bricks": state.bricks_remaining,
                },
            )
        elif isinstance(event, BallLost):
            log.info("ball_lost", extra={"bricks": state.bricks_remaining})
