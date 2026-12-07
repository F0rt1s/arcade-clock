"""Maze Muncher's JSONL event producer — wired into GameScene by the
choreographer.

Game-local facts only (spec §8). `GameScene` calls this with a tick's events
and the POST-TICK state and nothing else — no timestamp, no directive, no
deadline — so everything here is something the maze itself knows. Boundary
timing stays the director's `boundary_hit` record, and the delivery harness
samples state independently at 1 Hz for the drift metric: these records are
event-time, hence biased by construction, and do not pretend otherwise.
"""

from __future__ import annotations

import logging
import math

from arcade_clock.games.maze_muncher.sim import (
    DotEaten,
    GhostEaten,
    MazeCleared,
    MazeMuncherEvent,
    MazeState,
    MuncherCaught,
    PelletEaten,
)

# The game's one logger — `maze.py` reports `layout_fallback` on it too, so a
# session's whole story reads back under a single name.
log = logging.getLogger("clock.maze_muncher")

# Spec §2's soft band, restated here as a LOG LEVEL rule: a dot inside it is
# the game working, and there are sixty of them a minute — ~89k lines a day
# on the Pi's unrotated SD-card handler, for a metric §12's harness samples
# independently anyway. So a drift inside the band is DEBUG and one outside
# it stays INFO: the operator's stream keeps exactly the records that mean
# something, and turning the level up still gives every dot back.
_SOFT_BAND_DOTS = 2


def log_events(events: tuple[MazeMuncherEvent, ...], state: MazeState) -> None:
    """One record per event, in the tick's stable event order.

    Dots are logged as DRIFT — the count against the seconds it stands for
    (spec §2's soft display) — because the count alone says nothing without
    the elapsed second it is meant to match. The one exception is the clear
    tick: `dots_eaten` and `elapsed_in_level` there have already been reset
    for the NEXT maze, so a drift sample would read 0 against 0 and mean
    nothing. The `MazeCleared` payload names the level that ended; the state
    behind it already shows the maze that follows.
    """
    cleared = any(isinstance(event, MazeCleared) for event in events)
    for event in events:
        if isinstance(event, DotEaten):
            if cleared:
                continue
            expected = math.floor(state.elapsed_in_level)
            drift = event.count - expected
            log.log(
                logging.INFO if abs(drift) > _SOFT_BAND_DOTS else logging.DEBUG,
                "dot_drift",
                extra={
                    # The event's own count, not the state's: a swept tick can
                    # cross several dot centers, and each record is about the
                    # dot that caused it.
                    "dots_eaten": event.count,
                    "expected": expected,
                    "drift": drift,
                },
            )
        elif isinstance(event, PelletEaten):
            log.info("pellet_eaten", extra={"dots_eaten": state.dots_eaten})
        elif isinstance(event, GhostEaten):
            log.info(
                "ghost_eaten",
                extra={"ghost": event.ghost, "dots_eaten": state.dots_eaten},
            )
        elif isinstance(event, MuncherCaught):
            # Never expected: the muncher is rigged to survive its minute, so
            # a single one of these is a finding, not a statistic.
            log.info(
                "muncher_caught",
                extra={
                    "dots_eaten": state.dots_eaten,
                    "dots_remaining": len(state.dots_remaining),
                },
            )
        elif isinstance(event, MazeCleared):
            log.info(
                "maze_cleared",
                extra={
                    "level_h": event.level_h,  # the level that was CLEARED
                    "level_m": event.level_m,
                    "maze_id": state.maze.maze_id,  # the one that replaced it
                },
            )
