"""Maze Muncher's clock encoding: the level counter IS the time, so decode
reads it straight off the state and every boundary is one cleared maze."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability
from arcade_clock.games.maze_muncher import new_maze_session
from arcade_clock.games.maze_muncher.observer import log_events
from arcade_clock.games.maze_muncher.planner import assess
from arcade_clock.games.maze_muncher.sim import (
    OUTCOME_MAZE_CLEAR,
    MazeCleared,
    MazeInput,
    MazeMuncherEvent,
    MazeState,
)
from arcade_clock.games.scene import GameScene

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer

_MINUTES_PER_DAY = 1440


def _minute_ordinal(civil: datetime) -> int:
    """The maze's identity: minutes since the proleptic Gregorian epoch.

    The DATE rides in the ordinal (spec §4/§8) — two consecutive days at the
    same wall time are two different mazes, not the same one twice — and
    because 1440 is a whole number of hours, `ordinal % 60` is still the
    civil minute. (Nothing reads that any more: §4 places every layout under
    one rule set since the rampage became every minute's, and the clause
    that used to ask which minute it was went with it.) Adding one at 23:59
    lands exactly on the next day's 00:00, so the sim's midnight rollover
    advances the ordinal like any other minute and never needs a calendar of
    its own.
    """
    return civil.toordinal() * _MINUTES_PER_DAY + civil.hour * 60 + civil.minute


class MazeMuncherChoreographer:
    """level = HH:MM, dots ~ seconds: the maze is the minute, and clearing it
    is the boundary beat — hours included."""

    def __init__(self) -> None:
        # The game's own resource, not the platform's: the status row's 4x6
        # glyphs on a 4 px pitch are a Maze Muncher fact.
        self._font = Font.builtin("4x6")

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[MazeState, MazeInput, MazeMuncherEvent]:
        """A session that already displays `civil` and stands where that
        minute would have left it.

        Only the CURRENT maze is generated here; the sim keeps the ordinal
        and the session seed, so every successor derives lazily as the level
        advances. The sub-minute goes in as `elapsed_s` — seconds and
        microseconds together, because a swap can land anywhere inside a
        second — and the sim reconstructs that point rather than replaying it.
        """
        scene, _ = new_maze_session(
            seed,
            self._font,
            observer=log_events,
            level_h=civil.hour,
            level_m=civil.minute,
            minute_ordinal=_minute_ordinal(civil),
            elapsed_s=civil.second + civil.microsecond / 1e6,
        )
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        # One outcome, every boundary: the hour is not a different beat here,
        # only a differently dressed one (the rampage before it, the
        # platform's hour swap after it).
        return OUTCOME_MAZE_CLEAR

    def outcome_of(self, event: MazeMuncherEvent) -> str | None:
        # Dots, pellets, ghost catches and the caught muncher are neutral to
        # the clock: they change the picture, never the time it shows.
        return OUTCOME_MAZE_CLEAR if isinstance(event, MazeCleared) else None

    def decode(self, state: MazeState) -> tuple[int, int]:
        return (state.level_h, state.level_m)

    def assess(
        self, state: MazeState, outcome: str, deadline: float, now: float
    ) -> Reachability:
        # `outcome` selects nothing — the game has exactly one, so the
        # planner is asked the only question there is: can this maze still
        # clear inside the window?
        return assess(state, deadline, now)


if TYPE_CHECKING:
    # A real assignment, not a bare annotation: only this makes mypy check the
    # class against the Protocol. It never runs — the branch is typing-only.
    _conforms: Choreographer[MazeState, MazeInput, MazeMuncherEvent] = (
        MazeMuncherChoreographer()
    )
