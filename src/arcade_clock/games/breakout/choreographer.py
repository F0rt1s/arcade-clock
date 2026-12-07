"""Breakout's clock encoding: the level counter IS the time.

`LVL HH:MM` on the status row, so `decode` reads the counter and every
boundary — minutes and hours alike — is the same beat: the wall clears, the
counter ticks, the next wall drops in. There is no hour outcome, because
the hour's ceremony belongs to the platform's swap and the Cabinet.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.breakout import new_session
from arcade_clock.games.breakout.observer import log_events
from arcade_clock.games.breakout.planner import assess
from arcade_clock.games.breakout.sim import (
    OUTCOME_WALL_CLEAR,
    BreakoutEvent,
    BreakoutInput,
    BreakoutState,
    WallCleared,
)
from arcade_clock.games.contract import Reachability
from arcade_clock.games.scene import GameScene

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer


class BreakoutChoreographer:
    """The level counter is the clock; the wall is how it gets there."""

    def __init__(self) -> None:
        self._font = Font.builtin("4x6")  # the game's own resource, not the platform's

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[BreakoutState, BreakoutInput, BreakoutEvent]:
        """A session already showing `civil`, on a wall already played into.

        Both halves of the civil time are used: the hour and minute set the
        counter, and the seconds (microseconds included — the seam is a
        continuous offset, not a whole-second one) pre-deplete the wall, so
        a session born mid-minute opens on a plausible board rather than a
        suspiciously fresh one.
        """
        scene, _ = new_session(
            seed,
            self._font,
            observer=log_events,
            level_h=civil.hour,
            level_m=civil.minute,
            elapsed_s=civil.second + civil.microsecond / 1e6,
        )
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        # One outcome, every boundary: the wall clears and the level ticks
        # to whatever comes next, 23:59 -> 00:00 included.
        return OUTCOME_WALL_CLEAR

    def outcome_of(self, event: BreakoutEvent) -> str | None:
        # `BrickBroken` and `BallLost` are play, not time. They reach the
        # observer through the normal event path and mean nothing to the
        # director — mapping either would fire a spurious `wrong_event`.
        return OUTCOME_WALL_CLEAR if isinstance(event, WallCleared) else None

    def decode(self, state: BreakoutState) -> tuple[int, int]:
        return (state.level_h, state.level_m)

    def assess(
        self, state: BreakoutState, outcome: str, deadline: float, now: float
    ) -> Reachability:
        # `outcome` carries no information here — the game has exactly one,
        # and the director only ever asks about the one it issued — so this
        # forwards §6's tri-state unchanged rather than translating it.
        return assess(state, deadline, now)


if TYPE_CHECKING:
    # A real assignment, not a bare annotation: only this makes mypy check the
    # class against the Protocol. It never runs — the branch is typing-only.
    _conforms: Choreographer[BreakoutState, BreakoutInput, BreakoutEvent] = (
        BreakoutChoreographer()
    )
