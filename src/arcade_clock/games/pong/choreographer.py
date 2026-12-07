"""Pong's clock encoding: the display IS the score, so decode is trivial."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability
from arcade_clock.games.pong import new_session
from arcade_clock.games.pong.observer import log_events
from arcade_clock.games.pong.planner import assess
from arcade_clock.games.pong.sim import (
    OUTCOME_LEFT_SCORES,
    OUTCOME_RIGHT_SCORES,
    PongState,
    RallyWon,
    side_of,
)
from arcade_clock.games.scene import GameScene

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer


class PongChoreographer:
    """left score = hours, right score = minutes; minute boundaries are won
    by the right side, hour boundaries by the left (the match-point beat)."""

    def __init__(self) -> None:
        self._font = Font.builtin("5x7")  # the game's own resource, not the platform's

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[PongState, float, RallyWon]:
        scene, _ = new_session(
            seed,
            self._font,
            observer=log_events,
            left_score=civil.hour,
            right_score=civil.minute,
        )
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        return OUTCOME_LEFT_SCORES if boundary_civil.minute == 0 else OUTCOME_RIGHT_SCORES

    def outcome_of(self, event: RallyWon) -> str | None:
        return OUTCOME_LEFT_SCORES if event.side == "left" else OUTCOME_RIGHT_SCORES

    def decode(self, state: PongState) -> tuple[int, int]:
        return (state.left_score, state.right_score)

    def assess(
        self, state: PongState, outcome: str, deadline: float, now: float
    ) -> Reachability:
        return assess(state, side_of(outcome), deadline, now)


if TYPE_CHECKING:
    # A real assignment, not a bare annotation: only this makes mypy check the
    # class against the Protocol. It never runs — the branch is typing-only.
    _conforms: Choreographer[PongState, float, RallyWon] = PongChoreographer()
