"""Platformer's clock encoding: the world counter IS the time."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability
from arcade_clock.games.platformer import new_session
from arcade_clock.games.platformer.observer import log_events
from arcade_clock.games.platformer.planner import assess
from arcade_clock.games.platformer.sim import (
    OUTCOME_FLAG, FlagReached, PlatformerEvent, PlatformerState, RunnerInput,
)
from arcade_clock.games.scene import GameScene

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer


class PlatformerChoreographer:
    def __init__(self) -> None:
        self._font = Font.builtin("4x6")

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[PlatformerState, RunnerInput, PlatformerEvent]:
        scene, _ = new_session(
            seed, self._font, observer=log_events,
            world_h=civil.hour, world_m=civil.minute, second=civil.second,
        )
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        return OUTCOME_FLAG

    def outcome_of(self, event: PlatformerEvent) -> str | None:
        return OUTCOME_FLAG if isinstance(event, FlagReached) else None

    def decode(self, state: PlatformerState) -> tuple[int, int]:
        return (state.world_h, state.world_m)

    def assess(
        self, state: PlatformerState, outcome: str, deadline: float, now: float
    ) -> Reachability:
        return assess(state, outcome, deadline, now)


if TYPE_CHECKING:
    _conforms: Choreographer[PlatformerState, RunnerInput, PlatformerEvent] = (
        PlatformerChoreographer()
    )
