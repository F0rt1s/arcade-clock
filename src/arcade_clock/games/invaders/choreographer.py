"""Pixel Invasion clock encoding and session construction."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability
from arcade_clock.games.invaders import new_session
from arcade_clock.games.invaders.observer import log_events
from arcade_clock.games.invaders.planner import assess
from arcade_clock.games.invaders.sim import (
    OUTCOME_WAVE_COMPLETE,
    InvadersEvent,
    InvadersInput,
    InvadersState,
    Theme,
    WaveComplete,
)
from arcade_clock.games.scene import GameScene

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer


class InvadersChoreographer:
    def __init__(self) -> None:
        self._font = Font.builtin("4x6")
        self._previous_theme: Theme | None = None

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[InvadersState, InvadersInput, InvadersEvent]:
        scene, sim = new_session(
            seed,
            self._font,
            observer=log_events,
            wave_h=civil.hour,
            wave_m=civil.minute,
            elapsed_s=civil.second + civil.microsecond / 1e6,
            excluded_theme=self._previous_theme,
        )
        self._previous_theme = sim.state.theme
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        return OUTCOME_WAVE_COMPLETE

    def outcome_of(self, event: InvadersEvent) -> str | None:
        return OUTCOME_WAVE_COMPLETE if isinstance(event, WaveComplete) else None

    def decode(self, state: InvadersState) -> tuple[int, int]:
        return state.wave_h, state.wave_m

    def assess(
        self,
        state: InvadersState,
        outcome: str,
        deadline: float,
        now: float,
    ) -> Reachability:
        return assess(state, outcome, deadline, now)


if TYPE_CHECKING:
    _conforms: Choreographer[InvadersState, InvadersInput, InvadersEvent] = (
        InvadersChoreographer()
    )
