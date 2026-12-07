"""Gladius' clock encoding and Director adapter."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, assert_never

from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability
from arcade_clock.games.scene import GameScene

from . import new_session
from .observer import log_events
from .planner import assess
from .render import GladiusRenderer
from .sim import (
    OUTCOME_MINI_LEVEL_COMPLETE,
    BarrierDestroyed,
    BossDefeated,
    CapsuleCollected,
    EnemyDestroyed,
    GladiusEvent,
    GladiusInput,
    GladiusState,
    MiniLevelComplete,
    PowerActivated,
)

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer


class GladiusChoreographer:
    """Display ``HH:MM`` while one legal Gladius mini-level earns the minute."""

    def __init__(self) -> None:
        self._font = Font.builtin("4x6")
        self._renderer = GladiusRenderer(self._font)

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[GladiusState, GladiusInput, GladiusEvent]:
        scene, _ = new_session(
            seed,
            self._font,
            renderer=self._renderer,
            observer=log_events,
            display_hour=civil.hour,
            display_minute=civil.minute,
            elapsed_s=civil.second + civil.microsecond / 1e6,
        )
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        return OUTCOME_MINI_LEVEL_COMPLETE

    def outcome_of(self, event: GladiusEvent) -> str | None:
        if isinstance(event, MiniLevelComplete):
            return OUTCOME_MINI_LEVEL_COMPLETE
        if isinstance(
            event,
            (
                EnemyDestroyed,
                CapsuleCollected,
                PowerActivated,
                BarrierDestroyed,
                BossDefeated,
            ),
        ):
            return None
        assert_never(event)

    def decode(self, state: GladiusState) -> tuple[int, int]:
        return (state.display_hour, state.display_minute)

    def assess(
        self,
        state: GladiusState,
        outcome: str,
        deadline: float,
        now: float,
    ) -> Reachability:
        return assess(state, outcome, deadline, now)


if TYPE_CHECKING:
    _conforms: Choreographer[GladiusState, GladiusInput, GladiusEvent] = (
        GladiusChoreographer()
    )
