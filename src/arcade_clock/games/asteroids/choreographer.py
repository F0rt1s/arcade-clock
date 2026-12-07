"""Asteroids' clock encoding: the wave counter is the time it displays."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.asteroids import new_session
from arcade_clock.games.asteroids.observer import log_events
from arcade_clock.games.asteroids.planner import assess
from arcade_clock.games.asteroids.sim import (
    OUTCOME_WAVE_CLEAR,
    AsteroidsEvent,
    AsteroidsInput,
    AsteroidsState,
    WaveCleared,
)
from arcade_clock.games.contract import Reachability
from arcade_clock.games.scene import GameScene

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer


class AsteroidsChoreographer:
    """wave counter = HH:MM, kill count = the seconds register (spec §2)."""

    def __init__(self) -> None:
        self._font = Font.builtin("4x6")  # the game's own resource, not the platform's

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[AsteroidsState, AsteroidsInput, AsteroidsEvent]:
        """The wave displaying `civil`, opened `civil`'s seconds into it.

        Both halves of the encoding come out of the same construction: the
        counter is set from the hour and minute, and the elapsed seconds ARE
        the kill count, so the seconds register needs no separate argument —
        the sim derives `kills = int(elapsed_s)` and fast-forwards the wave
        to that kill.

        The microsecond term rides along rather than rounding: a session
        built at :59.999999 is 59.999999 s into its wave, still kill 59.
        Rounding to the nearest second could reach 60.0, which the sim
        rejects outright (a wave IS 60 seconds) — and would also mean a
        session built before a second had elapsed opening on that second's
        kill, i.e. the register running early.
        """
        scene, _ = new_session(
            seed,
            self._font,
            observer=log_events,
            wave_h=civil.hour,
            wave_m=civil.minute,
            elapsed_s=civil.second + civil.microsecond / 1e6,
        )
        return scene

    def outcome_for(self, boundary_civil: datetime) -> str:
        """One wave, one minute — hours included (spec §2).

        Pong's hour has its own beat because its two scores advance
        separately; Asteroids' counter is a single minute-of-day register
        that rolls the hour by itself, so there is nothing for a second
        outcome to name. The hour's ceremony is the platform's swap.
        """
        return OUTCOME_WAVE_CLEAR

    def outcome_of(self, event: AsteroidsEvent) -> str | None:
        """Only the clear advances the clock. Kills, deaths and respawns are
        the game playing: neutral to the director, and still visible to the
        observer through the normal event path."""
        return OUTCOME_WAVE_CLEAR if isinstance(event, WaveCleared) else None

    def decode(self, state: AsteroidsState) -> tuple[int, int]:
        return (state.wave_h, state.wave_m)

    def assess(
        self, state: AsteroidsState, outcome: str, deadline: float, now: float
    ) -> Reachability:
        """`outcome` carries no information here — the vocabulary is the one
        string `outcome_for` returns — so the planner is asked the only
        question there is: can this wave still clear inside the window?"""
        return assess(state, deadline, now)


if TYPE_CHECKING:
    # A real assignment, not a bare annotation: only this makes mypy check the
    # class against the Protocol. It never runs — the branch is typing-only.
    _conforms: Choreographer[AsteroidsState, AsteroidsInput, AsteroidsEvent] = (
        AsteroidsChoreographer()
    )
