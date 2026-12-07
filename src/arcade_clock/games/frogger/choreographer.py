"""Lily Crossing clock encoding and session wiring."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import EDGE_EPSILON, LANDING_WINDOW_S, Reachability
from arcade_clock.games.frogger.ai import FroggerController
from arcade_clock.games.frogger.render import FroggerRenderer
from arcade_clock.games.frogger.sim import DT, COURSE_COMPLETE, HOP_TICKS, FroggerEvent, FroggerSim, FroggerState, Move
from arcade_clock.games.scene import GameScene

log = logging.getLogger('clock.frogger')


def log_events(events: tuple[FroggerEvent, ...], state: FroggerState) -> None:
    for event in events:
        log.info('frogger_' + event.kind, extra={'row': event.row, 'finish_row': state.finish_row})


class FroggerChoreographer:
    def __init__(self) -> None:
        self._renderer = FroggerRenderer(Font.builtin('4x6'))

    def new_session(self, civil: datetime, seed: int) -> GameScene[FroggerState, Move, FroggerEvent]:
        sim = FroggerSim(hour=civil.hour, minute=civil.minute, seed=seed,
                         elapsed_s=civil.second + civil.microsecond / 1e6)
        return GameScene(sim, [FroggerController()], self._renderer, observer=log_events)

    def outcome_for(self, boundary_civil: datetime) -> str:
        return COURSE_COMPLETE

    def outcome_of(self, event: FroggerEvent) -> str | None:
        return COURSE_COMPLETE if event.kind == COURSE_COMPLETE else None

    def decode(self, state: FroggerState) -> tuple[int, int]:
        return state.hour, state.minute

    def assess(self, state: FroggerState, outcome: str, deadline: float, now: float) -> Reachability:
        if outcome != COURSE_COMPLETE:
            return 'unreachable'
        if state.row < state.finish_row:
            # Only count vertical hops: logs can supply horizontal motion
            # for free, including during a hop to the next river lane.
            hops = state.finish_row - state.row
            earliest = now + (state.cooldown + max(0, hops - 1) * HOP_TICKS) * DT
            if earliest > deadline + LANDING_WINDOW_S + EDGE_EPSILON:
                return 'unreachable'
        # A geometric lower bound can prove impossibility, but does not
        # promise that the traffic-dependent route will arrive in time.
        return 'unknown'


if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer
    _conforms: Choreographer[FroggerState, Move, FroggerEvent] = FroggerChoreographer()
