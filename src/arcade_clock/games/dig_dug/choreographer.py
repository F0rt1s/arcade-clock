"""Clock encoding, conservative reachability and game-session wiring."""
from datetime import datetime
import logging
from typing import TYPE_CHECKING
from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability, LANDING_WINDOW_S, EDGE_EPSILON
from arcade_clock.games.scene import GameScene
from arcade_clock.games.dig_dug.sim import DigSim, DigState, DigInput, DigEvent, COMPLETE, DT, ROCK_DELIVERY_TICKS, FINAL_ROW
from arcade_clock.games.dig_dug.ai import DigController
from arcade_clock.games.dig_dug.render import DigRenderer

log = logging.getLogger('clock.dig_dug')


def log_events(events: tuple[DigEvent, ...], state: DigState) -> None:
    for event in events:
        log.info('dig_dug_' + event.kind, extra={'hour': state.hour, 'minute': state.minute})


class DigChoreographer:
    def __init__(self) -> None:
        self._renderer = DigRenderer(Font.builtin('4x6'))

    def new_session(self, civil: datetime, seed: int) -> GameScene[DigState, DigInput, DigEvent]:
        sim = DigSim(civil.hour, civil.minute, seed, civil.second + civil.microsecond / 1e6)
        return GameScene(sim, [DigController()], self._renderer, observer=log_events)

    def outcome_for(self, boundary_civil: datetime) -> str:
        return COMPLETE

    def outcome_of(self, event: DigEvent) -> str | None:
        return COMPLETE if event.kind == COMPLETE else None

    def decode(self, state: DigState) -> tuple[int, int]:
        return state.hour, state.minute

    def assess(self, state: DigState, outcome: str, deadline: float, now: float) -> Reachability:
        if outcome != COMPLETE:
            return 'unreachable'
        # A lower bound only: planning a route or defeating other monsters can
        # take longer. A very late cold start should use the platform fallback.
        if state.rock_phase == 'rest':
            ticks = ROCK_DELIVERY_TICKS
        elif state.rock_phase == 'shake':
            ticks = state.rock_timer + 6
        elif state.rock_phase == 'fall':
            ticks = (FINAL_ROW * 6 - state.rock_y) // 2
        else:
            return 'unknown'
        if now + ticks * DT > deadline + LANDING_WINDOW_S + EDGE_EPSILON:
            return 'unreachable'
        return 'unknown'

if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer
    _conforms: Choreographer[DigState, DigInput, DigEvent] = DigChoreographer()
