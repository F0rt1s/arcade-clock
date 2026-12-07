"""Generic glue: sim + controllers + renderer behind the scene contract.

Contains no per-game logic. Samples the clock once per update so every
controller sees the same `now`; routes the same directive object to every
controller; returns the tick's events (the director's feedback path — the
frame loop ignores return values). A caller that owns the tick's timestamp
— the M3 runtime — passes `now`; standalone use keeps the internal clock.
The observer seam is how game-specific JSONL logging happens without the
sim logging or this class knowing games.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.contract import Controller, Directive, Renderer, Simulation

StateT = TypeVar("StateT")
InputT = TypeVar("InputT")
EventT = TypeVar("EventT")


class GameScene(Generic[StateT, InputT, EventT]):
    def __init__(
        self,
        sim: Simulation[StateT, InputT, EventT],
        controllers: Sequence[Controller[StateT, InputT]],
        renderer: Renderer[StateT],
        *,
        observer: Callable[[tuple[EventT, ...], StateT], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sim = sim
        self._controllers = list(controllers)
        self._renderer = renderer
        self._observer = observer
        self._clock = clock

    @property
    def state(self) -> StateT:
        return self._sim.state

    def update(
        self,
        dt: float,
        directive: Directive | None = None,
        *,
        now: float | None = None,
    ) -> tuple[EventT, ...]:
        tick_now = self._clock() if now is None else now
        state = self._sim.state
        inputs = [
            controller.decide(state, directive, tick_now, dt)
            for controller in self._controllers
        ]
        events = self._sim.tick(inputs, dt)
        if events and self._observer is not None:
            self._observer(events, self._sim.state)  # post-tick state
        return events

    def render(self, canvas: Canvas) -> None:
        self._renderer.draw(self._sim.state, canvas)
