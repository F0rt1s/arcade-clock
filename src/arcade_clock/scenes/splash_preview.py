"""Hold a static splash, or repeat an animated title/READY phase for review."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from arcade_clock.cards import DURATIONS, ROTATION_TITLE_AT, CardRenderer
from arcade_clock.clock import ClockSample, WallClock
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.splash_animation import SplashAnimation

_READY_PHASE_AT = 4.5


class SplashPreviewScene:
    def __init__(
        self,
        game_key: str,
        title: str,
        splash: npt.NDArray[np.uint8],
        clock: WallClock,
        *,
        animation: SplashAnimation | None = None,
    ) -> None:
        self._game_key = game_key
        self._cards = CardRenderer(
            {game_key: title}, splashes={game_key: splash},
            animations={} if animation is None else {game_key: animation},
        )
        self._animated = animation is not None
        self._clock = clock
        self._elapsed = ROTATION_TITLE_AT if self._animated else _READY_PHASE_AT
        self._sample: ClockSample = clock.sample()

    def update(self, dt: float, directive: object = None) -> None:
        self._elapsed += dt
        if self._animated:
            length = DURATIONS["rotation"] - ROTATION_TITLE_AT
            self._elapsed = ROTATION_TITLE_AT + (self._elapsed - ROTATION_TITLE_AT) % length
        self._sample = self._clock.sample()

    def render(self, canvas: Canvas) -> None:
        self._cards.draw(
            canvas,
            "rotation",
            self._elapsed,
            self._game_key,
            self._sample.civil,
        )
