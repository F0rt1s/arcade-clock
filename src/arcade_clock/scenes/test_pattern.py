"""Milestone-1 scene: border, RGB bars, live Europe/Berlin clock digits."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from arcade_clock.clock import BERLIN
from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas

TEXT_Y = 20  # top row of the clock digits, shared with the tests

_WHITE = (255, 255, 255)
_RED = (255, 0, 0)
_GREEN = (0, 255, 0)
_BLUE = (0, 0, 255)


class ClockPatternScene:
    def __init__(self, font: Font, *, now: Callable[[], datetime] | None = None) -> None:
        self._font = font
        self._now = now or (lambda: datetime.now(tz=BERLIN))
        self._key: tuple[int, int, bool] | None = None
        self._text = ""
        self._layout: tuple[str, int] | None = None  # (text, canvas width)
        self._text_x = 0
        self._tick()

    def update(self, dt: float, directive: object = None) -> None:
        self._tick()

    def _tick(self) -> None:
        self._time = self._now().astimezone(BERLIN)

    def render(self, canvas: Canvas) -> None:
        t = self._time
        key = (canvas.clock_hour(t.hour), t.minute, t.second % 2 == 0)
        if key != self._key:  # rebuild strings only when the display changes
            self._key = key
            separator = ":" if key[2] else " "
            self._text = f"{key[0]:02d}{separator}{key[1]:02d}"
        # Geometry comes from the canvas we are handed — the display layer owns
        # the panel size. Centering is recomputed only when text or width change.
        if self._layout != (self._text, canvas.width):
            self._layout = (self._text, canvas.width)
            self._text_x = (canvas.width - self._font.text_width(self._text)) // 2

        canvas.clear()
        canvas.fill_rect(0, 0, canvas.width, 1, _WHITE)
        canvas.fill_rect(0, canvas.height - 1, canvas.width, 1, _WHITE)
        canvas.fill_rect(0, 0, 1, canvas.height, _WHITE)
        canvas.fill_rect(canvas.width - 1, 0, 1, canvas.height, _WHITE)
        canvas.fill_rect(2, 45, 20, 17, _RED)
        canvas.fill_rect(22, 45, 20, 17, _GREEN)
        canvas.fill_rect(42, 45, 20, 17, _BLUE)
        canvas.draw_text(self._font, self._text_x, TEXT_Y, _WHITE, self._text)
