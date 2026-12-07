"""Classic cabinet look: white on black, dashed net, score digits on top."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.pong.sim import (
    BALL_SIZE,
    PADDLE_HEIGHT,
    PADDLE_INSET,
    PADDLE_WIDTH,
    PongState,
)

_WHITE = (255, 255, 255)
_NET = (100, 100, 100)
_SCORE_Y = 2

# Pixel geometry, fixed at import: the sim's float constants as draw sizes.
_BALL = int(BALL_SIZE)
_BALL_HALF = _BALL // 2
_PADDLE_W = int(PADDLE_WIDTH)
_PADDLE_H = int(PADDLE_HEIGHT)
_INSET = int(PADDLE_INSET)
_PADDLE_HALF = PADDLE_HEIGHT / 2


class PongRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        self._digits_w = font.text_width("00")
        # Static background (black field + dashed net) rendered once and
        # blitted per frame — the net alone would otherwise cost 16 fill_rect
        # calls every tick. Built lazily on first draw, keyed to canvas size.
        self._bg: npt.NDArray[np.uint8] | None = None
        self._left_x = 0
        self._right_x = 0
        self._left_score = -1  # sentinel: no score string built yet
        self._right_score = -1
        self._left_text = ""
        self._right_text = ""

    def _layout(self, canvas: Canvas) -> None:
        bg = np.zeros((canvas.height, canvas.width, 3), dtype=np.uint8)
        net_x = canvas.width // 2
        bg[0::4, net_x] = _NET  # 2 px dash, 2 px gap
        bg[1::4, net_x] = _NET
        self._bg = bg
        self._left_x = canvas.width // 4 - self._digits_w // 2
        self._right_x = 3 * canvas.width // 4 - self._digits_w // 2

    def draw(self, state: PongState, canvas: Canvas) -> None:
        if self._bg is None or self._bg.shape[:2] != (canvas.height, canvas.width):
            self._layout(canvas)
            assert self._bg is not None
        hour = canvas.clock_hour(state.left_score % 100)
        if hour != self._left_score:  # rebuild only when displayed digits change
            self._left_score = hour
            self._left_text = f"{hour:02d}"
        if state.right_score != self._right_score:
            self._right_score = state.right_score
            self._right_text = f"{state.right_score % 100:02d}"
        np.copyto(canvas.buffer, self._bg)
        canvas.fill_rect(
            round(state.ball_x) - _BALL_HALF,
            round(state.ball_y) - _BALL_HALF,
            _BALL,
            _BALL,
            _WHITE,
        )
        canvas.fill_rect(
            _INSET,
            round(state.left_paddle_y - _PADDLE_HALF),
            _PADDLE_W,
            _PADDLE_H,
            _WHITE,
        )
        canvas.fill_rect(
            canvas.width - _INSET - _PADDLE_W,
            round(state.right_paddle_y - _PADDLE_HALF),
            _PADDLE_W,
            _PADDLE_H,
            _WHITE,
        )
        canvas.draw_text(self._font, self._left_x, _SCORE_Y, _WHITE, self._left_text)
        canvas.draw_text(self._font, self._right_x, _SCORE_Y, _WHITE, self._right_text)
