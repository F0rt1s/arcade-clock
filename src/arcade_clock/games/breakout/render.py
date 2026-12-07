"""Breakout's frame: status row, top wall, the coloured wall, paddle, ball.

Pong's discipline (spec 8): a preallocated background blitted with
`np.copyto`, then a Python loop issuing at most 48 rectangle fills — one
per live brick — plus up to 64 one-pixel cosmetic fragments. The status row's
nine glyphs are composed
into ONE mask and rebuilt only when the level changes, and the drop
animation, which lifts the whole wall above the top wall and lets it
descend into place.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.games.breakout.effects import palette
from arcade_clock.games.breakout.sim import (
    BALL_SIZE,
    BRICK_H,
    BRICK_W,
    CELL_H,
    DROP_DURATION_S,
    GRID_TOP,
    MAX_ROWS,
    PADDLE_HEIGHT,
    PADDLE_WIDTH,
    PADDLE_Y,
    TOP_WALL_Y,
    BreakoutState,
    brick_rect,
)

_WHITE: Color = (255, 255, 255)
_TOP_WALL: Color = (60, 60, 60)  # dim: the ceiling is furniture, not play

# The status row owns y 0-7 and the 4x6 font is six rows tall, so one pixel
# of margin above and below centres it and leaves y=7 clear of the top wall.
_STATUS_Y = 1

# Pixel geometry, fixed at import: the sim's float constants as draw sizes.
_WALL_Y = int(TOP_WALL_Y)
# The playfield's first row. Bricks clip HERE, not at the panel edge, which
# is why the drop cannot be left to fill_rect alone.
_PLAY_TOP = _WALL_Y + 1
_BRICK_W = int(BRICK_W)
_BRICK_H = int(BRICK_H)
_BALL = int(BALL_SIZE)
_BALL_HALF = _BALL // 2
_PADDLE_W = int(PADDLE_WIDTH)
_PADDLE_H = int(PADDLE_HEIGHT)
_PADDLE_TOP = int(PADDLE_Y)
_PADDLE_HALF = PADDLE_WIDTH / 2

# How far above home a wall starts its drop: the grid's own height plus the
# gap down to it, so the animation opens with every brick off screen and
# ends — at drop_seconds_remaining 0 — with the wall exactly in place.
_DROP_SPAN = GRID_TOP + MAX_ROWS * CELL_H


def _compose(font: Font, text: str) -> npt.NDArray[np.bool_]:
    """`text` as ONE bool mask, laid out exactly as `Canvas.draw_text` would.

    Composing once and blitting once is the whole point of caching the
    status row: the level changes once a minute, so drawing eleven glyphs
    per frame would repeat the same 1800 masked copies to no effect. The
    mask is sized from the glyphs' real extents rather than from the sum of
    their advances, so a font whose glyphs overhang their advance composes
    the same picture `draw_text` would paint instead of a truncated one.
    """
    placed = []
    pen = 0
    for char in text:
        glyph = font.glyph(char)
        placed.append((pen, glyph.mask))
        pen += glyph.advance
    width = max((x + mask.shape[1] for x, mask in placed), default=0)
    composed: npt.NDArray[np.bool_] = np.zeros((font.height, width), dtype=bool)
    for x, mask in placed:
        composed[: mask.shape[0], x : x + mask.shape[1]] |= mask
    return composed


class BreakoutRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        # Static background (black playfield plus the 1 px top wall) built
        # once and blitted per frame, as Pong does with its net. Lazy and
        # keyed to canvas size, so the renderer never assumes 64x64.
        self._bg: npt.NDArray[np.uint8] | None = None
        # The status row, cached against the level it was composed for.
        self._level: tuple[int, int] | None = None
        self._status: npt.NDArray[np.bool_] | None = None
        self._status_x = 0

    def _layout(self, canvas: Canvas) -> None:
        bg = np.zeros((canvas.height, canvas.width, 3), dtype=np.uint8)
        bg[_WALL_Y, :] = _TOP_WALL
        self._bg = bg
        # The cached x centres the text on the OLD canvas; drop the whole
        # cache rather than leave the row hanging off the new one.
        self._level = None

    def _compose_status(self, state: BreakoutState, canvas: Canvas) -> None:
        level = (canvas.clock_hour(state.level_h), state.level_m)
        if level == self._level:
            return
        text = f"LVL {level[0]:02d}:{level[1]:02d}"
        self._level = level
        self._status = _compose(self._font, text)
        self._status_x = (canvas.width - self._font.text_width(text)) // 2

    def draw(self, state: BreakoutState, canvas: Canvas) -> None:
        if self._bg is None or self._bg.shape[:2] != (canvas.height, canvas.width):
            self._layout(canvas)
            assert self._bg is not None
        self._compose_status(state, canvas)
        assert self._status is not None
        np.copyto(canvas.buffer, self._bg)
        # Zero outside the drop phase — the sim parks the timer at 0.0 the
        # moment the wall lands — so the same expression draws every frame
        # and the renderer needs no phase test of its own.
        lift = state.drop_seconds_remaining / DROP_DURATION_S * _DROP_SPAN
        for particle in state.debris:
            fade = min(1.0, (1.5 - particle.age) / 0.4)
            red, green, blue = particle.color
            color = (round(red * fade), round(green * fade), round(blue * fade))
            canvas.fill_rect(round(particle.x), round(particle.y), 1, 1, color)
        colors = palette(state.level_m)
        for row, col in state.brick_cells():
            x0, y0, _, _ = brick_rect(row, col)
            top = round(y0 - lift)
            # Clip against the top wall by hand: fill_rect clips at the
            # panel edge and the ceiling is y=9, not y=0. A brick still
            # fully above it leaves a non-positive height, which fill_rect
            # drops — so nothing can wrap round to the bottom of the panel.
            y = max(top, _PLAY_TOP)
            canvas.fill_rect(int(x0), y, _BRICK_W, top + _BRICK_H - y, colors[row])
        canvas.fill_rect(
            round(state.paddle_x - _PADDLE_HALF),
            _PADDLE_TOP,
            _PADDLE_W,
            _PADDLE_H,
            _WHITE,
        )
        # One ball rect for both poses: attached, the sim holds the centre
        # flush on the paddle's top edge, so "on the paddle" needs no case.
        canvas.fill_rect(
            round(state.ball_x) - _BALL_HALF,
            round(state.ball_y) - _BALL_HALF,
            _BALL,
            _BALL,
            _WHITE,
        )
        canvas.draw_mask(self._status, self._status_x, _STATUS_Y, _WHITE)
