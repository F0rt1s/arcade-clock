"""Attract-mode cards: GAME OVER, title, optional splash, READY, and time.

The Cabinet owns WHEN a ceremony runs; this module owns what each card
looks like at a given elapsed time. Layout positions are the named
constants below — the single owner (spec §7). All title/arrow masks are
precomputed at construction because Font prewarms ASCII only and the
first ceremony must not pay lazy rasterization mid-frame.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from arcade_clock.config import ConfigError
from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.splash_animation import SplashAnimation

# Ceremony total lengths; the Cabinet reads these to know when to reveal.
DURATIONS: dict[str, float] = {
    "full": 6.0,
    "rotation": 6.0,
    "boot": 4.0,
    "manual": 4.0,
    "celebrate": 4.0,
    "short": 1.5,
}

# Phase edges (seconds of elapsed monotonic time, half-open; spec §4).
_FULL_TITLE_AT = 2.0
ROTATION_TITLE_AT = _FULL_TITLE_AT
_FULL_READY_AT = 4.5
_BOOT_READY_AT = 2.5
# The celebration an hour that MISSED its window still gets (spec §4, as
# ruled from the visual check): the full ceremony with its GAME OVER phase
# taken out, which leaves exactly the boot card's shape. Written as its own
# constant because the two are the same length by choice, not by identity.
_CELEBRATE_READY_AT = 2.5

# The same edges as one timeline per variant: (title_at, ready_at). Infinity
# is how "short" says it never leaves GAME OVER, so draw() reads one table
# instead of testing the variant name twice. An unknown variant KeyErrors
# here, as it does in the Cabinet's own maps — no caller can pass one.
_PHASES: dict[str, tuple[float, float]] = {
    "full": (_FULL_TITLE_AT, _FULL_READY_AT),
    "rotation": (_FULL_TITLE_AT, _FULL_READY_AT),
    "boot": (0.0, _BOOT_READY_AT),
    "manual": (0.0, _BOOT_READY_AT),
    # A title_at of 0.0 is how a variant says it never shows GAME OVER —
    # which is the whole of the celebration's brief.
    "celebrate": (0.0, _CELEBRATE_READY_AT),
    "short": (math.inf, math.inf),
}

_BLINK_PERIOD = 0.75
_BLINK_ON = 0.5

_GAME_OVER_Y = 24
_TITLE_CENTER_Y = 24
_SPLASH_TITLE_CENTER_Y = 8
_READY_Y = 40
_TIME_Y = 54
_FIT_LIMIT = 60  # max title width in px (2 px margins on 64)
_ARROW_GAP = 2

_GAME_OVER_COLOR: Color = (220, 50, 50)
_TITLE_COLOR: Color = (255, 176, 0)
_READY_COLOR: Color = (240, 240, 240)
_TIME_COLOR: Color = (80, 200, 255)

_READY_TEXT = "PLAYER 1 READY?"  # 15 chars x 4 px = 60 px in 4x6

_SPLASH_ROOT = Path(__file__).parent / "assets" / "splashes"

# Hand-drawn 5x7 arrows: BDF coverage of U+25BA/U+25C4 is not assumed and
# the 0xFFFD fallback box must never render (spec §7).
_ARROW_RIGHT: npt.NDArray[np.bool_] = np.array(
    [
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
    ],
    dtype=bool,
)
_ARROW_LEFT: npt.NDArray[np.bool_] = _ARROW_RIGHT[:, ::-1].copy()
_ARROW_H, _ARROW_W = _ARROW_RIGHT.shape


def _center_x(width: int, w: int) -> int:
    """Left edge that centres a `w`-wide block on a `width`-wide canvas."""
    return (width - w) // 2


def load_splash(
    filename: str, *, root: Path = _SPLASH_ROOT
) -> npt.NDArray[np.uint8]:
    """Load one registry-declared, display-ready splash image."""
    path = root / filename
    try:
        with Image.open(path) as image:
            valid = (
                image.format == "PNG"
                and image.mode == "RGB"
                and image.size == (64, 64)
            )
            if not valid:
                raise ConfigError(
                    f"game splash {filename!r} must be an exact 64x64 RGB PNG"
                )
            return np.asarray(image, dtype=np.uint8).copy()
    except OSError as exc:
        raise ConfigError(f"cannot load game splash {filename!r}: {exc}") from exc


def _text_mask(font: Font, text: str) -> npt.NDArray[np.bool_]:
    """One composed bool mask for `text` (glyphs at their advances)."""
    out = np.zeros((font.height, max(font.text_width(text), 1)), dtype=bool)
    pen = 0
    for char in text:
        glyph = font.glyph(char)
        h, w = glyph.mask.shape
        out[:h, pen : pen + w] |= glyph.mask
        pen += glyph.advance
    return out


def _title_mask(title: str, f57: Font, f46: Font) -> npt.NDArray[np.bool_]:
    """Largest of {5x7@2x, 5x7@1x, 4x6@1x} that fits _FIT_LIMIT (spec §7)."""
    if not title:
        raise ConfigError("game title must be a non-empty string")
    w57 = f57.text_width(title)
    if 2 * w57 <= _FIT_LIMIT:
        return np.repeat(np.repeat(_text_mask(f57, title), 2, axis=0), 2, axis=1)
    if w57 <= _FIT_LIMIT:
        return _text_mask(f57, title)
    if f46.text_width(title) <= _FIT_LIMIT:
        return _text_mask(f46, title)
    raise ConfigError(f"game title {title!r} fits no card size (max {_FIT_LIMIT} px)")


class CardRenderer:
    def __init__(
        self,
        titles: dict[str, str],
        *,
        splashes: dict[str, npt.NDArray[np.uint8]] | None = None,
        animations: dict[str, SplashAnimation] | None = None,
    ) -> None:
        self._f57 = Font.builtin("5x7")
        self._f46 = Font.builtin("4x6")
        self._titles = {
            key: _title_mask(title, self._f57, self._f46)
            for key, title in titles.items()
        }
        self._splashes = {} if splashes is None else splashes
        self._animations = {} if animations is None else animations
        for key, splash in self._splashes.items():
            if splash.shape != (64, 64, 3) or splash.dtype != np.uint8:
                raise ConfigError(
                    f"game splash {key!r} must be a 64x64 RGB uint8 frame"
                )
        self._game_over = _text_mask(self._f57, "GAME OVER")
        self._ready = _text_mask(self._f46, _READY_TEXT)
        # One-entry memo for the time line: the text changes once a minute
        # but every ceremony frame draws it, so composing seven glyphs per
        # frame is ~1800 wasted compositions a minute.
        self._time_key: tuple[int, int] | None = None
        self._time_mask: npt.NDArray[np.bool_] = np.zeros((0, 0), dtype=bool)
        self._time_x = 0

    def draw(
        self,
        canvas: Canvas,
        variant: str,
        elapsed: float,
        game_key: str,
        civil: datetime,
    ) -> None:
        title_at, ready_at = _PHASES[variant]
        artwork = variant in ("rotation", "manual")
        splash = self._splashes.get(game_key) if artwork else None
        animation = self._animations.get(game_key) if artwork else None
        if animation is not None and elapsed >= title_at:
            splash = animation.frame_at(elapsed - title_at)
        if splash is not None and elapsed >= title_at:
            canvas.blit(splash, 0, 0)
        else:
            canvas.clear()
        if elapsed < title_at:
            self._center(canvas, self._game_over, _GAME_OVER_Y, _GAME_OVER_COLOR)
        else:
            self._draw_title(
                canvas,
                self._titles[game_key],
                _SPLASH_TITLE_CENTER_Y if splash is not None else _TITLE_CENTER_Y,
            )
            if elapsed >= ready_at and elapsed % _BLINK_PERIOD < _BLINK_ON:
                self._center(canvas, self._ready, _READY_Y, _READY_COLOR)
        self._draw_time(canvas, civil)

    def _draw_time(self, canvas: Canvas, civil: datetime) -> None:
        key = (canvas.clock_hour(civil.hour), civil.minute)
        if key != self._time_key:
            mask = _text_mask(self._f57, f"{key[0]:02d} : {key[1]:02d}")
            self._time_key = key
            self._time_mask = mask
            self._time_x = _center_x(canvas.width, mask.shape[1])
        canvas.draw_mask(self._time_mask, self._time_x, _TIME_Y, _TIME_COLOR)

    def _center(
        self, canvas: Canvas, mask: npt.NDArray[np.bool_], y: int, color: Color
    ) -> None:
        canvas.draw_mask(mask, _center_x(canvas.width, mask.shape[1]), y, color)

    def _draw_title(
        self, canvas: Canvas, mask: npt.NDArray[np.bool_], center_y: int
    ) -> None:
        h, w = mask.shape
        x = _center_x(canvas.width, w)
        y = center_y - h // 2
        canvas.draw_mask(mask, x, y, _TITLE_COLOR)
        if w + 2 * (_ARROW_W + _ARROW_GAP) <= canvas.width:
            arrow_y = center_y - _ARROW_H // 2
            left_x = x - _ARROW_GAP - _ARROW_W
            canvas.draw_mask(_ARROW_RIGHT, left_x, arrow_y, _TITLE_COLOR)
            canvas.draw_mask(_ARROW_LEFT, x + w + _ARROW_GAP, arrow_y, _TITLE_COLOR)
