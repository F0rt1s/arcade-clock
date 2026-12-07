"""One-shot identity splash shown before the configured clock scene."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color

_BACKGROUND: Color = (2, 4, 12)
_AMBER: Color = (255, 176, 0)
_CYAN: Color = (80, 200, 255)
_VERSION_COLOR: Color = (150, 160, 180)
_DURATION = 2.0


class Scene(Protocol):
    def update(self, dt: float, directive: Any = None) -> Any: ...

    def render(self, canvas: Canvas) -> None: ...


def _text_mask(font: Font, text: str) -> npt.NDArray[np.bool_]:
    mask = np.zeros((font.height, font.text_width(text)), dtype=bool)
    pen = 0
    for char in text:
        glyph = font.glyph(char)
        height, width = glyph.mask.shape
        mask[:height, pen : pen + width] |= glyph.mask
        pen += glyph.advance
    return mask


class StartupSplashScene:
    """Render the Arcade Clock identity before handing off to another scene."""

    def __init__(self, scene: Scene, version: str) -> None:
        self._scene = scene
        self._remaining = _DURATION
        self._f57 = Font.builtin("5x7")
        self._f46 = Font.builtin("4x6")
        self._arcade = _text_mask(self._f57, "ARCADE")
        clock = _text_mask(self._f57, "CLOCK")
        self._clock = np.repeat(np.repeat(clock, 2, axis=0), 2, axis=1)
        self._version = f"v{version}"

    def update(self, dt: float, directive: object = None) -> None:
        if self._remaining <= 0.0:
            self._scene.update(dt, directive)
            return
        self._remaining -= dt
        if self._remaining <= 0.0:
            overshoot = -self._remaining
            self._remaining = 0.0
            self._scene.update(overshoot, directive)

    @property
    def active_scene(self) -> Scene | None:
        return self._scene if self._remaining <= 0 else None

    def close(self, *, wait: bool = True) -> None:
        from arcade_clock.faces import close_scene

        close_scene(self._scene, wait=wait)

    @property
    def closed(self) -> bool:
        from arcade_clock.faces import scene_closed

        return scene_closed(self._scene)

    def render(self, canvas: Canvas) -> None:
        if self._remaining <= 0.0:
            self._scene.render(canvas)
            return
        canvas.clear(_BACKGROUND)
        canvas.draw_mask(
            self._arcade,
            (canvas.width - self._arcade.shape[1]) // 2,
            10,
            _AMBER,
        )
        canvas.draw_mask(
            self._clock,
            (canvas.width - self._clock.shape[1]) // 2,
            24,
            _CYAN,
        )
        version_x = (canvas.width - self._f46.text_width(self._version)) // 2
        canvas.draw_text(self._f46, version_x, 50, _VERSION_COLOR, self._version)
