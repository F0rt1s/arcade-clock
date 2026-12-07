"""Clock and current temperature composed within every weather landscape."""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.landscape.models import LandscapeSnapshot

_CREAM: Color = (244, 238, 209)
_SHADOW: Color = (29, 46, 57)
_MUTED: Color = (113, 142, 149)

# Ivory, sand, quiet hour marks and ink follow the landscape's solar palette.
_ANALOG_PALETTES: dict[str, tuple[Color, Color, Color, Color]] = {
    'day': ((229,229,201), (211,178,120), (167,194,188), (44,67,76)),
    'dawn': ((234,217,186), (205,164,128), (169,166,179), (58,61,82)),
    'sunset': ((240,215,178), (211,169,131), (177,165,178), (67,58,77)),
    'night': ((207,214,197), (192,167,121), (99,128,144), (17,31,46)),
}
_HOUR_MARKS = ((0,-10), (5,-9), (9,-5), (10,0), (9,5), (5,9),
               (0,10), (-5,9), (-9,5), (-10,0), (-9,-5), (-5,-9))

# Each origin fits the setting's open water. Narrow canals and land scenes have
# no reflection. The water mask clips pond edges, boats, bridges and banks.
_REFLECTIONS = {
    'lake': (26, 47), 'city': (26, 52), 'ocean': (26, 42),
    'desert': (26, 49), 'harbor': (39, 49), 'garden': (25, 51),
}


class SceneClock:
    def __init__(self) -> None:
        self._font = Font.builtin('4x6')
        self._time = ''
        self._small = np.zeros((6, 20), dtype=bool)
        self._large = np.zeros((12, 40), dtype=bool)

    def _mask(self, text: str) -> np.ndarray:
        mask = np.zeros((self._font.height, self._font.text_width(text)), dtype=bool)
        x = 0
        for char in text:
            glyph = self._font.glyph(char)
            mask[:, x:x+glyph.mask.shape[1]] |= glyph.mask
            x += glyph.advance
        return mask

    @staticmethod
    def _lettering(canvas: Canvas, mask: np.ndarray, x: int, y: int, color: Color) -> None:
        # A one-pixel outline keeps the actual glyphs visible through clouds,
        # precipitation and bright snow without introducing a rectangular HUD.
        for dx, dy in ((-1,0),(1,0),(0,-1),(0,1)):
            canvas.draw_mask(mask, x+dx, y+dy, _SHADOW)
        canvas.draw_mask(mask, x, y, color)

    def draw(self, canvas: Canvas, snapshot: LandscapeSnapshot, civil: datetime,
             elapsed: float, style: str, theme: str,
             water_mask: np.ndarray | None, *, sky_phase: str = 'day') -> None:
        time = f'{canvas.clock_hour(civil.hour):02d}:{civil.minute:02d}'
        if time != self._time:
            self._time = time
            self._small = self._mask(time)
            self._large = self._small.repeat(2, axis=0).repeat(2, axis=1)
        if style == 'analog':
            self._analog(canvas, civil, sky_phase)
            ivory, _, _, ink = _ANALOG_PALETTES[sky_phase]
            x = (64-self._small.shape[1])//2
            # A small caption with a directional shadow keeps the open dial
            # airy; a full outline around these tiny digits looks crowded.
            canvas.draw_mask(self._small, x+1, 27, ink)
            canvas.draw_mask(self._small, x, 26, ivory)
        else:
            self._lettering(canvas, self._large, (64-self._large.shape[1])//2, 4, _CREAM)
        if theme in _REFLECTIONS:
            self._reflection(canvas, elapsed, _REFLECTIONS[theme], water_mask)
        self._temperature(canvas, snapshot)

    def _reflection(self, canvas: Canvas, elapsed: float, origin: tuple[int, int],
                    water_mask: np.ndarray | None) -> None:
        # A faint, broken reflection drifts by one pixel and fades into the water.
        left, top = origin
        for row, pixels in enumerate(self._small[::-1]):
            if row in (1, 4):
                continue
            y = top+row
            offset = round(math.sin(elapsed/3+row*.8))
            for column in np.flatnonzero(pixels):
                x = left+int(column)+offset
                if water_mask is not None and not water_mask[y, x]:
                    continue
                original = canvas.buffer[y, x].astype(float)
                strength = .24-row*.025
                canvas.buffer[y, x] = np.rint(original*(1-strength)+np.array(_CREAM)*strength).astype(np.uint8)

    def _temperature(self, canvas: Canvas, snapshot: LandscapeSnapshot) -> None:
        weather = snapshot.weather
        temperature = '--' if weather is None else str(round(weather.temperature_c))
        mask = self._mask(temperature+'C')
        self._lettering(canvas, mask, 2, 50, _CREAM if weather else _MUTED)

    @staticmethod
    def _analog(canvas: Canvas, civil: datetime, sky_phase: str = 'day') -> None:
        # An open dial lets the sky, clouds and birds remain part of the clock.
        # Four short cardinal marks anchor eight quiet pixels, without a bezel.
        cx, cy = 31, 13
        ivory, sand, muted, ink = _ANALOG_PALETTES[sky_phase]
        for index, (dx, dy) in enumerate(_HOUR_MARKS):
            marks = [(cx+dx, cy+dy)]
            cardinal = index % 3 == 0
            if cardinal:
                marks.append((cx+round(dx*.9), cy+round(dy*.9)))
            for x, y in marks:
                canvas.set_pixel(x, y+1, ink)
            for x, y in marks:
                canvas.set_pixel(x, y, ivory if cardinal else muted)

        hands: list[tuple[list[tuple[int, int]], Color]] = []
        for value, length, color in ((civil.hour%12+civil.minute/60, 5, sand),
                                     (civil.minute/5, 7, ivory)):
            angle = math.pi*value/6
            points = []
            for step in range(length+1):
                x = cx+round(step*math.sin(angle))
                y = cy-round(step*math.cos(angle))
                points.append((x, y))
                if length == 5 and 1 <= step <= 3:
                    # A wider root distinguishes the short hour hand even when
                    # both hands point almost the same way; its tip stays fine.
                    points.append((x+round(math.cos(angle)), y+round(math.sin(angle))))
            hands.append((points, color))
        # A one-pixel directional shadow separates the hands from bright clouds
        # and snow without the heavy silhouette of an outline on every side.
        for points, _ in hands:
            for x, y in points:
                for dx, dy in ((1,0), (0,1)):
                    canvas.set_pixel(x+dx, y+dy, ink)
        for points, color in hands:
            for x, y in points:
                canvas.set_pixel(x, y, color)
        canvas.set_pixel(cx, cy, ivory)
