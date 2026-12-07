"""A scrolling window into the course, with the clock fixed above it."""
from __future__ import annotations

import numpy as np

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.frogger.sim import FroggerState, Lane, lane_pixel_offset, occupied

FROG = np.array([[1, 0, 0, 0, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0],
                 [1, 1, 1, 1, 1], [1, 0, 1, 0, 1]], dtype=bool)
TREE = np.array([[0, 0, 1, 0, 0], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1],
                 [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], dtype=bool)


class FroggerRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        self._times = tuple(f'{h:02d}:{m:02d}' for h in range(24) for m in range(60))

    def _lane(self, canvas: Canvas, lane: Lane, row: int, y: int, frame: int) -> None:
        water = lane.kind in ('river', 'turtles')
        road = lane.kind in ('road', 'trucks', 'rail')
        color = ((5, 28, 57) if water else (18, 20, 31) if road
                 else (24, 65, 44) if lane.kind == 'forest' else (29, 78, 50))
        canvas.fill_rect(3, y, 58, 6, color)
        if lane.kind == 'finish':
            for column in range(18):
                for band in range(2):
                    canvas.fill_rect(5 + column * 3, y + band * 3, 3, 3,
                                     (255, 255, 255) if (column + band) % 2 else (0, 0, 0))
            return
        if lane.kind == 'rail':
            canvas.fill_rect(3, y + 1, 58, 1, (127, 134, 142))
            canvas.fill_rect(3, y + 4, 58, 1, (127, 134, 142))
        for column in range(9):
            x = 5 + column * 6
            if water and column % 3 == 0:
                ripple_x = 3 + (column * 6 + frame // 4) % 56
                canvas.fill_rect(ripple_x, y + 3, 2, 1, (18, 65, 91))
            elif lane.kind == 'grass':
                canvas.set_pixel(x + (row % 3), y + 4, (69, 120, 63))
                if (row + column) % 13 == 0:
                    canvas.set_pixel(x + 2, y + 2, (240, 168, 109))
            elif road:
                canvas.fill_rect(x + 1, y + 5, 2, 1, (73, 66, 58))
        # Include the offscreen neighbours so objects enter/leave continuously.
        offset = round(lane_pixel_offset(lane, frame))
        for column in range(-1, 10):
            x = 5 + column * 6 + offset
            if not occupied(lane, column, frame):
                continue
            if lane.kind == 'forest':
                if lane.variant == 0:
                    canvas.fill_rect(x + 1, y + 2, 4, 3, (115, 126, 109))
                    canvas.fill_rect(x + 2, y + 1, 2, 2, (160, 165, 140))
                else:
                    canvas.draw_mask(TREE, x, y, (60, 151, 72))
                    canvas.set_pixel(x + 2, y + 4, (130, 93, 49))
            elif lane.kind == 'turtles':
                canvas.fill_rect(x + 1, y + 1, 4, 4, (53, 163, 126))
                canvas.fill_rect(x + 2, y + 2, 2, 2, (116, 203, 121))
                canvas.set_pixel(x, y + 2, (174, 221, 105))
            elif lane.kind == 'river':
                canvas.fill_rect(x, y + 1, 6, 4, (136, 81, 39))
                canvas.fill_rect(x, y + 1, 6, 1, (211, 147, 66))
                canvas.fill_rect(x + 2, y + 3, 3, 1, (83, 48, 31))
            else:
                vehicle = ((242, 189, 63) if lane.kind == 'trucks' else
                           (138, 149, 219) if lane.kind == 'rail' else (250, 97, 76))
                canvas.fill_rect(x, y + 1, 5, 4, vehicle)
                canvas.fill_rect(x + 2, y + 1, 2, 3, (68, 129, 157))
                canvas.set_pixel(x, y, (92, 101, 116))
                canvas.set_pixel(x + 4, y + 5, (92, 101, 116))

    def draw(self, state: FroggerState, canvas: Canvas) -> None:
        canvas.clear((3, 7, 14))
        camera_y = round(50 + state.camera)
        first = max(0, int(state.camera // 6) - 2)
        for row in range(first, first + 13):
            y = camera_y - row * 6
            if -5 <= y < 64:
                self._lane(canvas, state.lane(row), row, y, state.frame)
        frog_x, frog_y = state.visual_position
        x = 5 + round(frog_x)
        y = camera_y - round(frog_y + state.hop_lift)
        canvas.draw_mask(FROG, x, y, (186, 255, 83))
        canvas.set_pixel(x, y, (250, 255, 219))
        canvas.set_pixel(x + 4, y, (250, 255, 219))
        if state.flash:
            kind, column, row = state.effect
            ex, ey = 7 + column * 6, round(52 - row * 6 + state.camera)
            radius = 3 + (24 - state.flash) // 3
            for dx, dy in ((-radius, 0), (radius, 0), (0, -radius), (0, radius)):
                canvas.set_pixel(ex + dx, ey + dy, (255, 219, 104) if kind == 'finish' else (85, 185, 221))
        canvas.fill_rect(0, 10, 3, 51, (3, 7, 14))
        canvas.fill_rect(61, 10, 3, 51, (3, 7, 14))
        # Paint the fixed HUD last, so no scrolling terrain can touch it.
        canvas.fill_rect(0, 0, 64, 10, (3, 7, 14))
        canvas.draw_text(self._font, 22, 1, (215, 255, 191), self._times[canvas.clock_hour(state.hour) * 60 + state.minute])
        canvas.draw_mask(FROG, 4, 2, (143, 240, 59))
        canvas.draw_text(self._font, 49, 1, (88, 150, 113), 'LVL')
        canvas.fill_rect(3, 9, 58, 1, (39, 92, 75))
        canvas.fill_rect(0, 61, 64, 3, (3, 7, 14))
        canvas.fill_rect(3, 62, 58, 1, (35, 58, 49))
        progress = state.row - (state.finish_row - 60)
        canvas.fill_rect(3, 62, round(58 * progress / 60), 1, (248, 202, 87))
