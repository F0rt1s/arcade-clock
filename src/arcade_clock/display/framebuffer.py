"""numpy-backed 64x64 framebuffer. All drawing clips silently at the edges."""

from __future__ import annotations

import numpy as np

Color = tuple[int, int, int]


def _require_bool(mask: np.ndarray) -> None:
    # An integer mask would be interpreted as numpy fancy indexing and paint
    # the wrong rows silently — fail loudly instead.
    if mask.dtype != np.bool_:
        raise TypeError(f"mask must be dtype bool, got {mask.dtype}")


def _clip_span(dst_size: int, pos: int, span: int) -> tuple[int, int, int, int] | None:
    """Intersect [pos, pos+span) with [0, dst_size). Returns
    (dst_start, dst_end, src_start, src_end) or None when empty."""
    start = max(pos, 0)
    end = min(pos + span, dst_size)
    if end <= start:
        return None
    return start, end, start - pos, end - pos


class Canvas:
    def __init__(self, width: int = 64, height: int = 64, *, hour_format: int = 24) -> None:
        self.width = width
        self.height = height
        self.hour_format = hour_format
        self.buffer = np.zeros((height, width, 3), dtype=np.uint8)

    def clock_hour(self, hour: int) -> int:
        """Format a clock's hour for this display, leaving simulation time intact."""
        return (hour % 12 or 12) if self.hour_format == 12 else hour

    def clear(self, color: Color = (0, 0, 0)) -> None:
        if color == (0, 0, 0):
            # The default, and M5 put clear() on per-frame paths: fill(0) is
            # a memset where the broadcast assign builds a temporary first
            # (12.5 us / 251 B -> 0.23 us / 0 B).
            self.buffer.fill(0)
            return
        self.buffer[:, :] = color

    def set_pixel(self, x: int, y: int, color: Color) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.buffer[y, x] = color

    def fill_rect(self, x: int, y: int, w: int, h: int, color: Color) -> None:
        xs = _clip_span(self.width, x, w)
        ys = _clip_span(self.height, y, h)
        if xs and ys:
            self.buffer[ys[0] : ys[1], xs[0] : xs[1]] = color

    def draw_mask(self, mask: np.ndarray, x: int, y: int, color: Color) -> None:
        """Paint `color` where `mask` is True, top-left anchored at (x, y)."""
        _require_bool(mask)
        h, w = mask.shape
        xs = _clip_span(self.width, x, w)
        ys = _clip_span(self.height, y, h)
        if not (xs and ys):
            return
        region = self.buffer[ys[0] : ys[1], xs[0] : xs[1]]
        submask = mask[ys[2] : ys[3], xs[2] : xs[3]]
        # copyto over a where= mask, not boolean-index assignment: the latter
        # materializes the selected pixels as an intermediate array, which on
        # a full title mask is ~7 KB per call against 136 B here (and 3.0 us
        # against 4.3 us). The trailing axis is broadcast, so the (3,) colour
        # and the (h, w, 1) mask both stretch over the region's channels.
        np.copyto(region, np.array(color, dtype=np.uint8), where=submask[:, :, None])

    def blit(self, sprite: np.ndarray, x: int, y: int, mask: np.ndarray | None = None) -> None:
        if mask is not None:
            _require_bool(mask)
        h, w = sprite.shape[:2]
        xs = _clip_span(self.width, x, w)
        ys = _clip_span(self.height, y, h)
        if not (xs and ys):
            return
        region = self.buffer[ys[0] : ys[1], xs[0] : xs[1]]
        src = sprite[ys[2] : ys[3], xs[2] : xs[3]]
        if mask is None:
            region[:, :] = src
        else:
            m = mask[ys[2] : ys[3], xs[2] : xs[3]]
            region[m] = src[m]

    def draw_text(self, font, x: int, y: int, color: Color, text: str) -> int:
        """Draw `text` with `y` as the TOP of the line box (not a baseline).

        `font` is duck-typed: it needs only `glyph(char)` returning an object
        with `.mask` (bool ndarray) and `.advance` (int). Returns the total
        advance width, including glyphs that clipped away at the edges.
        """
        pen = x
        for char in text:
            glyph = font.glyph(char)
            self.draw_mask(glyph.mask, pen, y, color)
            pen += glyph.advance
        return pen - x
