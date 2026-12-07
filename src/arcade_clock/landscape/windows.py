"""Rare room-light changes, paced across the whole scene in real elapsed time."""
from __future__ import annotations

import random

Point = tuple[int, int]


class WindowLights:
    def __init__(self) -> None:
        self._context: tuple[str, bool] | None = None
        self._previous = 0.0
        self._next_change = 0.0
        self._lit: dict[Point, bool] = {}
        self._last_window: Point | None = None
        self._random = random.Random(0)

    def update(self, theme: str, night: bool, elapsed: float) -> None:
        elapsed = max(0.0, elapsed)
        context = (theme, night)
        if context != self._context or elapsed < self._previous:
            self._lit.clear()
            self._last_window = None
            self._random.seed(f'landscape-windows:{theme}')
            self._next_change = elapsed + self._random.randint(240, 480)
        self._context, self._previous = context, elapsed
        if not night:
            return
        while self._lit and elapsed >= self._next_change:
            # One room across the entire scene, even in the dense city skyline.
            # Avoid selecting the same room twice in a row where possible.
            choices = [key for key in self._lit if key != self._last_window]
            key = self._random.choice(choices or list(self._lit))
            self._lit[key] = not self._lit[key]
            self._last_window = key
            self._next_change += self._random.randint(240, 480)

    def is_lit(self, x: int, y: int, initially_lit: bool = True) -> bool:
        # Scenery registers its actual windows as they are drawn. A fixed anchor
        # keeps a moving boat's cabin the same room as it bobs up and down.
        return self._lit.setdefault((x, y), initially_lit)
