"""BDF fonts pre-rasterized to numpy glyph masks at load time."""

from __future__ import annotations

import importlib.resources
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import bdfparser
import numpy as np

_REPLACEMENT_CP = 0xFFFD  # rpi-rgb-led-matrix fonts ship a replacement glyph
_PREWARM = [chr(cp) for cp in range(0x20, 0x7F)]

log = logging.getLogger("clock.fonts")


# eq=False: the generated __eq__/__hash__ would choke on the ndarray field
# (ambiguous truth value / unhashable); identity semantics are what we want.
@dataclass(frozen=True, eq=False)
class Glyph:
    """A pre-rasterized glyph. `mask` is read-only; copy before mutating."""

    mask: np.ndarray
    advance: int


def _frozen(mask: np.ndarray) -> np.ndarray:
    mask.setflags(write=False)
    return mask


class Font:
    def __init__(self, bdf: bdfparser.Font) -> None:
        self._bdf = bdf
        self.height: int = bdf.headers["fbby"]
        self._cache: dict[str, Glyph] = {}
        self._blank = Glyph(
            mask=_frozen(np.zeros((self.height, bdf.headers["fbbx"]), dtype=bool)),
            advance=bdf.headers["fbbx"],
        )
        for char in _PREWARM:
            self._rasterize(char)
        self._fallback = self._rasterize(chr(_REPLACEMENT_CP)) or self._blank

    @classmethod
    def load(cls, path: str | Path) -> "Font":
        return cls(bdfparser.Font(str(path)))

    # Memoized per name: a BDF parse + full ASCII rasterization costs ~11 ms
    # here (est. 0.2-0.3 s on the Pi), and rotation rebuilds choreographers
    # repeatedly. `load` stays uncached — callers own arbitrary paths.
    _builtin_cache: ClassVar[dict[str, "Font"]] = {}

    @classmethod
    def builtin(cls, name: str) -> "Font":
        font = cls._builtin_cache.get(name)
        if font is None:
            ref = importlib.resources.files("arcade_clock.assets.fonts") / f"{name}.bdf"
            with importlib.resources.as_file(ref) as path:
                font = cls.load(path)
            cls._builtin_cache[name] = font
        return font

    def glyph(self, char: str) -> Glyph:
        cached = self._cache.get(char)
        if cached is not None:
            return cached
        glyph = self._rasterize(char)
        if glyph is None:
            log.warning("glyph_missing", extra={"char": char})
            glyph = self._fallback
            self._cache[char] = glyph
        return glyph

    def text_width(self, text: str) -> int:
        return sum(self.glyph(char).advance for char in text)

    def _rasterize(self, char: str) -> Glyph | None:
        with warnings.catch_warnings():
            # bdfparser warns on missing glyphs; glyph() owns that signal
            # and reports it as a JSONL event instead.
            warnings.simplefilter("ignore")
            raw = self._bdf.glyphbycp(ord(char))
        if not raw:
            return None
        glyph = Glyph(
            mask=_frozen(np.array(raw.draw().todata(2), dtype=bool)),
            advance=raw.meta["dwx0"],
        )
        self._cache[char] = glyph
        return glyph
