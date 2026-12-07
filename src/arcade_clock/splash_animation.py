"""Preloaded RGB animation frames; no video decoder runs on the clock."""

from __future__ import annotations

import logging
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from zipfile import BadZipFile

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

_ROOT = Path(__file__).parent / "assets" / "splashes"
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplashAnimation:
    frames: npt.NDArray[np.uint8]
    fps: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.frames, np.ndarray)
            or self.frames.ndim != 4
            or self.frames.shape[1:] != (64, 64, 3)
            or not 1 <= len(self.frames) <= 900
            or self.frames.dtype != np.uint8
        ):
            raise ValueError("animation must contain 1-900 exact 64x64 RGB uint8 frames")
        if not math.isfinite(self.fps) or not 0 < self.fps <= 30:
            raise ValueError("animation fps must be finite and between 0 and 30")
        self.frames.setflags(write=False)

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps

    def frame_at(self, elapsed: float) -> npt.NDArray[np.uint8]:
        index = min(max(int(elapsed * self.fps), 0), len(self.frames) - 1)
        return cast(npt.NDArray[np.uint8], self.frames[index])


def load_splash_animation(filename: str | None, *, root: Path = _ROOT) -> SplashAnimation | None:
    """Load once during setup, retaining static artwork if a clip is unavailable."""
    if filename is None:
        return None
    try:
        archive = np.load(root / filename, allow_pickle=False)
        if not isinstance(archive, NpzFile):
            raise ValueError("animation must be an NPZ archive")
        with archive:
            fps = archive["fps"]
            if not isinstance(fps, np.ndarray) or fps.shape != () or fps.dtype.kind not in "ifu":
                raise ValueError("animation fps must be a real numeric scalar")
            return SplashAnimation(archive["frames"], float(fps.item()))
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile, zlib.error) as exc:
        _LOG.warning("splash_animation_unavailable", extra={"animation_file": filename, "reason": str(exc)})
        return None
