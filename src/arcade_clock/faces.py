"""Face metadata without loading renderers or starting background services."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import TYPE_CHECKING

from arcade_clock.games.registry import GAMES, GameEntry

if TYPE_CHECKING:
    from arcade_clock.config import Config


@dataclass(frozen=True)
class LandscapeEntry:
    title: str = 'WEATHER LANDSCAPE'
    required_fps: int | None = None
    fps_reason: str = ''
    splash: str | None = 'landscape.png'


FACES: dict[str, GameEntry | LandscapeEntry] = {**GAMES, 'landscape': LandscapeEntry()}


def enabled_faces(cfg: Config, games: Iterable[str] | None = None) -> tuple[str, ...]:
    """Old implicit rosters retain their games; a selected landscape is included."""
    if cfg.rotation.games:
        return cfg.rotation.games
    return tuple(GAMES if games is None else games) + (('landscape',) if cfg.display.scene == 'landscape' else ())


def close_scene(scene: object, *, wait: bool = True) -> None:
    close = getattr(scene, 'close', None)
    if callable(close):
        close(wait=wait)


def scene_closed(scene: object) -> bool:
    """Whether a retired scene has finished releasing its background resources."""
    return bool(getattr(scene, 'closed', True))
