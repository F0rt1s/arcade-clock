"""A temporary, one-minute tour of today's local daylight cycle."""
from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from arcade_clock.config import Config
from arcade_clock.clock import WallClock
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.face_runtime import FaceRuntime
from arcade_clock.faces import close_scene, scene_closed
from arcade_clock.landscape.themes import daily_theme


class LandscapeTimeLapse:
    duration = 60.0
    current_game = 'landscape'
    sleeping = False

    def __init__(self, cfg: Config) -> None:
        self._zone = ZoneInfo(cfg.landscape.timezone)
        midnight = datetime.now(self._zone).replace(hour=0, minute=0, second=0, microsecond=0)
        self._midnight = midnight.timestamp()
        # Include the whole calendar day even across a 23/25-hour DST change.
        self._span = (midnight + timedelta(days=1)).timestamp() - self._midnight
        self._started = time.monotonic()
        self._elapsed = 0.0
        self._location = cfg.landscape.location
        theme = daily_theme(midnight.date()) if cfg.landscape.theme == 'random' else cfg.landscape.theme
        runtime = replace(
            cfg,
            display=replace(cfg.display, scene='landscape', splash_preview=''),
            rotation=replace(cfg.rotation, minutes=0, games=('landscape',)),
            night=replace(cfg.night, start='', end=''),
            clock=replace(cfg.clock, timezone=cfg.landscape.timezone,
                          start_at='', time_scale=self._span / self.duration),
            landscape=replace(cfg.landscape, theme=theme),
        )
        # Only this scene's civil clock is accelerated. Its ambient animations
        # and network sampling retain their normal monotonic time.
        clock = WallClock(timezone=cfg.landscape.timezone, time_scale=self._span / self.duration,
                          epoch_now=lambda: self._midnight, monotonic=time.monotonic)
        self.scene = FaceRuntime(runtime, clock)

    @property
    def finished(self) -> bool:
        return time.monotonic() - self._started >= self.duration

    def status(self) -> dict[str, Any]:
        progress = min(1.0, self._elapsed / self.duration)
        civil = datetime.fromtimestamp(self._midnight + self._span * progress, self._zone)
        return {'active': True, 'progress': progress, 'time': civil.strftime('%H:%M'),
                'date': civil.date().isoformat(), 'timezone': self._zone.key,
                'location': self._location, 'duration_s': self.duration,
                'remaining_s': max(0, round(self.duration - self._elapsed))}

    def update(self, dt: float, directive: object = None) -> None:
        self._elapsed = max(0.0, time.monotonic() - self._started)
        self.scene.update(dt, directive)

    def render(self, canvas: Canvas) -> None:
        self.scene.render(canvas)

    def close(self, *, wait: bool = True) -> None:
        close_scene(self.scene, wait=wait)

    @property
    def closed(self) -> bool:
        return scene_closed(self.scene)
