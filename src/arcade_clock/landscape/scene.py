"""Weather landscape scene. Rendering consumes snapshots and never waits for I/O."""
from __future__ import annotations

import math
from typing import Protocol
from zoneinfo import ZoneInfo

from arcade_clock.cabinet import DimFilter, NightPolicy
from arcade_clock.clock import ClockSample, WallClock
from arcade_clock.config import Config
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.landscape.models import LandscapeSnapshot
from arcade_clock.landscape.render import LandscapeRenderer
from arcade_clock.landscape.themes import daily_theme


class Observations(Protocol):
    def start(self) -> None: ...
    def snapshot(self) -> LandscapeSnapshot: ...


class LandscapeScene:
    current_game = 'landscape'

    def __init__(self, cfg: Config, clock: WallClock, observations: Observations) -> None:
        self._cfg = cfg
        self._clock = clock
        self._observations = observations
        self._renderer = LandscapeRenderer()
        self._weather_zone = ZoneInfo(cfg.landscape.timezone)
        self._night = NightPolicy.from_config(cfg.night)
        self._dim = DimFilter(cfg.night.brightness)
        self._sample: ClockSample | None = None
        self._snapshot = LandscapeSnapshot()
        self._started = False
        self._start_mono: float | None = None
        self._elapsed = 0.0
        self.sleeping = False
        self.manually_awake = False

    def start_immediately(self) -> None:
        self.manually_awake = True

    def update(self, dt: float, directive: object = None) -> None:
        sample = self._clock.sample()
        self._sample = sample
        if self._start_mono is None:
            self._start_mono = sample.monotonic
        self._elapsed = max(0.0, sample.monotonic - self._start_mono)
        if not self._night.active(sample.civil):
            self.manually_awake = False
        self.sleeping = self._night.breathing(sample.civil) and not self.manually_awake
        if not self.sleeping and not self._started:
            self._observations.start()
            self._started = True
        self._snapshot = self._observations.snapshot()

    def render(self, canvas: Canvas) -> None:
        sample = self._sample
        if sample is None:
            canvas.clear()
            return
        if self.sleeping:
            canvas.clear()
            level = int(3 + 10 * (1 + math.sin(self._elapsed * math.tau / 6)) / 2)
            canvas.set_pixel(31, 31, (0, level, level))
            return
        cfg = self._cfg.landscape
        theme = (daily_theme(sample.civil.astimezone(self._weather_zone).date())
                 if cfg.theme == 'random' else cfg.theme)
        self._renderer.draw(canvas, self._snapshot, sample.civil, self._elapsed,
                            cfg.latitude, cfg.longitude, cfg.clock_style, cfg.season, theme,
                            show_ping=cfg.show_ping)
        if self._night.dimming(sample.civil):
            self._dim.apply(canvas)
