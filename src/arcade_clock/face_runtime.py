"""Mixed game/landscape rotation, preserving Cabinet for all game-only runs."""
from __future__ import annotations

from dataclasses import replace

from arcade_clock.cabinet import Cabinet, NightPolicy
from arcade_clock.clock import ClockSample, WallClock
from arcade_clock.config import Config
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.faces import enabled_faces
from arcade_clock.games.registry import GAMES
from arcade_clock.landscape.models import Location
from arcade_clock.landscape.scene import LandscapeScene
from arcade_clock.landscape.service import TelemetryService


class _FrameClock(WallClock):
    """Children read the root's frame sample; they do not sample the OS again."""
    def __init__(self, clock: WallClock) -> None:
        self._source = clock
        self.zone = clock.zone
        self.current: ClockSample | None = None

    def sample(self) -> ClockSample:
        if self.current is None:
            raise RuntimeError('A face must be updated before reading its frame clock')
        return self.current

    def deadline_for(self, boundary_epoch: float, sample: ClockSample) -> float:
        return self._source.deadline_for(boundary_epoch, sample)


class FaceRuntime:
    def __init__(self, cfg: Config, clock: WallClock) -> None:
        self._cfg = cfg
        self._clock = clock
        self._frame_clock = _FrameClock(clock)
        roster = list(enabled_faces(cfg)) if cfg.rotation.minutes else [cfg.display.scene]
        start = roster.index(cfg.display.scene)
        self._order = roster[start:] + roster[:start]
        self._index = 0
        self._slot: int | None = None
        self._child: Cabinet | LandscapeScene | None = None
        self._night = NightPolicy.from_config(cfg.night)
        self._manual_wake = False
        self._skip_boot = False
        self._show_start_splash = False
        self.service: TelemetryService | None = None

    @property
    def current_game(self) -> str:
        return self._order[self._index]

    @property
    def sleeping(self) -> bool:
        return self._child.sleeping if self._child else False

    @property
    def manually_awake(self) -> bool:
        return self._manual_wake

    def start_immediately(self) -> None:
        self._manual_wake = True
        self._skip_boot = True
        if self._child:
            self._child.start_immediately()

    def _build_child(self) -> Cabinet | LandscapeScene:
        cfg = replace(self._cfg,
                      display=replace(self._cfg.display, scene=self.current_game),
                      rotation=replace(self._cfg.rotation, minutes=0, games=()))
        if self.current_game == 'landscape':
            if self.service is None:
                settings = cfg.landscape
                location = Location(settings.location, settings.latitude,
                                    settings.longitude, settings.timezone)
                self.service = TelemetryService(location, settings.ping_target)
            child: Cabinet | LandscapeScene = LandscapeScene(cfg, self._frame_clock, self.service)
        else:
            child = Cabinet(cfg, self._frame_clock, GAMES)
        if self._skip_boot or self._manual_wake:
            child.start_immediately()
        if self._show_start_splash and isinstance(child, Cabinet):
            child.start_with_splash()
        self._show_start_splash = False
        self._skip_boot = False
        return child

    def start_with_splash(self) -> None:
        """Use the game's artwork for an explicit web start, not a settings edit."""
        self.start_immediately()
        self._show_start_splash = self._child is None
        if isinstance(self._child, Cabinet):
            self._child.start_with_splash()

    def update(self, dt: float, directive: object = None) -> None:
        sample = self._clock.sample()
        self._frame_clock.current = sample
        if not self._night.active(sample.civil):
            self._manual_wake = False
        minutes = self._cfg.rotation.minutes
        rotated_from: str | None = None
        if minutes:
            civil_minutes = sample.civil.toordinal() * 1440 + sample.civil.hour * 60 + sample.civil.minute
            slot = civil_minutes // minutes
            if self._slot is not None and slot > self._slot and len(self._order) > 1:
                child = self._child
                if (isinstance(child, Cabinet) and not child.sleeping
                        and not child.external_rotation_ready):
                    child.request_external_rotation()
                else:
                    rotated_from = self.current_game
                    self._index = (self._index + 1) % len(self._order)
                    self._child = None
                    self._slot = slot
            elif self._slot is None or slot < self._slot:
                self._slot = slot
        if self._child is None:
            self._child = self._build_child()
            if rotated_from is not None and isinstance(self._child, Cabinet):
                self._child.start_rotation_from(rotated_from)
        self._child.update(dt)

    def render(self, canvas: Canvas) -> None:
        if self._child is None:
            canvas.clear()
        else:
            self._child.render(canvas)

    def close(self, *, wait: bool = True) -> None:
        if self.service is not None:
            self.service.close(wait=wait)

    @property
    def closed(self) -> bool:
        return self.service is None or not self.service.running
