"""Validated persistent web settings and a single-owner render-loop handoff."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Protocol

from arcade_clock.cabinet import Cabinet
from arcade_clock.config import Config, ConfigError, config_from_dict
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.registry import GAMES
from arcade_clock.faces import FACES, close_scene, enabled_faces, scene_closed
from arcade_clock.landscape.time_lapse import LandscapeTimeLapse
from arcade_clock.scenes.startup_splash import Scene

SETTINGS_PATH = Path("web-settings.json")
_FIELDS = {
    "timezone": ("clock", "timezone"),
    "hour_format": ("clock", "hour_format"),
    "brightness": ("display", "brightness"),
    "default_game": ("display", "scene"),
    "games": ("rotation", "games"),
    "rotation_minutes": ("rotation", "minutes"),
    "night_start": ("night", "start"),
    "night_end": ("night", "end"),
    "night_mode": ("night", "mode"),
    "night_brightness": ("night", "brightness"),
    "weather_location": ("landscape", "location"),
    "weather_latitude": ("landscape", "latitude"),
    "weather_longitude": ("landscape", "longitude"),
    "weather_timezone": ("landscape", "timezone"),
    "landscape_clock_style": ("landscape", "clock_style"),
    "landscape_season": ("landscape", "season"),
    "landscape_theme": ("landscape", "theme"),
    "landscape_show_ping": ("landscape", "show_ping"),
    "ping_target": ("landscape", "ping_target"),
}


def settings_of(cfg: Config) -> dict[str, Any]:
    raw = asdict(cfg)
    result = {key: raw[section][field] for key, (section, field) in _FIELDS.items()}
    result["games"] = list(enabled_faces(cfg))
    return result


def with_settings(cfg: Config, changes: object) -> Config:
    if not isinstance(changes, dict) or set(changes) - _FIELDS.keys():
        raise ConfigError("Settings must be an object containing supported controls only")
    raw = asdict(cfg)
    if not cfg.rotation.games:
        raw["rotation"].pop("games")
    for key, value in changes.items():
        section, field = _FIELDS[key]
        raw[section][field] = value
    updated = config_from_dict(raw)
    if "default_game" in changes and updated.display.scene not in FACES | {"random": None}:
        raise ConfigError("Choose a registered game or random as the startup game")
    # Every enabled game can be started remotely, even with rotation disabled.
    for key in enabled_faces(updated):
        entry = FACES[key]
        if entry.required_fps is not None and cfg.loop.fps != entry.required_fps:
            raise ConfigError(f"{entry.title} requires {entry.required_fps} FPS; update [loop] fps first")
    return updated


def load_saved_settings(cfg: Config, path: Path = SETTINGS_PATH) -> Config:
    if not path.exists():
        return cfg
    try:
        return with_settings(cfg, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, ConfigError) as exc:
        raise ConfigError(f"Cannot load saved web settings from {path}: {exc}") from exc


def _persist(path: Path, settings: dict[str, Any]) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = file.name
            json.dump(settings, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


class ControlStore:
    """HTTP workers publish commands; only the render loop touches a scene."""

    def __init__(self, cfg: Config, path: Path = SETTINGS_PATH) -> None:
        self.path = path
        self._cfg = cfg
        self._lock = threading.Lock()
        self._writers = threading.Lock()
        self._revision = 0
        self._applied = 0
        self._game_request: str | None = None
        self._test_request: bool | None = None
        self._test_status: dict[str, Any] = {"active": False}
        self._current_game: str | None = None
        self._sleeping = False
        self._error: str | None = None
        self._frame: bytes | None = None

    def frame(self) -> bytes | None:
        with self._lock:
            return self._frame

    def publish_frame(self, frame: bytes) -> None:
        with self._lock:
            self._frame = frame

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {"settings": settings_of(self._cfg), "revision": self._revision,
                    "applied_revision": self._applied, "pending": self._revision > self._applied and not self._error,
                    "current_game": self._current_game, "sleeping": self._sleeping, "error": self._error,
                    "landscape_test": dict(self._test_status)}

    def command(self) -> tuple[Config, str | None, int]:
        cfg, game, _, revision = self.runtime_command()
        return cfg, game, revision

    def runtime_command(self) -> tuple[Config, str | None, bool | None, int]:
        with self._lock:
            return self._cfg, self._game_request, self._test_request, self._revision

    def test_landscape(self, active: object) -> None:
        """Queue a temporary display test without changing saved settings."""
        if not isinstance(active, bool):
            raise ConfigError("Test active must be true or false")
        with self._writers, self._lock:
            self._test_request = active
            self._revision += 1
            self._error = None

    def save(self, changes: object) -> None:
        with self._writers:
            cfg, game, _ = self.command()
            candidate = with_settings(cfg, changes)
            _persist(self.path, settings_of(candidate))
            with self._lock:
                self._cfg = candidate
                self._test_request = False
                if game not in enabled_faces(candidate):
                    self._game_request = None
                self._revision += 1
                self._error = None

    def start_game(self, game: object) -> None:
        with self._writers, self._lock:
            if not isinstance(game, str) or game not in enabled_faces(self._cfg):
                raise ConfigError("Choose an enabled game to start")
            required = FACES[game].required_fps
            if required is not None and required != self._cfg.loop.fps:
                raise ConfigError(f"This game requires {required} FPS")
            self._game_request = game
            self._test_request = False
            self._revision += 1
            self._error = None

    def only_use(self, game: object) -> None:
        """Persist one startup face without rotation and queue its immediate start."""
        with self._writers:
            if not isinstance(game, str) or game not in FACES:
                raise ConfigError("Choose a registered clock face")
            cfg, _, _ = self.command()
            candidate = with_settings(cfg, {"default_game": game, "games": [game],
                                             "rotation_minutes": 0})
            # Publish the settings and start together only after durable saving.
            _persist(self.path, settings_of(candidate))
            with self._lock:
                self._cfg = candidate
                self._game_request = game
                self._test_request = False
                self._revision += 1
                self._error = None

    def report(self, revision: int, game: str | None, sleeping: bool, error: str | None = None,
               *, landscape_test: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._current_game, self._sleeping = game, sleeping
            self._test_status = dict(landscape_test) if landscape_test else {"active": False}
            if revision == self._revision:
                self._error = error
                if error is None:
                    self._applied = revision
                    self._game_request = None
                    self._test_request = None


class BrightnessBackend(Protocol):
    def set_brightness(self, brightness: int) -> None: ...


class ControlledScene:
    def __init__(self, scene: Scene, store: ControlStore, backend: BrightnessBackend,
                 build_scene: Callable[[Config], Scene]) -> None:
        self.scene = scene
        self._store = store
        self._backend = backend
        self._build = build_scene
        self._cfg, _, self._seen = store.command()
        self._error: str | None = None
        self._frame_at = 0.0
        self._retired: list[Scene] = []
        self._test: LandscapeTimeLapse | None = None

    def _retire(self, scene: Scene) -> None:
        close_scene(scene, wait=False)
        if not scene_closed(scene):
            self._retired.append(scene)

    def update(self, dt: float, directive: object = None) -> None:
        self._retired = [scene for scene in self._retired if not scene_closed(scene)]
        cfg, game, test_request, revision = self._store.runtime_command()
        if revision != self._seen:
            self._seen = revision
            try:
                rotation_changed = (cfg.rotation.minutes != self._cfg.rotation.minutes
                                    or enabled_faces(cfg) != enabled_faces(self._cfg))
                clock_changed = replace(cfg.clock, hour_format=self._cfg.clock.hour_format) != self._cfg.clock
                rebuild = (game is not None or clock_changed
                           or rotation_changed or cfg.night != self._cfg.night
                           or cfg.display.scene != self._cfg.display.scene
                           or cfg.landscape != self._cfg.landscape)
                candidate = self.scene
                if rebuild:
                    active = getattr(self.scene, "active_scene", self.scene)
                    current = getattr(active, 'current_game', None)
                    selected = game or (cfg.display.scene if cfg.display.scene != self._cfg.display.scene else current)
                    if selected not in enabled_faces(cfg):
                        selected = cfg.display.scene
                    runtime = replace(cfg, display=replace(cfg.display, scene=selected or cfg.display.scene, splash_preview=""))
                    candidate = self._build(runtime)
                    waking = game is not None or bool(getattr(active, 'manually_awake', False))
                    start = getattr(candidate, 'start_with_splash', None) if game is not None else None
                    if not callable(start):
                        start = getattr(candidate, 'start_immediately', None)
                    if waking and callable(start):
                        start()
                if cfg.display.brightness != self._cfg.display.brightness:
                    self._backend.set_brightness(cfg.display.brightness)
                test = self._test
                if test_request is True:
                    test = LandscapeTimeLapse(cfg)
                elif test_request is False:
                    test = None
                if candidate is not self.scene:
                    self._retire(self.scene)
                if test is not self._test:
                    if self._test is not None:
                        self._retire(self._test)
                    self._test = test
                self.scene, self._cfg = candidate, cfg
                self._error = None
            except Exception as exc:
                logging.getLogger("clock.control").exception("control_apply_failed")
                self._error = f"Could not apply controls: {exc}"
        self.scene.update(dt, directive)
        active = getattr(self.scene, "active_scene", self.scene)
        # Keep the live clock running underneath: stopping the preview needs
        # neither a clock correction nor a restart of the user's game.
        if self._test is not None and self._test.finished:
            self._retire(self._test)
            self._test = None
        if self._test is not None:
            self._test.update(dt, directive)
            active = self._test
        self._store.report(self._seen, getattr(active, 'current_game', None),
                           bool(getattr(active, 'sleeping', False)), self._error,
                           landscape_test=self._test.status() if self._test else None)

    def close(self, *, wait: bool = True) -> None:
        close_scene(self.scene, wait=wait)
        if self._test is not None:
            close_scene(self._test, wait=wait)
        for scene in self._retired:
            close_scene(scene, wait=wait)
        if wait:
            self._retired.clear()

    def render(self, canvas: Canvas) -> None:
        canvas.hour_format = self._cfg.clock.hour_format
        (self._test or self.scene).render(canvas)
        now = time.monotonic()
        if now >= self._frame_at:
            self._store.publish_frame(canvas.buffer.tobytes())
            self._frame_at = now + 0.5
