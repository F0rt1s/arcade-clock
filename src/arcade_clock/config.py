"""TOML configuration with fail-fast validation."""

from __future__ import annotations

import tomllib
import ipaddress
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from arcade_clock.landscape.themes import THEME_OPTIONS

_DRIVERS = {"auto", "hardware", "emulator"}
_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class DisplayConfig:
    driver: str = "auto"
    brightness: int = 80
    scene: str = "pong"
    splash_preview: str = ""
    gpio_slowdown: int = 1


@dataclass(frozen=True)
class LoopConfig:
    fps: int = 30


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    file: str = ""


@dataclass(frozen=True)
class ClockConfig:
    time_scale: float = 1.0
    start_at: str = ""
    timezone: str = "Europe/Berlin"
    hour_format: int = 24


@dataclass(frozen=True)
class RotationConfig:
    minutes: int = 0  # 0 = off; N>0 = wall-clock-aligned rotation interval
    games: tuple[str, ...] = ()  # omitted = every registered game


@dataclass(frozen=True)
class WebConfig:
    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 8080


@dataclass(frozen=True)
class NightConfig:
    start: str = ""  # "HH:MM" in the configured timezone; empty = night off
    end: str = ""  # half-open [start, end), wraps midnight
    mode: str = "dim"  # dim | breathe
    brightness: int = 15  # software dim scale 1-100


@dataclass(frozen=True)
class LandscapeConfig:
    location: str = 'Berlin'
    latitude: float = 52.52
    longitude: float = 13.405
    timezone: str = 'Europe/Berlin'
    clock_style: str = 'digital'
    season: str = 'auto'
    ping_target: str = '1.1.1.1'
    theme: str = 'lake'
    show_ping: bool = True


@dataclass(frozen=True)
class Config:
    display: DisplayConfig = field(default_factory=DisplayConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    clock: ClockConfig = field(default_factory=ClockConfig)
    rotation: RotationConfig = field(default_factory=RotationConfig)
    night: NightConfig = field(default_factory=NightConfig)
    web: WebConfig = field(default_factory=WebConfig)
    landscape: LandscapeConfig = field(default_factory=LandscapeConfig)


# Section name -> owning dataclass; allowed keys derive from its fields, so a
# new option is declared exactly once (on the dataclass).
_SCHEMA = {
    "display": DisplayConfig,
    "loop": LoopConfig,
    "logging": LoggingConfig,
    "clock": ClockConfig,
    "rotation": RotationConfig,
    "night": NightConfig,
    "web": WebConfig,
    "landscape": LandscapeConfig,
}


class _Section(NamedTuple):
    """A validated config table bound to its name, so error messages
    can never cite the wrong section."""

    name: str
    data: dict


def load_config(path: Path | None = None) -> Config:
    if path is None:
        path = Path("config.toml")
        if not path.exists():
            return Config()
    else:
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"config file not found: {path}")

    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from e
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"cannot read config file {path}: {e}") from e

    return config_from_dict(raw)


def config_from_dict(raw: dict) -> Config:
    unknown_sections = set(raw) - set(_SCHEMA)
    if unknown_sections:
        raise ConfigError(f"unknown section(s): {sorted(unknown_sections)}")

    display = _section(raw, "display")
    loop = _section(raw, "loop")
    log = _section(raw, "logging")
    clock_section = _section(raw, "clock")
    rotation = _section(raw, "rotation")
    night = _section(raw, "night")
    web = _section(raw, "web")
    hour_format = _int(clock_section, "hour_format", 12, 24, 24)
    if hour_format not in (12, 24):
        raise ConfigError("[clock] hour_format must be 12 or 24")
    zone = _str(clock_section, "timezone", "Europe/Berlin")
    try:
        ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ConfigError(f"[clock] unknown timezone: {zone!r}") from e
    roster = rotation.data.get("games")
    if "games" in rotation.data and (
        not isinstance(roster, (list, tuple)) or not roster
        or any(not isinstance(g, str) or g not in _scene_names() - {"random", "test_pattern"} for g in roster)
        or len(set(roster)) != len(roster)
    ):
        raise ConfigError("[rotation] games must be a nonempty list of unique game names")
    enabled = web.data.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError("[web] enabled must be true or false")
    host = _str(web, "host", "0.0.0.0")
    if not host or any(c.isspace() for c in host):
        raise ConfigError("[web] host must be a hostname or IP address")
    result = Config(
        display=DisplayConfig(
            driver=_enum(display, "driver", _DRIVERS, "auto"),
            brightness=_int(display, "brightness", 0, 100, 80),
            scene=_enum(display, "scene", _scene_names(), "pong"),
            splash_preview=_enum(
                display,
                "splash_preview",
                _splash_names() | {""},
                "",
            ),
            gpio_slowdown=_int(display, "gpio_slowdown", 0, 10, 1),
        ),
        loop=LoopConfig(fps=_int(loop, "fps", 1, 1000, 30)),
        logging=LoggingConfig(
            level=_enum(log, "level", _LEVELS, "INFO"),
            file=_str(log, "file", ""),
        ),
        clock=ClockConfig(
            timezone=zone,
            hour_format=hour_format,
            time_scale=_float(clock_section, "time_scale", 0.1, 60.0, 1.0),
            start_at=_str(clock_section, "start_at", ""),
        ),
        rotation=RotationConfig(minutes=_int(rotation, "minutes", 0, 10080, 0), games=tuple(roster or ())),
        night=_night(night),
        web=WebConfig(enabled=enabled, host=host, port=_int(web, "port", 1, 65535, 8080)),
        landscape=_landscape(_section(raw, 'landscape')),
    )
    if result.rotation.games and result.display.scene not in {"random", "test_pattern"} and result.display.scene not in result.rotation.games:
        raise ConfigError("[display] scene must be included in [rotation] games")
    return result


def _landscape(section: _Section) -> LandscapeConfig:
    show_ping = section.data.get('show_ping', True)
    if not isinstance(show_ping, bool):
        raise ConfigError('[landscape] show_ping must be true or false')
    location = _str(section, 'location', 'Berlin').strip()
    if not location or len(location) > 100 or not location.isprintable():
        raise ConfigError('[landscape] location must be a readable name of 1–100 characters')
    zone = _str(section, 'timezone', 'Europe/Berlin')
    try:
        ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError(f'[landscape] unknown timezone: {zone!r}') from exc
    target = _str(section, 'ping_target', '1.1.1.1')
    try:
        ipaddress.ip_address(target)
    except ValueError:
        labels = target.rstrip('.').split('.')
        if (len(target) > 253 or not all(re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label)
                                         for label in labels)):
            raise ConfigError('[landscape] ping_target must be an IP address or hostname')
    return LandscapeConfig(
        location=location,
        latitude=_float(section, 'latitude', -90, 90, 52.52),
        longitude=_float(section, 'longitude', -180, 180, 13.405),
        timezone=zone,
        clock_style=_enum(section, 'clock_style', {'digital', 'analog'}, 'digital'),
        season=_enum(section, 'season', {'auto', 'spring', 'summer', 'autumn', 'winter'}, 'auto'),
        theme=_enum(section, 'theme', set(THEME_OPTIONS), 'lake'),
        ping_target=target,
        show_ping=show_ping,
    )


def _night(section: _Section) -> NightConfig:
    start = _hhmm(section, "start")
    end = _hhmm(section, "end")
    if (start == "") != (end == ""):
        raise ConfigError("[night] start and end must both be set, or both empty")
    if start and start == end:
        raise ConfigError(
            "[night] start == end is rejected as ambiguous; leave both empty to disable"
        )
    return NightConfig(
        start=start,
        end=end,
        mode=_enum(section, "mode", {"dim", "breathe"}, "dim"),
        brightness=_int(section, "brightness", 1, 100, 15),
    )


def _hhmm(section: _Section, key: str) -> str:
    """Validated 'HH:MM' or ''. Same isdecimal rationale as parse_start_at."""
    value = _str(section, key, "")
    if value == "":
        return ""
    parts = value.split(":")
    if len(parts) != 2 or not all(p.isdecimal() and len(p) == 2 for p in parts):
        raise ConfigError(f"[{section.name}] {key} must be HH:MM, got {value!r}")
    if not (int(parts[0]) <= 23 and int(parts[1]) <= 59):
        raise ConfigError(f"[{section.name}] {key} out of range: {value!r}")
    return value


def _scene_names() -> set[str]:
    # Imported here, not at module scope: config stays import-light (no game
    # stack behind a scene-name check) and free of an import cycle.
    from arcade_clock.games.registry import scene_names

    return scene_names() | {'landscape'}


def _splash_names() -> set[str]:
    from arcade_clock.games.registry import GAMES

    return {key for key, entry in GAMES.items() if entry.splash is not None}


def _section(raw: dict, name: str) -> _Section:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table, got {type(value).__name__}")
    unknown = set(value) - {f.name for f in fields(_SCHEMA[name])}
    if unknown:
        raise ConfigError(f"unknown key(s) in [{name}]: {sorted(unknown)}")
    return _Section(name, value)


def _enum(section: _Section, key: str, allowed: set[str], default: str) -> str:
    value = section.data.get(key, default)
    # isinstance first: unhashable TOML values (arrays, tables) would make
    # `in` raise TypeError instead of ConfigError.
    if not isinstance(value, str) or value not in allowed:
        raise ConfigError(
            f"[{section.name}] {key} must be one of {sorted(allowed)}, got {value!r}"
        )
    return value


def _int(section: _Section, key: str, lo: int, hi: int, default: int) -> int:
    value = section.data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ConfigError(
            f"[{section.name}] {key} must be an integer in [{lo}, {hi}], got {value!r}"
        )
    return value


def _float(section: _Section, key: str, lo: float, hi: float, default: float) -> float:
    value = section.data.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not lo <= value <= hi
    ):
        raise ConfigError(
            f"[{section.name}] {key} must be a number in [{lo}, {hi}], got {value!r}"
        )
    return float(value)


def _str(section: _Section, key: str, default: str) -> str:
    value = section.data.get(key, default)
    if not isinstance(value, str):
        raise ConfigError(f"[{section.name}] {key} must be a string, got {value!r}")
    return value
