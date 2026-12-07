"""Wall clock: absolute time, configurable display zone, dev time controls.

Internally time is absolute (UTC epoch seconds); the selected zone is a display
conversion of an absolute instant, which is always unambiguous. The one
local->absolute conversion (start_at) pins fold=0 and rejects nonexistent
spring times. Boundaries are epoch arithmetic, so DST needs no special
cases anywhere above this module.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from arcade_clock.config import ConfigError

BERLIN = ZoneInfo("Europe/Berlin")
CORRECTION_TOLERANCE_S = 2.0


@dataclass(frozen=True)
class ClockSample:
    """One tick's authoritative timestamp: every judgment in the tick —
    planner, controllers, director, landing window — uses this sample."""

    monotonic: float
    epoch: float
    civil: datetime  # epoch rendered in the configured timezone; display only
    correction_s: float | None  # absolute-time step detected, else None


def next_minute_boundary(epoch: float) -> float:
    return math.floor(epoch / 60.0) * 60.0 + 60.0


def civil_of(epoch: float, zone: ZoneInfo = BERLIN) -> datetime:
    """Render an absolute instant in a display zone (Berlin by default).

    Everything above this module that needs civil time calls this (or reads
    ClockSample.civil, which is this), so the display timezone has exactly
    one owner and DST stays a fact about rendering, never about scheduling.
    """
    return datetime.fromtimestamp(epoch, zone)


def parse_start_at(value: str, today: date | None = None, zone: ZoneInfo = BERLIN) -> float:
    """HH:MM[:SS] in the selected zone on `today` -> epoch seconds.

    fold=0 (first occurrence) on ambiguous autumn times; nonexistent spring
    times are a ConfigError — detected by round-tripping through epoch.
    """
    parts = value.split(":")
    # isdecimal, not isdigit: int() rejects superscripts ('²'.isdigit() is True),
    # and a ValueError here would escape main()'s ConfigError boundary.
    two_digit = all(p.isdecimal() and len(p) == 2 for p in parts)
    if len(parts) not in (2, 3) or not two_digit:
        raise ConfigError(f"[clock] start_at must be HH:MM or HH:MM:SS, got {value!r}")
    h, m = int(parts[0]), int(parts[1])
    s = int(parts[2]) if len(parts) == 3 else 0
    if not (h <= 23 and m <= 59 and s <= 59):
        raise ConfigError(f"[clock] start_at out of range: {value!r}")
    if today is None:
        today = datetime.now(zone).date()
    local = datetime(today.year, today.month, today.day, h, m, s, tzinfo=zone)
    epoch = local.timestamp()
    if datetime.fromtimestamp(epoch, zone).time() != local.time():
        raise ConfigError(
            f"[clock] start_at {value!r} does not exist on {today} (DST gap)"
        )
    return epoch


class WallClock:
    def __init__(
        self,
        *,
        time_scale: float = 1.0,
        start_at: str = "",
        timezone: str = "Europe/Berlin",
        monotonic: Callable[[], float] = time.monotonic,
        epoch_now: Callable[[], float] = time.time,
    ) -> None:
        self._monotonic = monotonic
        self.zone = ZoneInfo(timezone)
        self._epoch_now = epoch_now
        self._scale = time_scale
        self._virtual = bool(start_at) or time_scale != 1.0
        self._anchor_mono = monotonic()
        self._anchor_epoch = parse_start_at(start_at, zone=self.zone) if start_at else epoch_now()

    def sample(self) -> ClockSample:
        mono = self._monotonic()
        if self._virtual:
            epoch = self._anchor_epoch + (mono - self._anchor_mono) * self._scale
            correction: float | None = None
        else:
            predicted = self._anchor_epoch + (mono - self._anchor_mono)
            epoch = self._epoch_now()
            delta = epoch - predicted
            correction = delta if abs(delta) > CORRECTION_TOLERANCE_S else None
            self._anchor_mono, self._anchor_epoch = mono, epoch
        return ClockSample(
            monotonic=mono,
            epoch=epoch,
            civil=civil_of(epoch, self.zone),
            correction_s=correction,
        )

    def deadline_for(self, boundary_epoch: float, sample: ClockSample) -> float:
        return sample.monotonic + (boundary_epoch - sample.epoch) / self._scale
