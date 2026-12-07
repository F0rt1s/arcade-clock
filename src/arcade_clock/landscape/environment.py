"""Pure seasonal and solar calculations; never sample a second clock or do I/O."""

from __future__ import annotations

import calendar
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from arcade_clock.landscape.models import WeatherReading


def season_for(civil: datetime, latitude: float, override: str = "auto") -> str:
    """Meteorological seasons, offset by six months south of the equator."""
    if override in ("spring", "summer", "autumn", "winter"):
        return override
    quarter = (civil.month % 12) // 3
    if latitude < 0:
        quarter = (quarter + 2) % 4
    return ("winter", "spring", "summer", "autumn")[quarter]


@dataclass(frozen=True)
class Daylight:
    phase: str
    elevation: float
    progress: float


def daylight(
    civil: datetime, latitude: float, longitude: float,
    weather: WeatherReading | None = None,
) -> Daylight:
    """NOAA fractional-year approximation, including polar day and night.

    https://gml.noaa.gov/grad/solcalc/solareqns.PDF
    UTC is used for the fractional year so timezone conversion cannot move the
    sun. Same-local-day provider sunrise/sunset refines twilight timing. Old
    daily events are ignored rather than reusing yesterday's sunrise forever.
    """
    utc = civil.astimezone(timezone.utc)
    hour = utc.hour + utc.minute / 60 + utc.second / 3600
    gamma = 2 * math.pi / (366 if calendar.isleap(utc.year) else 365) * (
        utc.timetuple().tm_yday - 1 + (hour - 12) / 24
    )
    eq = 229.18 * (
        0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    dec = (
        0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    )
    solar_minutes = (hour * 60 + eq + 4 * longitude) % 1440
    angle = math.radians(solar_minutes / 4 - 180)
    lat = math.radians(latitude)
    sine = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(angle)
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, sine))))
    morning = solar_minutes < 720
    phase = "day" if elevation > 7 else ("dawn" if morning else "sunset") if elevation > -6 else "night"
    denominator = math.cos(lat) * math.cos(dec)
    crossing = (math.cos(math.radians(90.833)) - math.sin(lat) * math.sin(dec)) / max(1e-9, denominator)
    # The sunrise hour angle determines the actual day length at this latitude.
    # At the poles there may be no horizon crossing; retain a full solar orbit.
    half_day = math.degrees(math.acos(max(-1.0,min(1.0,crossing)))) * 4
    progress = solar_minutes / 1440 if half_day < 1 or half_day > 719 else max(0.0,min(1.0,(solar_minutes-(720-half_day))/(2*half_day)))
    if weather is not None and weather.sunrise is not None and weather.sunset is not None:
        zone = ZoneInfo(weather.location.timezone)
        local_date = civil.astimezone(zone).date()
        rise, setting = weather.sunrise, weather.sunset
        if (
            datetime.fromtimestamp(rise, zone).date() == local_date
            and datetime.fromtimestamp(setting, zone).date() == local_date
            and setting > rise
        ):
            now = civil.timestamp()
            progress = max(0.0, min(1.0, (now - rise) / (setting - rise)))
            if abs(now - rise) < 2700:
                phase = "dawn"
            elif abs(now - setting) < 2700:
                phase = "sunset"
            elif rise <= now <= setting:
                phase = "day"
            else:
                phase = "night"
    return Daylight(phase, elevation, progress)
