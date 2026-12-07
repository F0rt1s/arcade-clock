"""Immutable measurements shared by telemetry and landscape rendering."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Location:
    name: str
    latitude: float
    longitude: float
    timezone: str


@dataclass(frozen=True)
class ForecastPoint:
    epoch: float
    temperature_c: float
    weather_code: int
    precipitation_probability: float = 0.0


@dataclass(frozen=True)
class WeatherReading:
    location: Location
    observed_at: float
    fetched_at: float
    temperature_c: float
    weather_code: int
    cloud_cover: float
    wind_speed_kmh: float
    wind_direction_deg: float
    precipitation_mm: float
    snowfall_cm: float
    snow_depth_m: float
    is_day: bool
    sunrise: float | None
    sunset: float | None
    forecast: tuple[ForecastPoint, ...]


@dataclass(frozen=True)
class NetworkReading:
    checked_at: float = 0.0
    ping_ms: float | None = None
    internet: bool | None = None
    history: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class LandscapeSnapshot:
    weather: WeatherReading | None = None
    network: NetworkReading = NetworkReading()
    weather_error: str | None = None
