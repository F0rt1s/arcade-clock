"""Background weather and network measurements for the landscape face."""

from __future__ import annotations

import ipaddress
import json
import math
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from arcade_clock.landscape.models import (
    ForecastPoint,
    LandscapeSnapshot,
    Location,
    NetworkReading,
    WeatherReading,
)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
REACHABILITY_URL = "https://www.cloudflare.com/cdn-cgi/trace"
REACHABILITY_BODY_LIMIT = 4_096
REQUEST_TIMEOUT = 5.0
PING_TIMEOUT = 3.0
CLOSE_TIMEOUT = 9.0
WEATHER_INTERVAL = 600.0
NETWORK_INTERVAL = 10.0
NETWORK_HISTORY_LENGTH = 12
MAX_FORECAST_POINTS = 48

JsonFetcher = Callable[[str, float], object]
PingProbe = Callable[[str], float | None]
InternetProbe = Callable[[], bool]
EpochNow = Callable[[], float]
ReachabilityFetcher = Callable[[str, float, int], tuple[str, bytes]]


class WeatherDataError(ValueError):
    """The provider returned data that cannot represent a weather reading."""


class ProcessRunner(Protocol):
    def __call__(
        self,
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        encoding: str,
        errors: str,
        timeout: float,
        check: bool,
        shell: bool,
    ) -> subprocess.CompletedProcess[str]: ...


def _request_json(url: str, timeout: float) -> object:
    request = Request(url, headers={"User-Agent": "arcade-clock/0.1"})
    with urlopen(request, timeout=timeout) as response:  # noqa: S310
        return cast(object, json.loads(response.read()))


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise WeatherDataError(f"Open-Meteo {label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise WeatherDataError(f"Open-Meteo {label} contains a non-string key")
    return cast(Mapping[str, object], value)


def _sequence(mapping: Mapping[str, object], key: str) -> Sequence[object]:
    value = mapping.get(key, ())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return cast(Sequence[object], value)
    raise WeatherDataError(f"Open-Meteo {key} must be an array")


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WeatherDataError(f"Open-Meteo {label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise WeatherDataError(f"Open-Meteo {label} must be finite")
    return number


def _required_number(mapping: Mapping[str, object], key: str) -> float:
    if key not in mapping:
        raise WeatherDataError(f"Open-Meteo response is missing {key}")
    return _number(mapping[key], key)


def _optional_number(
    mapping: Mapping[str, object], key: str, default: float = 0.0
) -> float:
    value = mapping.get(key)
    return _optional_value_number(value, key, default)


def _item(values: Sequence[object], index: int) -> object:
    return values[index] if index < len(values) else None


def _optional_item_number(
    values: Sequence[object], index: int, label: str, default: float = 0.0
) -> float:
    value = _item(values, index)
    return _optional_value_number(value, label, default)


def _optional_value_number(value: object, label: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _number(value, label)
    number = float(value)
    return number if math.isfinite(number) else default


def _nullable_number(value: object, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            return None
    return _number(value, label)


def _daylight_value(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return _number(value, "is_day") != 0.0


def _daily_sun_times(
    payload: Mapping[str, object], observed_at: float
) -> tuple[float | None, float | None]:
    daily_value = payload.get("daily")
    if daily_value is None:
        return None, None
    daily = _mapping(daily_value, "daily")
    times = _sequence(daily, "time")
    sunrises = _sequence(daily, "sunrise")
    sunsets = _sequence(daily, "sunset")
    selected: int | None = None
    selected_epoch = float("-inf")
    for index, raw_epoch in enumerate(times):
        try:
            epoch = _number(raw_epoch, "daily.time")
        except ValueError:
            continue
        if epoch <= observed_at and epoch >= selected_epoch:
            selected = index
            selected_epoch = epoch
    if selected is None:
        return None, None

    raw_sunrise = _item(sunrises, selected)
    raw_sunset = _item(sunsets, selected)
    sunrise = _nullable_number(raw_sunrise, "sunrise")
    sunset = _nullable_number(raw_sunset, "sunset")
    return sunrise, sunset


def _snow_depth(hourly: Mapping[str, object], observed_at: float) -> float:
    times = _sequence(hourly, "time")
    depths = _sequence(hourly, "snow_depth")
    selected: int | None = None
    selected_epoch = float("-inf")
    for index, raw_epoch in enumerate(times):
        try:
            epoch = _number(raw_epoch, "hourly.time")
        except ValueError:
            continue
        if epoch <= observed_at and epoch >= selected_epoch:
            selected = index
            selected_epoch = epoch
    if selected is None:
        return 0.0
    return _optional_item_number(depths, selected, "snow_depth")


def _forecast_points(
    hourly: Mapping[str, object], observed_at: float
) -> tuple[ForecastPoint, ...]:
    times = _sequence(hourly, "time")
    temperatures = _sequence(hourly, "temperature_2m")
    codes = _sequence(hourly, "weather_code")
    probabilities = _sequence(hourly, "precipitation_probability")
    points: list[ForecastPoint] = []
    for index, raw_epoch in enumerate(times):
        try:
            epoch = _number(raw_epoch, "hourly.time")
            if epoch <= observed_at:
                continue
            temperature = _number(_item(temperatures, index), "hourly.temperature_2m")
            weather_code = int(_number(_item(codes, index), "hourly.weather_code"))
            probability = _optional_item_number(
                probabilities, index, "precipitation_probability"
            )
        except ValueError:
            continue
        points.append(ForecastPoint(epoch, temperature, weather_code, probability))
        if len(points) == MAX_FORECAST_POINTS:
            break
    return tuple(points)


def _weather_from_payload(
    payload: object, location: Location, *, fetched_at: float
) -> WeatherReading:
    """Convert one Open-Meteo forecast response into an immutable reading."""
    root = _mapping(payload, "response")
    current = _mapping(root.get("current"), "current")
    hourly = _mapping(root.get("hourly"), "hourly")
    observed_at = _required_number(current, "time")
    sunrise, sunset = _daily_sun_times(root, observed_at)
    return WeatherReading(
        location=location,
        observed_at=observed_at,
        fetched_at=fetched_at,
        temperature_c=_required_number(current, "temperature_2m"),
        weather_code=int(_required_number(current, "weather_code")),
        cloud_cover=_optional_number(current, "cloud_cover"),
        wind_speed_kmh=_optional_number(current, "wind_speed_10m"),
        wind_direction_deg=_optional_number(current, "wind_direction_10m"),
        precipitation_mm=_optional_number(current, "precipitation"),
        snowfall_cm=_optional_number(current, "snowfall"),
        snow_depth_m=_snow_depth(hourly, observed_at),
        is_day=_daylight_value(current.get("is_day", 0)),
        sunrise=sunrise,
        sunset=sunset,
        forecast=_forecast_points(hourly, observed_at),
    )


def _forecast_request_url(location: Location) -> str:
    query = urlencode(
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "timezone": location.timezone,
            "timeformat": "unixtime",
            "forecast_days": 2,
            "current": (
                "temperature_2m,weather_code,cloud_cover,wind_speed_10m,"
                "wind_direction_10m,precipitation,snowfall,is_day"
            ),
            "hourly": (
                "temperature_2m,weather_code,precipitation_probability,snow_depth"
            ),
            "daily": "sunrise,sunset",
        }
    )
    return f"{FORECAST_URL}?{query}"


def _fetch_weather(
    location: Location, request_json: JsonFetcher, fetched_at: float
) -> WeatherReading:
    payload = request_json(_forecast_request_url(location), REQUEST_TIMEOUT)
    return _weather_from_payload(payload, location, fetched_at=fetched_at)


def _location_display_name(result: Mapping[str, object]) -> str | None:
    components: list[str] = []
    seen: set[str] = set()
    for key in ("name", "admin1", "country"):
        raw_component = result.get(key)
        if not isinstance(raw_component, str):
            continue
        component = raw_component.strip()
        normalized = component.casefold()
        if not component or normalized in seen:
            continue
        components.append(component)
        seen.add(normalized)
    if not components:
        return None
    return ", ".join(components)[:100].rstrip(" ,")


def resolve_locations(query: str) -> tuple[Location, ...]:
    """Resolve a human-readable place name through Open-Meteo geocoding."""
    stripped = query.strip()
    if not stripped:
        return ()
    url = f"{GEOCODING_URL}?{urlencode({'name': stripped, 'count': 10, 'language': 'en', 'format': 'json'})}"
    root = _mapping(_request_json(url, REQUEST_TIMEOUT), "geocoding response")
    raw_results = root.get("results", ())
    if not isinstance(raw_results, Sequence) or isinstance(
        raw_results, (str, bytes, bytearray)
    ):
        raise WeatherDataError("Open-Meteo geocoding results must be an array")

    locations: list[Location] = []
    for raw_result in raw_results:
        try:
            result = _mapping(raw_result, "geocoding result")
            name = _location_display_name(result)
            timezone = result["timezone"]
            if name is None or not isinstance(timezone, str):
                continue
            locations.append(
                Location(
                    name=name,
                    latitude=_required_number(result, "latitude"),
                    longitude=_required_number(result, "longitude"),
                    timezone=timezone,
                )
            )
        except (KeyError, ValueError):
            continue
    return tuple(locations)


def _run_process(
    command: list[str],
    *,
    capture_output: bool,
    text: bool,
    encoding: str,
    errors: str,
    timeout: float,
    check: bool,
    shell: bool,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=capture_output,
        text=text,
        encoding=encoding,
        errors=errors,
        timeout=timeout,
        check=check,
        shell=shell,
    )


_PING_LATENCY = re.compile(r"(?:[=<]\s*)?(\d+(?:\.\d+)?)\s*ms", re.IGNORECASE)
_SAFE_PING_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:%-]{0,252}\Z")


def _ping_host(
    target: str,
    *,
    platform: str = sys.platform,
    runner: ProcessRunner = _run_process,
) -> float | None:
    if _SAFE_PING_TARGET.fullmatch(target) is None:
        return None
    if platform.startswith("win"):
        command = ["ping", "-n", "1", "-w", "2000", target]
    else:
        command = ["ping", "-c", "1", "-W", "2", target]
    try:
        result = runner(
            command,
            capture_output=True,
            text=True,
            encoding="ascii",
            errors="replace",
            timeout=PING_TIMEOUT,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    match = _PING_LATENCY.search(result.stdout)
    return float(match.group(1)) if match is not None else None


def _fetch_reachability(
    url: str, timeout: float, body_limit: int
) -> tuple[str, bytes]:
    request = Request(url, headers={"User-Agent": "arcade-clock/0.1"})
    with urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.geturl(), response.read(body_limit)


def _internet_available(*, fetch: ReachabilityFetcher = _fetch_reachability) -> bool:
    try:
        final_url, body = fetch(
            REACHABILITY_URL, REQUEST_TIMEOUT, REACHABILITY_BODY_LIMIT
        )
    except (OSError, TimeoutError, URLError):
        return False
    if final_url != REACHABILITY_URL:
        return False
    fields: dict[str, str] = {}
    for line in body.decode("ascii", errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key] = value
    if fields.get("h") != "www.cloudflare.com":
        return False
    try:
        ipaddress.ip_address(fields["ip"])
    except (KeyError, ValueError):
        return False
    return True


def _error_text(error: Exception) -> str:
    return str(error).strip() or type(error).__name__


class TelemetryService:
    """Own independent workers and publish non-blocking immutable snapshots."""

    def __init__(
        self,
        location: Location,
        ping_target: str = "1.1.1.1",
        *,
        request_json: JsonFetcher | None = None,
        ping_probe: PingProbe | None = None,
        internet_probe: InternetProbe | None = None,
        epoch_now: EpochNow = time.time,
        weather_interval: float = WEATHER_INTERVAL,
        network_interval: float = NETWORK_INTERVAL,
    ) -> None:
        self._location = location
        self._ping_target = ping_target
        self._request_json = request_json or _request_json
        self._ping_probe = ping_probe or _ping_host
        self._internet_probe = internet_probe or _internet_available
        self._epoch_now = epoch_now
        self._weather_interval = max(0.001, weather_interval)
        self._network_interval = max(0.001, network_interval)
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: tuple[threading.Thread, ...] = ()
        self._weather: WeatherReading | None = None
        self._network = NetworkReading()
        self._weather_error: str | None = None

    @property
    def running(self) -> bool:
        """Whether any worker owned by this service is still alive."""
        with self._lifecycle_lock:
            return any(worker.is_alive() for worker in self._threads)

    def start(self) -> None:
        """Start the two workers once; no I/O occurs before this call."""
        with self._lifecycle_lock:
            if self._threads:
                return
            if self._stop.is_set():
                raise RuntimeError("closed TelemetryService cannot be restarted")
            weather_thread = threading.Thread(
                target=self._weather_loop,
                name="landscape-weather",
                daemon=True,
            )
            network_thread = threading.Thread(
                target=self._network_loop,
                name="landscape-network",
                daemon=True,
            )
            self._threads = (weather_thread, network_thread)
            for worker in self._threads:
                worker.start()

    def snapshot(self) -> LandscapeSnapshot:
        """Return current telemetry without performing external work."""
        with self._lock:
            return LandscapeSnapshot(
                weather=self._weather,
                network=self._network,
                weather_error=self._weather_error,
            )

    def close(self, *, wait: bool = True) -> None:
        """Signal workers, optionally joining them within one bounded deadline."""
        self._stop.set()
        if not wait:
            return
        deadline = time.monotonic() + CLOSE_TIMEOUT
        with self._lifecycle_lock:
            threads = self._threads
        current = threading.current_thread()
        for worker in threads:
            if worker is current:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            worker.join(remaining)

    def _weather_loop(self) -> None:
        while not self._stop.is_set():
            try:
                reading = _fetch_weather(
                    self._location, self._request_json, self._epoch_now()
                )
            except Exception as error:
                if self._stop.is_set():
                    return
                with self._lock:
                    self._weather_error = _error_text(error)
            else:
                if self._stop.is_set():
                    return
                with self._lock:
                    self._weather = reading
                    self._weather_error = None
            if self._stop.wait(self._weather_interval):
                return

    def _network_loop(self) -> None:
        while not self._stop.is_set():
            try:
                ping_ms = self._ping_probe(self._ping_target)
            except Exception:
                ping_ms = None
            try:
                internet: bool | None = self._internet_probe()
            except Exception:
                internet = None
            if self._stop.is_set():
                return
            checked_at = self._epoch_now()
            with self._lock:
                history = (*self._network.history, ping_ms)[-NETWORK_HISTORY_LENGTH:]
                self._network = NetworkReading(
                    checked_at=checked_at,
                    ping_ms=ping_ms,
                    internet=internet,
                    history=history,
                )
            if self._stop.wait(self._network_interval):
                return
