"""Small ambient birds for every scenery sky; motion uses scene time only."""
from __future__ import annotations

import math

from PIL import ImageDraw

from arcade_clock.landscape.models import WeatherReading

_WINGS = (
    ((-2,-1), (-1,0), (0,1), (1,0), (2,-1)),
    ((-2,0), (-1,0), (0,1), (1,0), (2,0)),
    ((-2,1), (-1,0), (0,0), (1,0), (2,1)),
)

# A mixture of arrivals rather than alternating the same two formations.
# Most are solos or pairs; a small flock visits only occasionally.
_FLIGHTS = ((2, 1), (1, -1), (1, 1), (2, -1), (1, -1), (2, 1),
            (1, 1), (3, -1), (2, -1), (1, 1), (2, 1), (1, -1))


def draw_birds(d: ImageDraw.ImageDraw, elapsed: float, phase: str,
               weather: WeatherReading | None) -> None:
    if phase == 'night':
        return
    if weather is not None and (
        weather.precipitation_mm > 0 or weather.snowfall_cm > 0
        or weather.weather_code in (45, 48) or weather.weather_code >= 95
        or weather.wind_speed_kmh >= 40
    ):
        return
    elapsed = max(0.0, elapsed)
    flight_number = int((elapsed+28) // 90)
    flight = (elapsed+28) % 90
    count, direction = _FLIGHTS[flight_number % len(_FLIGHTS)]
    # Choose once per crossing, so neither frame rate nor redraws can jitter
    # the birds. Later rounds of the sequence also get different routes.
    variation = (flight_number * 2654435761) & 0xFFFFFFFF
    variation ^= variation >> 16
    spacing = 8 + variation % 5
    height = 20 + (variation >> 8) % 5
    stagger = (variation >> 16) % 5 - 2
    duration = 62 + variation % 13
    speed = (78 + (count-1)*spacing) / duration
    if flight_number == 0:
        # Keep the familiar opening pair and its gentle pace.
        spacing, height, stagger, duration, speed = 9, 20, 3, 72, 1.2
    if flight >= duration:
        return
    # Both ends of a crossing are offscreen, including the trailing bird.
    lead = round(flight*speed)-10
    cycle = flight-28
    for index in range(count):
        x = lead-index*spacing
        if direction < 0:
            x = 63-x
        y = height+index*stagger+round(math.sin(cycle*.26+index))
        y = max(19, min(28, y))
        beat = int((cycle+index*.45)/.45) % 10
        wings = _WINGS[beat] if beat < 3 else _WINGS[1]
        for dx, dy in wings:
            d.point((x+dx, y+dy), fill=(38, 58, 65))
