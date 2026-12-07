"""Deterministic color themes and bounded, cosmetic brick fragments."""

from dataclasses import dataclass

Color = tuple[int, int, int]

PALETTES: tuple[tuple[Color, ...], ...] = (
    ((200, 40, 40), (200, 40, 40), (230, 140, 30), (230, 140, 30), (60, 180, 60), (220, 200, 50)),
    ((130, 70, 230), (110, 90, 240), (50, 140, 240), (40, 180, 220), (60, 210, 190), (130, 230, 210)),
    ((230, 70, 100), (240, 100, 70), (240, 140, 60), (230, 180, 70), (200, 210, 80), (150, 220, 100)),
    ((50, 170, 110), (60, 190, 130), (90, 210, 110), (150, 220, 90), (210, 210, 70), (230, 180, 70)),
    ((210, 70, 180), (180, 70, 220), (140, 100, 230), (100, 150, 230), (80, 200, 220), (140, 220, 230)),
)


def palette(minute: int) -> tuple[Color, ...]:
    return PALETTES[minute % len(PALETTES)]


@dataclass(frozen=True)
class Fragment:
    x: float
    y: float
    vx: float
    vy: float
    age: float
    color: Color


def advance(fragments: tuple[Fragment, ...], dt: float) -> tuple[Fragment, ...]:
    # A low upward kick, then gravity. There is no floor: fragments keep
    # drifting until they leave the screen or expire. They never affect play.
    visible = []
    for p in fragments:
        y = p.y + p.vy * dt + 60.0 * dt * dt
        if p.age + dt >= 1.5 or y >= 64:
            continue
        visible.append(Fragment(p.x + p.vx * dt, y, p.vx,
                                p.vy + 120.0 * dt, p.age + dt, p.color))
    return tuple(visible)


def burst(x: float, y: float, color: Color) -> tuple[Fragment, ...]:
    return tuple(Fragment(x + offset, y, vx, vy, 0.0, color)
                 for offset, vx, vy in ((-2, -9, -8), (0, -3, -13), (1, 4, -11), (3, 10, -6)))
