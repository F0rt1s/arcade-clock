"""An endless, seeded obstacle course. Only joystick hops earn a finish."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Literal

DT = 1 / 30
HOP_TICKS = 9
COURSE_ROWS = 60
COURSE_COMPLETE = 'course_complete'
Kind = Literal['grass', 'road', 'trucks', 'river', 'turtles', 'forest', 'rail', 'finish']


class Move(Enum):
    WAIT = (0, 0)
    UP = (0, 1)
    DOWN = (0, -1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


@dataclass(frozen=True)
class Lane:
    kind: Kind
    period: int = 30
    direction: int = 1
    phase: int = 0
    variant: int = 0


def lane_pixel_offset(lane: Lane, frame: int) -> float:
    """Shared sub-cell travel for drawing, collision checks and route planning."""
    if lane.kind not in ('road', 'trucks', 'rail', 'river', 'turtles'):
        return 0.0
    return lane.direction * 6 * (frame % lane.period) / lane.period


@dataclass(frozen=True)
class FroggerEvent:
    kind: str
    row: int


def make_course(seed: int, index: int) -> tuple[Lane, ...]:
    """Sixty world rows, with rest banks every three rows and a finish seam.

    Every course contains all six obstacle families. Its order, lane speeds,
    directions, offsets and scenery change deterministically each minute.
    """
    rng = random.Random(seed ^ ((index + 2) * 0x9E3779B9))
    kinds: list[Kind] = ['road', 'trucks', 'river', 'turtles', 'forest', 'rail']
    rng.shuffle(kinds)
    lanes = []
    for row in range(COURSE_ROWS):
        block, local = divmod(row, 6)
        kind: Kind = 'grass'
        if local in (1, 2):
            kind = kinds[block % len(kinds)]
        elif local == 4:
            kind = kinds[(block + 2) % len(kinds)]
        if row == 0 and index > 0:
            kind = 'finish'
        period = rng.choice((27, 36, 45))
        if kind == 'rail':
            period = 9
        lanes.append(Lane(kind, period, rng.choice((-1, 1)), rng.randrange(9), rng.randrange(3)))
    return tuple(lanes)


def occupied(lane: Lane, x: int, frame: int) -> bool:
    """True means a vehicle/solid obstacle, or support on water."""
    if lane.kind == 'forest':
        return (x - lane.phase) % 9 in (0, 5)
    span = 18 if lane.kind == 'rail' else 9
    local = (x - lane.phase - lane.direction * (frame // lane.period)) % span
    if lane.kind == 'river':
        return local in (0, 1, 2, 4, 5, 6, 7)
    if lane.kind == 'turtles':
        # The middle pair submerges periodically; the other pairs remain.
        return local in ((0, 1, 6, 7) if (frame // 60 + lane.phase) % 4 == 3
                         else (0, 1, 3, 4, 6, 7))
    if lane.kind == 'trucks':
        return local in (0, 1, 2, 6)
    if lane.kind == 'rail':
        return local < 5
    return lane.kind == 'road' and local in (0, 1, 5)


def step_position(
    x: int, row: int, move: Move, frame: int,
    lanes: tuple[Lane, ...], origin: int, *, check_traffic: bool = True,
) -> tuple[int, int] | None:
    """One physics tick, also used by the joystick route predictor."""
    old_x, old_row = x, row
    dx, dy = move.value
    x = max(0, min(8, x + dx))
    row = max(max(0, origin), min(origin + len(lanes) - 1, row + dy))
    lane = lanes[row - origin]
    if lane.kind == 'forest' and occupied(lane, x, frame + 1):
        x, row = old_x, old_row  # rocks/trees block a hop, not kill the frog
        lane = lanes[row - origin]
    if lane.kind in ('river', 'turtles'):
        if (frame + 1) // lane.period != frame // lane.period:
            x += lane.direction
        if not 0 <= x <= 8 or not occupied(lane, x, frame + 1):
            return None
    if check_traffic and not traffic_clear(x * 6, row * 6, frame + 1, lanes, origin):
        return None
    return x, row


@lru_cache(maxsize=4096)
def _traffic_mask(lane: Lane, frame: int) -> int:
    """One bounded pixel bitmask, reused by the many routes at this lane/tick."""
    offset = round(lane_pixel_offset(lane, frame))
    mask = 0
    for cell in range(-2, 11):
        if occupied(lane, cell, frame):
            # Bias includes offscreen neighbours even at the leftmost offset.
            mask |= 31 << (cell * 6 + offset + 24)
    return mask


def traffic_clear(px: float, height: float, frame: int, lanes: tuple[Lane, ...],
                  origin: int, *, clearance: int = 0) -> bool:
    """Check the rendered 5x5 frog against 5x6 vehicles, including their wheels.

    Height is the frog's top edge in upward-growing world pixels, including
    its hop arc. Rounding before camera translation keeps this exact on screen.
    The planner can require an extra horizontal pixel of breathing room.
    """
    left, top = round(px), round(height)
    row, phase = divmod(top, 6)
    rows = (row,) if phase == 0 else (row + 1,) if phase == 5 else (row, row + 1)
    for row in rows:
        if not origin <= row < origin + len(lanes):
            continue
        lane = lanes[row - origin]
        if lane.kind not in ('road', 'trucks', 'rail'):
            continue
        mask = _traffic_mask(lane, frame)
        if clearance:
            mask |= (mask << clearance) | (mask >> clearance)
        if (mask >> (left + 24)) & 31:
            return False
    return True


def visual_target(x: int, row: int, frame: int, lanes: tuple[Lane, ...],
                  origin: int) -> tuple[float, float]:
    lane = lanes[row - origin]
    carry = lane_pixel_offset(lane, frame) if lane.kind in ('river', 'turtles') else 0.0
    return x * 6 + carry, float(row * 6)


def hop_lift(age: int) -> float:
    t = age / HOP_TICKS
    return 8 * t * (1 - t)


def visual_position(target: tuple[float, float], age: int,
                    offset: tuple[float, float]) -> tuple[float, float]:
    t = age / HOP_TICKS
    remaining = 1 - t * t * (3 - 2 * t)
    return target[0] + offset[0] * remaining, target[1] + offset[1] * remaining


def motion_tick(x: int, row: int, move: Move, frame: int, lanes: tuple[Lane, ...],
                origin: int, age: int = HOP_TICKS, offset: tuple[float, float] = (0., 0.),
                *, clearance: int = 0) -> tuple[int, int, int, tuple[float, float]] | None:
    """One actual hop frame, shared by simulation and the route predictor."""
    # Grid rules still own banks, forest and water carry. Traffic must use the
    # frog's interpolated position, not teleport it to the destination early.
    pos = step_position(x, row, move, frame, lanes, origin, check_traffic=False)
    if pos is None:
        return None
    target = visual_target(*pos, frame + 1, lanes, origin)
    if move != Move.WAIT and pos != (x, row):
        previous = visual_position(visual_target(x, row, frame, lanes, origin), age, offset)
        offset = previous[0] - target[0], previous[1] - target[1]
        age = 1
    else:
        age = min(HOP_TICKS, age + 1)
    px, py = visual_position(target, age, offset)
    if not traffic_clear(px, py + hop_lift(age), frame + 1, lanes, origin, clearance=clearance):
        return None
    return *pos, age, offset


class FroggerState:
    """Stable read-only view, including an immutable rolling world window."""
    def __init__(self, sim: FroggerSim) -> None:
        self.__sim = sim

    @property
    def x(self) -> int:
        return self.__sim._x

    @property
    def row(self) -> int:
        return self.__sim._row

    @property
    def frame(self) -> int:
        return self.__sim._frame

    @property
    def cooldown(self) -> int:
        return self.__sim._cooldown

    @property
    def lanes(self) -> tuple[Lane, ...]:
        return self.__sim._lanes

    @property
    def origin(self) -> int:
        return self.__sim._origin

    def lane(self, row: int) -> Lane:
        return self.lanes[max(0, min(len(self.lanes) - 1, row - self.origin))]

    @property
    def camera(self) -> float:
        return self.__sim._camera

    @property
    def visual_position(self) -> tuple[float, float]:
        """World pixel position, with hop interpolation and moving support carry."""
        return self.__sim._visual_position()

    @property
    def hop_lift(self) -> float:
        return hop_lift(self.__sim._hop_age)

    @property
    def finish_row(self) -> int:
        return self.__sim._finish_row

    @property
    def hour(self) -> int:
        return self.__sim._hour

    @property
    def minute(self) -> int:
        return self.__sim._minute

    @property
    def flash(self) -> int:
        return self.__sim._flash

    @property
    def deaths(self) -> int:
        return self.__sim._deaths

    @property
    def effect(self) -> tuple[str, int, int]:
        return self.__sim._effect


class FroggerSim:
    def __init__(self, *, hour: int, minute: int, seed: int, elapsed_s: float = 0) -> None:
        if not 0 <= hour < 24 or not 0 <= minute < 60 or not 0 <= elapsed_s < 60:
            raise ValueError('Invalid initial clock state')
        self._hour, self._minute, self._seed = hour, minute, seed
        # Cold starts reconstruct distance on a safe bank. There is no
        # running-session distance setter or clock-driven camera mutation.
        self._x, self._row = 4, int(elapsed_s // 3) * 3
        self._checkpoint = self._row
        self._frame = round(elapsed_s * 30)
        self._cooldown = 0
        self._finish_row = COURSE_ROWS
        self._origin = -COURSE_ROWS
        self._lanes = make_course(seed, -1) + make_course(seed, 0) + make_course(seed, 1)
        self._camera = float(max(0, self._row * 6 - 12))
        self._camera_target = self._camera
        self._flash, self._deaths = 0, 0
        self._effect = ('', 4, 0)
        self._hop_age = HOP_TICKS
        self._hop_offset = (0.0, 0.0)
        self._state = FroggerState(self)

    @property
    def state(self) -> FroggerState:
        return self._state

    def _visual_target(self) -> tuple[float, float]:
        return visual_target(self._x, self._row, self._frame, self._lanes, self._origin)

    def _visual_position(self) -> tuple[float, float]:
        return visual_position(self._visual_target(), self._hop_age, self._hop_offset)

    def tick(self, inputs: Sequence[Move], dt: float) -> tuple[FroggerEvent, ...]:
        if len(inputs) != 1 or not isinstance(inputs[0], Move):
            raise ValueError('One discrete joystick input is required')
        if not math.isclose(dt, DT, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Lily Crossing requires the 1/30 s tick')
        self._flash = max(0, self._flash - 1)
        move = inputs[0] if self._cooldown == 0 else Move.WAIT
        self._cooldown = max(0, self._cooldown - 1)
        if move != Move.WAIT:
            self._cooldown = HOP_TICKS - 1
        result = motion_tick(self._x, self._row, move, self._frame, self._lanes,
                             self._origin, self._hop_age, self._hop_offset)
        self._frame += 1
        events: tuple[FroggerEvent, ...] = ()
        if result is None:
            self._deaths += 1
            self._effect = ('splash', self._x, self._row)
            self._x, self._row = 4, self._checkpoint
            self._cooldown, self._flash = 12, 12
            self._hop_age = HOP_TICKS
            self._hop_offset = (0.0, 0.0)
            events = (FroggerEvent('splash', self._row),)
        else:
            self._x, self._row, self._hop_age, self._hop_offset = result
            if self._row % 3 == 0:
                self._checkpoint = max(self._checkpoint, self._row)
            if self._row == self._finish_row:
                self._effect = ('finish', self._x, self._row)
                self._flash = 24
                total = (self._hour * 60 + self._minute + 1) % 1440
                self._hour, self._minute = divmod(total, 60)
                self._finish_row += COURSE_ROWS
                # Retain the previous course below the camera, current
                # course, and next course. Position and camera never reset.
                self._origin += COURSE_ROWS
                upcoming = self._finish_row // COURSE_ROWS
                self._lanes = self._lanes[COURSE_ROWS:] + make_course(self._seed, upcoming)
                events = (FroggerEvent(COURSE_COMPLETE, self._row),)
        self._camera_target = max(self._camera_target, self._row * 6 - 12)
        self._camera += max(0.0, (self._camera_target - self._camera) * .12)
        return events
