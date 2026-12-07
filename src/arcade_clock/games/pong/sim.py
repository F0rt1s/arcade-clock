"""Pong simulation: a pure state machine, inputs are the only mutator.

No score-write API exists. Initial state (including scores) is constructor
input — that constructor is the M3 session-lifecycle seam. The injected rng
feeds serve angles only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

BALL_SIZE = 2.0
SERVE_SPEED = 40.0
SPEEDUP = 1.06
# Capped where a HOLD paddle can provably still return the worst-case shot:
# after its reaction delay it must close |crossing - center| - aim_clamp at
# PADDLE_SPEED before the ball crosses the court. At 80 px/s that fails for a
# band of exit angles; at 70 it would require a crossing 31.5 px off centre,
# beyond the 31 px the court allows. See test_hold_survives_a_minute_*.
MAX_SPEED = 70.0
MAX_ANGLE = math.radians(60.0)
PADDLE_WIDTH = 2.0
PADDLE_HEIGHT = 12.0
PADDLE_INSET = 2.0
PADDLE_SPEED = 45.0
SERVE_PAUSE_S = 1.0
SERVE_MAX_ANGLE = math.radians(30.0)

# Counting a pause down by dt accumulates rounding dust: 30 subtractions of
# 1/30 leave ~2e-16 rather than 0.0. Treat anything under this as expired, so
# a pause of N*dt always ends on tick N instead of one tick late.
_TIMER_EPSILON = 1e-9

Side = Literal["left", "right"]

# How far a paddle center may be from the ball center and still make contact.
# The single source of this geometry fact: the collision test, the reflection
# offset, and the AI's aim math all read it from here.
REACH = PADDLE_HEIGHT / 2 + BALL_SIZE / 2

OUTCOME_LEFT_SCORES = "rally_won_left"
OUTCOME_RIGHT_SCORES = "rally_won_right"


def side_of(outcome: str) -> Side:
    """The side that scores under this outcome string — the one place the
    outcome vocabulary maps to court geometry, so an inverted copy cannot
    hide in a consumer."""
    return "left" if outcome == OUTCOME_LEFT_SCORES else "right"


def opponent(side: Side) -> Side:
    return "right" if side == "left" else "left"


def face_x(side: Side, width: float) -> float:
    """The x-plane where a ball center meets the given paddle's face.

    The sim collides against this plane and the AI predicts crossings at it;
    sharing one definition is what keeps the prediction exact.
    """
    if side == "left":
        return PADDLE_INSET + PADDLE_WIDTH + BALL_SIZE / 2
    return width - PADDLE_INSET - PADDLE_WIDTH - BALL_SIZE / 2


@dataclass(frozen=True)
class RallyWon:
    side: Side
    hits: int
    duration_s: float


class PongState:
    """Read-only view over a PongSim — properties, no setters."""

    __slots__ = ("_sim",)

    def __init__(self, sim: PongSim) -> None:
        self._sim = sim

    @property
    def ball_x(self) -> float:
        return self._sim._ball_x

    @property
    def ball_y(self) -> float:
        return self._sim._ball_y

    @property
    def ball_vx(self) -> float:
        return self._sim._ball_vx

    @property
    def ball_vy(self) -> float:
        return self._sim._ball_vy

    @property
    def left_paddle_y(self) -> float:
        return self._sim._left_y

    @property
    def right_paddle_y(self) -> float:
        return self._sim._right_y

    @property
    def left_score(self) -> int:
        return self._sim._left_score

    @property
    def right_score(self) -> int:
        return self._sim._right_score

    @property
    def serving(self) -> bool:
        return self._sim._serve_timer > 0.0

    @property
    def serve_seconds_remaining(self) -> float:
        return max(0.0, self._sim._serve_timer)

    @property
    def rally_hits(self) -> int:
        return self._sim._rally_hits

    @property
    def rally_time(self) -> float:
        return self._sim._rally_time

    @property
    def width(self) -> float:
        return self._sim._width

    @property
    def height(self) -> float:
        return self._sim._height


class PongSim:
    def __init__(
        self,
        rng: random.Random,
        *,
        width: float = 64.0,
        height: float = 64.0,
        left_score: int = 0,
        right_score: int = 0,
    ) -> None:
        self._rng = rng
        self._width = float(width)
        self._height = float(height)
        self._left_score = left_score
        self._right_score = right_score
        self._left_y = self._height / 2
        self._right_y = self._height / 2
        self._ball_x = self._width / 2
        self._ball_y = self._height / 2
        self._ball_vx = 0.0
        self._ball_vy = 0.0
        self._serve_timer = SERVE_PAUSE_S
        self._serve_toward: Side = "left" if self._rng.random() < 0.5 else "right"
        self._last_hit: Side | None = None
        self._rally_hits = 0
        self._rally_time = 0.0
        self._state = PongState(self)

    @property
    def state(self) -> PongState:
        return self._state

    def tick(self, inputs: Sequence[float], dt: float) -> tuple[RallyWon, ...]:
        """Advance the world. Inputs are ANALOG throttles in [-1, 1].

        A real joystick is analog; the original -1/0/+1 was a
        structural-simplicity choice, not an integrity requirement, and it put
        a quantization floor under everything the AI aims at (a paddle could
        only ever rest on a PADDLE_SPEED*dt lattice). The integrity rule is
        untouched: the sim still owns PADDLE_SPEED, so a throttle scales the
        step and nothing can teleport. bool stays rejected — True is not a
        half-speed nudge, it is a wiring bug.
        """
        if len(inputs) != 2:
            raise ValueError(f"expected 2 inputs, got {len(inputs)}")
        for value in inputs:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not -1.0 <= value <= 1.0  # also rejects NaN
            ):
                raise ValueError(f"illegal input: {value!r}")
        self._left_y = self._move_paddle(self._left_y, inputs[0], dt)
        self._right_y = self._move_paddle(self._right_y, inputs[1], dt)
        if self._serve_timer > 0.0:
            self._serve_timer -= dt
            if self._serve_timer <= _TIMER_EPSILON:
                self._serve()
            return ()
        return self._advance_ball(dt)

    def _move_paddle(self, y: float, direction: float, dt: float) -> float:
        half = PADDLE_HEIGHT / 2
        y += direction * PADDLE_SPEED * dt
        return min(max(y, half), self._height - half)

    def _serve(self) -> None:
        self._serve_timer = 0.0
        angle = self._rng.uniform(-SERVE_MAX_ANGLE, SERVE_MAX_ANGLE)
        direction = -1.0 if self._serve_toward == "left" else 1.0
        self._ball_vx = direction * math.cos(angle) * SERVE_SPEED
        self._ball_vy = math.sin(angle) * SERVE_SPEED

    def _advance_ball(self, dt: float) -> tuple[RallyWon, ...]:
        self._rally_time += dt
        remaining = dt
        while remaining > _TIMER_EPSILON:
            impact = self._first_impact(remaining)
            if impact is None:
                self._ball_x += self._ball_vx * remaining
                self._ball_y += self._ball_vy * remaining
                break
            t, kind = impact
            self._ball_x += self._ball_vx * t
            self._ball_y += self._ball_vy * t
            remaining -= t
            if kind == "wall":
                self._ball_vy = -self._ball_vy
            else:
                self._hit_paddle(kind)
            self._release_repeat_guard()
        self._release_repeat_guard()
        return self._check_score()

    def _first_impact(self, remaining: float) -> tuple[float, Side | Literal["wall"]] | None:
        """Earliest impact within `remaining` seconds: walls and paddle
        planes, by time of impact. Paddles are static during ball advance
        (they moved earlier this tick)."""
        half = BALL_SIZE / 2
        best: tuple[float, Side | Literal["wall"]] | None = None
        if self._ball_vy < 0.0:
            best = self._consider(best, (half - self._ball_y) / self._ball_vy, "wall", remaining)
        elif self._ball_vy > 0.0:
            best = self._consider(
                best, (self._height - half - self._ball_y) / self._ball_vy, "wall", remaining
            )
        if self._ball_vx < 0.0 and self._last_hit != "left":
            t = (face_x("left", self._width) - self._ball_x) / self._ball_vx
            if self._paddle_covers("left", t):
                best = self._consider(best, t, "left", remaining)
        elif self._ball_vx > 0.0 and self._last_hit != "right":
            t = (face_x("right", self._width) - self._ball_x) / self._ball_vx
            if self._paddle_covers("right", t):
                best = self._consider(best, t, "right", remaining)
        return best

    def _consider(
        self,
        best: tuple[float, Side | Literal["wall"]] | None,
        t: float,
        kind: Side | Literal["wall"],
        remaining: float,
    ) -> tuple[float, Side | Literal["wall"]] | None:
        if t < 0.0 or t > remaining:
            return best
        if best is None or t < best[0]:
            return (t, kind)
        return best

    def _paddle_covers(self, side: Side, t: float) -> bool:
        if t < 0.0:
            return False
        y = self._ball_y + self._ball_vy * t
        paddle_y = self._left_y if side == "left" else self._right_y
        return abs(y - paddle_y) <= REACH

    def _hit_paddle(self, side: Side) -> None:
        paddle_y = self._left_y if side == "left" else self._right_y
        offset = min(max((self._ball_y - paddle_y) / REACH, -1.0), 1.0)
        speed = min(math.hypot(self._ball_vx, self._ball_vy) * SPEEDUP, MAX_SPEED)
        angle = offset * MAX_ANGLE
        direction = 1.0 if side == "left" else -1.0
        self._ball_vx = direction * math.cos(angle) * speed
        self._ball_vy = math.sin(angle) * speed
        self._last_hit = side
        self._rally_hits += 1

    def _release_repeat_guard(self) -> None:
        # A paddle may not re-hit until the ball has crossed the midline —
        # prevents repeated hits while overlapping the plane.
        mid = self._width / 2
        if self._last_hit == "left" and self._ball_x > mid:
            self._last_hit = None
        elif self._last_hit == "right" and self._ball_x < mid:
            self._last_hit = None

    def _check_score(self) -> tuple[RallyWon, ...]:
        half = BALL_SIZE / 2
        if self._ball_x + half < 0.0:
            return (self._end_rally("right"),)
        if self._ball_x - half > self._width:
            return (self._end_rally("left"),)
        return ()

    def _end_rally(self, winner: Side) -> RallyWon:
        event = RallyWon(winner, self._rally_hits, self._rally_time)
        if winner == "left":
            self._left_score += 1
        else:
            self._right_score += 1
        self._serve_toward = "right" if winner == "left" else "left"
        self._ball_x = self._width / 2
        self._ball_y = self._height / 2
        self._ball_vx = 0.0
        self._ball_vy = 0.0
        self._serve_timer = SERVE_PAUSE_S
        self._rally_hits = 0
        self._rally_time = 0.0
        self._last_hit = None
        return event
