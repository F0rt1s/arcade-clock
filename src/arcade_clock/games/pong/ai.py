"""Staged-predictive paddle controller — the sole consumer of directives.

One mechanism per tick: predict -> target -> move. Output is an analog
throttle in [-1, 1]; the sim owns paddle speed, so nothing here can teleport.
Natural play (NEUTRAL/HOLD) still emits only -1/0/+1 so it keeps its human
look — delivery alone spends the analog range, to land on its aim exactly.
All randomness comes from the injected rng: decisions are replayable.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from arcade_clock.games.contract import Directive
from arcade_clock.games.pong.planner import Advice, advise, heading, predict_crossing_y
from arcade_clock.games.pong.sim import (
    OUTCOME_LEFT_SCORES,
    OUTCOME_RIGHT_SCORES,
    PADDLE_HEIGHT,
    PADDLE_SPEED,
    REACH,
    PongState,
    Side,
    face_x,
    side_of,
)

log = logging.getLogger("clock.pong.ai")

NEUTRAL = "neutral"
HOLD = "hold"
THROW = "throw"
PRESS = "press"

COMMIT_WINDOW_S = 10.0
# Load-bearing invariant: MISS_MARGIN > AiParams.deadband. On the NEUTRAL
# flub path a paddle stops within `deadband` of its target, so an engineered
# miss ends up at least REACH + MISS_MARGIN - deadband from the crossing; that
# must exceed REACH or the sim's _paddle_covers turns the miss into a return.
# 7 + 2.5 - 2.0 = 7.5, so 0.5 px spare. A delivering THROW lands on the target
# exactly (analog throttle), so it clears REACH by the full MISS_MARGIN.
#
# That 0.5 px is NOT the planner's `_CONTACT_MARGIN`, which also reads 0.5 —
# the two are independent and merely coincide today. This one is
# MISS_MARGIN - AiParams.deadband and guards a miss that must MISS; that one
# is REACH - _AIM_LIMIT and guards a contact that must CONNECT. Moving either
# constant leaves the other alone.
MISS_MARGIN = 2.5

# The shortest sprint that still reads as an attempt (4 ticks at full paddle
# speed). Purely presentational: an engineered miss whose near-side stop is
# closer than this swings through the ball's path instead, because a paddle
# that barely moves before a miss is the rig's visual tell. No delivery
# arithmetic consumes it — the ball is never touched either way.
_LUNGE_MIN = 6.0


@dataclass(frozen=True)
class AiParams:
    reaction_delay: tuple[float, float] = (0.08, 0.15)
    aim_sigma: float = 2.0
    flub_probability: float = 0.10
    deadband: float = 2.0


class PaddleController:
    def __init__(
        self, side: Side, rng: random.Random, params: AiParams = AiParams()
    ) -> None:
        self._side = side
        self._rng = rng
        self._params = params
        self._directive_id: int | None = None
        self._warned = False
        self._react_at: float | None = None  # None: no approach in progress
        self._target: float | None = None
        self._target_stance: str | None = None
        self._advice_key: tuple[int, int, int] | None = None
        self._advice: Advice | None = None
        self._miss_y: float | None = None  # latched lunge target, per leg

    def decide(
        self,
        state: PongState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> float:
        """Analog throttle in [-1, 1]. NEUTRAL and HOLD still emit only
        -1/0/+1 — natural play is meant to look human, and a paddle that
        glides onto its mark reads as a machine. Delivery alone spends the
        analog range, where landing ON the aim is the entire job."""
        stance = self._stance(directive, now)
        paddle_y = (
            state.left_paddle_y if self._side == "left" else state.right_paddle_y
        )
        if stance in (THROW, PRESS):
            assert directive is not None  # stances only exist under a directive
            return self._delivery_move(state, directive, now, paddle_y, stance, dt)
        if state.serving or not heading(state, self._side):
            self._react_at = None
            self._clear_target()
            return self._move_toward(paddle_y, state.height / 2)
        if self._react_at is None:  # a new approach begins
            self._react_at = now + self._rng.uniform(*self._params.reaction_delay)
            self._clear_target()
        if now < self._react_at:
            return 0
        if self._target is None or self._target_stance != stance:
            self._target = self._pick_target(state, stance)
            self._target_stance = stance
        return self._move_toward(paddle_y, self._target)

    def _advice_for(
        self, state: PongState, directive: Directive, now: float, scorer: Side
    ) -> Advice:
        """The plan for the current flight leg, computed once and latched.

        The plan is physically latched the moment a return is struck: the ball
        carries it, so between hits the answer is a constant. `rally_hits` and
        the sign of `ball_vx` together name the leg — a wall bounce flips only
        vy and must NOT invalidate it, and the crossing prediction folds walls
        exactly, so it does not need to. Recomputing every tick instead let the
        aim drift as the candidate set narrowed, which spent the paddle's
        travel budget chasing a moving target; latching also keeps the pair
        search off the per-frame path, which is what makes this affordable on
        a Pi Zero.
        """
        key = (directive.id, state.rally_hits, (state.ball_vx > 0) - (state.ball_vx < 0))
        latched = self._advice
        if key != self._advice_key or latched is None:
            latched = advise(state, directive.deadline, now, scorer)
            self._advice_key = key
            self._advice = latched
            self._miss_y = None  # new leg: the lunge target re-derives once
        return latched

    def _delivery_move(
        self,
        state: PongState,
        directive: Directive,
        now: float,
        paddle_y: float,
        stance: str,
        dt: float,
    ) -> float:
        """Deterministic delivery: no rng, no reaction delay — the planner's
        output is a pure function of the trajectory, so re-consulting it
        every tick cannot oscillate within an approach."""
        scorer = side_of(directive.outcome)
        advice = self._advice_for(state, directive, now, scorer)
        if state.serving or not heading(state, self._side):
            return self._throttle(paddle_y, state.height / 2, dt)
        crossing = predict_crossing_y(state, face_x(self._side, state.width))
        if stance == THROW:
            if advice.loser_miss:
                return self._lunge_miss(state, paddle_y, crossing, dt)
            # Not missing: this return is a shaping lever, not filler. The
            # planner's aim delta walks the rally's phase toward the
            # deadline; None keeps the old flat-crossing behavior.
            aim = advice.loser_offset
            return self._throttle(
                paddle_y, crossing + (aim if aim is not None else 0.0), dt
            )
        offset = advice.scorer_offset
        return self._throttle(
            paddle_y, crossing - (offset if offset is not None else 0.0), dt
        )

    def _lunge_miss(
        self, state: PongState, paddle_y: float, crossing: float, dt: float
    ) -> float:
        """An engineered miss played as an attempt: hold, lunge, fall short.

        Pre-parking on the miss position is the rig's visual tell — a paddle
        standing motionless beside the ball's path for a whole flight leg
        reads as thrown. The kinematics of a genuine near-miss are a late
        start at full speed, so that is what this schedules: stay put while
        there is slack, sprint for the ball when the remaining flight time
        just fails to cover the distance, and stop on the miss boundary
        about two ticks before the ball crosses the plane. Deterministic and
        rng-free like all delivery movement: the start instant is a pure
        function of the trajectory, and once the lunge is running both sides
        of the slack test shrink in lockstep, so re-deciding it every tick
        cannot oscillate.
        """
        t_cross = (face_x(self._side, state.width) - state.ball_x) / state.ball_vx
        if t_cross <= 0.0:
            return 0.0  # past the plane: the miss already happened; hold
        if self._miss_y is None:
            # Chosen ONCE per flight leg (like the advice itself): the sprint
            # may carry the paddle across the ball's path, which flips which
            # side is "near" — re-deriving the target mid-lunge turns the
            # swing into a jitter, so the leg's first tick decides and the
            # latch holds it.
            miss_side = 1.0 if paddle_y >= crossing else -1.0
            near = self._miss_target(crossing, miss_side, state.height)
            far = self._miss_target(crossing, -miss_side, state.height)
            if abs(near - crossing) <= REACH:
                # Court-clamped: the only legal miss is across the ball's
                # path. Only one side can ever be clamped short — the court
                # is wider than two retreats — so flipping always resolves.
                self._miss_y = far
            else:
                self._miss_y = near
                # Two configurations read wrong from the near side: sitting
                # INSIDE the boundary (the "miss" is a retreat away from the
                # incoming ball — a dodge) and sitting almost ON it (a
                # sprint under _LUNGE_MIN is indistinguishable from parking;
                # mid-court crossings put the re-centered paddle there
                # often). Both are fixed the same way: swing THROUGH the
                # path to the far side — an overshot attempt — whenever the
                # flight leaves time for the longer travel.
                dodge = abs(paddle_y - crossing) < abs(near - crossing)
                shallow = abs(near - paddle_y) < _LUNGE_MIN
                if (dodge or shallow) and abs(far - crossing) > REACH and (
                    abs(far - paddle_y) / PADDLE_SPEED + 2.0 * dt <= t_cross
                ):
                    self._miss_y = far
        target = self._miss_y
        if abs(target - paddle_y) / PADDLE_SPEED + 2.0 * dt < t_cross:
            return 0.0  # slack left: lunging now would park early — wait
        return self._throttle(paddle_y, target, dt)

    def _miss_target(self, crossing: float, side: float, height: float) -> float:
        """An engineered-miss aim, clamped to the court exactly as the sim
        clamps a paddle. The clamp is the point: a retreat aimed off the court
        does not put the paddle off the court, it parks it at the wall, and
        near a wall that can leave it within REACH of the ball."""
        half = PADDLE_HEIGHT / 2
        return min(max(crossing + side * (REACH + MISS_MARGIN), half), height - half)

    def _throttle(self, paddle_y: float, target: float, dt: float) -> float:
        """The exact analog step: full speed while the target is more than one
        tick away, and precisely the fraction that lands ON it for the last
        one.

        This is what removes the quantization floor. Under -1/0/+1 a paddle
        could only ever rest on a PADDLE_SPEED*dt lattice (1.5 px here), so a
        planned contact offset was realized to within a deadband — and at a
        moderate contact angle one pixel of that error is worth about two
        ticks of flight time, against a landing window only three ticks wide.
        Landing on the aim exactly makes rest positions continuous, so the
        planner's candidate grid stops being a lattice approximation and the
        realized landing matches the planned one.
        """
        step = PADDLE_SPEED * dt
        if step <= 0.0:
            return 0.0
        return min(max((target - paddle_y) / step, -1.0), 1.0)

    def _pick_target(self, state: PongState, stance: str) -> float:
        """NEUTRAL/HOLD aiming only — THROW/PRESS route through the planner
        before staging ever happens, so no paddle_y-dependent miss aim
        survives here."""
        crossing = predict_crossing_y(state, face_x(self._side, state.width))
        offset = self._rng.gauss(0.0, self._params.aim_sigma)
        if stance == NEUTRAL and self._rng.random() < self._params.flub_probability:
            miss_side = 1.0 if offset >= 0 else -1.0
            return crossing + miss_side * (REACH + MISS_MARGIN)
        limit = PADDLE_HEIGHT / 2 - 1.0  # clamp guarantees contact
        return crossing + min(max(offset, -limit), limit)

    def _move_toward(self, paddle_y: float, target: float) -> int:
        """NEUTRAL/HOLD stepping: full tilt or nothing, with a deadband so a
        settled paddle does not thrash. Delivery uses _throttle instead."""
        delta = target - paddle_y
        if abs(delta) <= self._params.deadband:
            return 0
        return 1 if delta > 0 else -1

    def _clear_target(self) -> None:
        self._target = None
        self._target_stance = None
        self._advice_key = None  # a superseded directive latches nothing
        self._miss_y = None

    def _stance(self, directive: Directive | None, now: float) -> str:
        if directive is None:
            if self._directive_id is not None:
                self._directive_id = None
                self._clear_target()
            return NEUTRAL
        if directive.id != self._directive_id:
            self._directive_id = directive.id
            self._warned = False
            self._clear_target()
        if directive.outcome not in (OUTCOME_LEFT_SCORES, OUTCOME_RIGHT_SCORES):
            if not self._warned:
                log.warning(
                    "unknown_outcome",
                    extra={"outcome": directive.outcome, "directive_id": directive.id},
                )
                self._warned = True
            return HOLD
        if directive.deadline - now > COMMIT_WINDOW_S:
            return HOLD
        return PRESS if side_of(directive.outcome) == self._side else THROW
