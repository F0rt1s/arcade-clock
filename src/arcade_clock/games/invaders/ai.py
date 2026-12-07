"""Legal-input player controller for Pixel Invasion."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from arcade_clock.games.contract import Directive
from arcade_clock.games.invaders.planner import (
    DT,
    can_rebind_finisher,
    candidate_shot,
    fire_is_legal,
    is_final_saucer_shot,
    next_command_hit_slot,
    predict_hit,
)
from arcade_clock.games.invaders.sim import (
    ALIEN_WIDTH,
    PLAYER_BULLET_SPEED,
    PLAYER_SPEED,
    SAUCER_HEIGHT,
    SAUCER_SPEED,
    SAUCER_WIDTH,
    SAUCER_Y,
    InvadersInput,
    InvadersState,
)

if TYPE_CHECKING:
    from arcade_clock.games.contract import Controller

FINAL_LANE_COMMIT_S = 1.3


def _throttle(delta: float, dt: float) -> float:
    if dt <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, delta / (PLAYER_SPEED * dt)))


def _dodge_span(kind: str) -> float:
    return 10.5 if kind == "bomb" else 9.0


class InvadersController:
    def __init__(self, rng: random.Random) -> None:
        self._planned_deaths = rng.randrange(3)
        self._aim_bias = rng.choice((-0.35, 0.0, 0.35))
        self._last_directive_id: int | None = None
        self._dodge_shot_id: int | None = None
        self._dodge_move = 0.0
        self._command_lane_move: float | None = None

    def decide(
        self,
        state: InvadersState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> InvadersInput:
        rebind_finisher = (
            can_rebind_finisher(state, directive.deadline, now)
            if directive is not None
            and directive.id != self._last_directive_id
            else False
        )
        inp = self._decide(state, directive, now, dt)
        return InvadersInput(
            move=inp.move,
            fire=inp.fire,
            finisher=inp.finisher,
            directive_id=directive.id if directive is not None else None,
            rebind_finisher=rebind_finisher,
        )

    def _decide(
        self,
        state: InvadersState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> InvadersInput:
        if directive is not None and directive.id != self._last_directive_id:
            self._last_directive_id = directive.id
            self._command_lane_move = None
        if state.player_mode != "alive" or state.phase in ("celebrating", "complete", "defeated"):
            self._dodge_shot_id = None
            return InvadersInput(0.0)
        dodge = self._dodge(state)
        if state.phase in ("entry", "formation"):
            if dodge is not None:
                return InvadersInput(dodge)
            return self._formation_input(state, directive, now, dt)
        if state.phase == "command":
            command = self._command_input(state, directive, now, dt)
            if command.fire:
                return command
            return InvadersInput(dodge) if dodge is not None else command
        return InvadersInput(0.0)

    def _dodge(self, state: InvadersState) -> float | None:
        # A dodge owns steering until its shot passes. Once horizontally
        # clear, hold still instead of letting aim pull the ship back across
        # the trigger edge; one neutral release tick prevents a snap-back
        # when a bunker destroys the shot between decisions.
        if self._dodge_shot_id is not None:
            held = next(
                (
                    shot
                    for shot in state.projectiles()
                    if shot.owner == "enemy" and shot.id == self._dodge_shot_id
                ),
                None,
            )
            if held is not None and held.y <= state.player_y:
                if abs(held.x - state.player_x) <= _dodge_span(held.kind):
                    return self._dodge_move
                return 0.0
            self._dodge_shot_id = None
            return 0.0
        threats = [
            shot
            for shot in state.projectiles()
            if shot.owner == "enemy"
            and 40.0 <= shot.y <= state.player_y
            and abs(shot.x - state.player_x) <= _dodge_span(shot.kind)
        ]
        if not threats:
            return None
        threat = max(threats, key=lambda shot: shot.y)
        deaths_seen = 3 - state.lives
        windows = ((15.0, 23.0), (31.0, 39.0))
        wants_death = (
            deaths_seen < self._planned_deaths
            and deaths_seen < len(windows)
            and windows[deaths_seen][0]
            <= state.elapsed_s
            < windows[deaths_seen][1]
        )
        if wants_death and abs(threat.x - state.player_x) <= 4.0:
            return _throttle(threat.x - state.player_x, DT)
        if state.player_x < 9.0:
            move = 1.0
        elif state.player_x > 55.0:
            move = -1.0
        else:
            move = -1.0 if threat.x >= state.player_x else 1.0
        self._dodge_shot_id = threat.id
        self._dodge_move = move
        return move

    def _formation_input(
        self,
        state: InvadersState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> InvadersInput:
        aliens = state.aliens()
        if not aliens:
            return InvadersInput(0.0)
        candidates = sorted(
            aliens,
            key=lambda alien: (
                alien.col not in (2, 4, 1, 3),
                -alien.y,
                alien.id,
            ),
        )
        target = candidates[0]
        flight_s = (state.player_y - 3.0 - target.y) / PLAYER_BULLET_SPEED
        lead = state.formation_direction * max(0.0, flight_s) * 3.0
        desired_x = target.x + ALIEN_WIDTH / 2 + lead + self._aim_bias
        move = _throttle(desired_x - state.player_x, dt)
        shot = candidate_shot(state, move, now)
        deadline = directive.deadline if directive is not None else now + 3600.0
        fire = fire_is_legal(
            state,
            shot,
            deadline=deadline,
            now=now,
        )
        return InvadersInput(move, fire)

    def _command_input(
        self,
        state: InvadersState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> InvadersInput:
        if state.saucer_x is None or directive is None:
            return InvadersInput(0.0)
        flight_s = (
            state.player_y - 3.0 - SAUCER_Y - SAUCER_HEIGHT
        ) / PLAYER_BULLET_SPEED
        direction = 1.0 if state.saucer_side == "left" else -1.0
        desired_x = (
            state.saucer_x
            + SAUCER_WIDTH / 2
            + direction * SAUCER_SPEED * flight_s
        )
        move = _throttle(desired_x - state.player_x, dt)
        shot = candidate_shot(state, move, now)
        if fire_is_legal(
            state,
            shot,
            deadline=directive.deadline,
            now=now,
        ):
            return InvadersInput(
                move,
                True,
                is_final_saucer_shot(state, shot, directive.deadline),
            )
        next_hit_at = next_command_hit_slot(state, directive.deadline, now)
        if next_hit_at - now > FINAL_LANE_COMMIT_S:
            return InvadersInput(move)
        # Matching the saucer behind a surviving bunker never opens a shot:
        # both move at the same speed. Commit briefly to the saucer's leading
        # side, then hold the first clear column until the legal window opens.
        if self._command_lane_move is None:
            prediction = predict_hit(state, shot)
            if prediction is not None and prediction.kind == "bunker":
                self._command_lane_move = direction
        if self._command_lane_move is None:
            return InvadersInput(move)
        for lane_move in (0.0, self._command_lane_move):
            lane_shot = candidate_shot(state, lane_move, now)
            if fire_is_legal(
                state,
                lane_shot,
                deadline=directive.deadline,
                now=now,
            ):
                return InvadersInput(
                    lane_move,
                    True,
                    is_final_saucer_shot(
                        state, lane_shot, directive.deadline
                    ),
                )
        stationary = predict_hit(state, candidate_shot(state, 0.0, now))
        if stationary is not None and stationary.kind == "saucer":
            lane_move = 0.0
        elif stationary is not None and stationary.kind == "bunker":
            lane_move = self._command_lane_move
        else:
            lane_move = move
        return InvadersInput(lane_move)


if TYPE_CHECKING:
    _conforms: Controller[InvadersState, InvadersInput] = InvadersController(
        random.Random(0)
    )
