"""Staged-predictive runner controller — the sole consumer of directives.

Three layers (spec section 6): route baseline, pacing, delivery. The goal
fence is UNCONDITIONAL: evaluated every tick regardless of stance, latch,
pacing state, or directive presence — only a delivery-layer commit whose
contact renders inside the CURRENT live directive's window may authorize
crossing the hold point. All randomness from the injected rng.
"""

from __future__ import annotations

import random

from arcade_clock.games.contract import Directive
from arcade_clock.games.platformer.levelgen import (
    CRUISE_SPEED,
    HOLD_GAP,
    RUNNER_H,
    RUNNER_W,
    _grounded_y,
)
from arcade_clock.games.platformer.planner import is_parked, may_commit
from arcade_clock.games.platformer.sim import (
    CEREMONY_S,
    COIN_SIZE,
    OUTCOME_FLAG,
    PlatformerState,
    RunnerInput,
)

COMMIT_WINDOW_S = 20.0     # delivery layer watches inside this horizon
_SLACK_HIGH_S = 4.0        # more slack than this: dawdle/idle
_MARK_LOOKAHEAD = 2.0      # jump when a mark is this close ahead
# Tuned down from 10.0 (seed sweep, see task-7-report.md): a hop triggered
# right at the far edge of the band can overtake a walker mid-flight for a
# stomp immediately before a second hazard. 9.0 keeps the reaction window
# (still hops well before contact) while leaving more flat ground before the
# next hazard.
_ENEMY_NEAR, _ENEMY_FAR = 2.0, 9.0
_HESITATE_BAND = (3.0, 8.0)
_HESITATE_S = 0.25
_HESITATE_P = 0.10
_IDLE_HOP_S = (1.2, 2.2)
_BAT_IDLE_CLEARANCE = 8.0
_BEETLE_IDLE_HORIZON = 36.0
# ~1.9x a full jump's horizontal reach (spec section 4: apex 12 px, ~19 px
# total at cruise) — the idle-bounce is meant to be a cosmetic hop in
# place, but `RunnerInput.jump` always launches at full JUMP_SPEED
# regardless of context, so an idle-bounce fired right before a real
# hazard mark spends that mark's short _MARK_LOOKAHEAD reaction window on
# a random cosmetic hop instead, desynchronizing the runner's arrival at
# the mark that actually mattered. Measured (see task-7-report.md
# "Continuous-leg robustness pass" — swept 0/12/24/30/36/42/48/60/96,
# 36-42 is the flat minimum): suppressing idle-bounces this close to an
# upcoming mark keeps the runner's approach to multi-jump chunks (e.g. a
# gap with a floating mid-platform) on the level's own tuned liftoff
# timing, with no measured effect on collected coins (the idle-bounce
# itself never advances x; skipping it only removes a mistimed jump).
_IDLE_MARK_HORIZON = 36.0


class SecondTracker:
    """Scale-correct civil second via anchored interpolation (spec section 2)."""

    def __init__(self, initial_second: int) -> None:
        self._s0 = float(initial_second)
        self._t0: float | None = None

    def note_new_level(self) -> None:
        self._s0, self._t0 = 0.0, None

    def second(self, now: float, deadline: float | None) -> float:
        if self._t0 is None:
            self._t0 = now
        if deadline is None or deadline <= self._t0:
            return min(59.0, self._s0)
        frac = max(0.0, (now - self._t0) / (deadline - self._t0))
        return min(59.0, self._s0 + (60.0 - self._s0) * frac)


class PlatformerController:
    def __init__(self, rng: random.Random, *, initial_second: int) -> None:
        self._rng = rng
        self._tracker = SecondTracker(initial_second)
        self._world: tuple[int, int] | None = None
        self._directive_id: int | None = None
        self._committed: int | None = None
        self._hesitate_mark: float | None = None
        self._hesitate_until = 0.0
        self._next_hop_at: float | None = None
        self._coin_cursor = 0  # index of the first possibly-untaken coin

    def decide(
        self,
        state: PlatformerState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> RunnerInput:
        world = (state.world_h, state.world_m)
        if self._world is not None and world != self._world:
            self._tracker.note_new_level()
            self._committed = None
            self._hesitate_mark = None
            self._coin_cursor = 0
        self._world = world
        if not state.active_play:
            return RunnerInput(0.0)
        if directive is None:
            if self._directive_id is not None:
                self._directive_id = None
                self._committed = None
        elif directive.id != self._directive_id:
            self._directive_id = directive.id
            self._committed = None

        live = (
            directive is not None
            and directive.outcome == OUTCOME_FLAG
            and not is_parked(directive.deadline, now)
        )
        x = state.runner_x

        # --- delivery layer: the ONLY authorization to cross the fence ---
        # `live` does not narrow `directive` for mypy, so the branch opens
        # with an explicit assert. A positive COMMIT_WINDOW_S makes "past
        # the deadline" a subset of "inside the commit horizon", so the
        # expired/ASAP case needs no disjunct of its own — may_commit owns
        # that branch.
        authorized = False
        if live:
            assert directive is not None
            if directive.deadline - now <= COMMIT_WINDOW_S:
                if self._committed == directive.id or may_commit(
                    x, state.goal_contact_x, directive.deadline, now
                ):
                    self._committed = directive.id
                    authorized = True
        if authorized:
            # Full-throttle sprint to the flag. A commit issued while still
            # left of the corridor step (may_commit's distances are exact
            # only on flat ground) would otherwise sprint into the step
            # wall — _jump_decision's corridor-step clause covers it, and
            # the jump carries full horizontal speed so the ETA is
            # unchanged.
            throttle = self._step(x, state.goal_contact_x + 1.0, dt)
            jump = self._jump_decision(state, throttle, now)
            return RunnerInput(throttle, jump=jump)

        # --- pacing layer ---
        deadline: float | None = None
        if live:
            assert directive is not None
            deadline = directive.deadline
        sec = self._tracker.second(now, deadline)
        target = self._pacing_target(state, sec, deadline, now)
        throttle = self._step(x, target, dt)
        if not state.grounded:
            bottom = state.runner_y + RUNNER_H
            over_gap = _grounded_y(
                state.level.solid, x + RUNNER_W / 2.0
            ) is None
            safely_above_monster = any(
                e.alive
                and e.kind != "bat"
                and 0.0 <= e.x - x <= 6.0
                and bottom < e.y - 1.0
                for e in state.enemies
            )
            if throttle <= 0.0 and (over_gap or safely_above_monster):
                # A due coin can be reached horizontally before the flight
                # is over. Stopping above a gap, or steering back toward a
                # monster already cleared vertically, turns a safe arc into
                # a fall/contact; carry forward until solid ground returns.
                throttle = 1.0
        if not state.grounded and throttle > 0.0:
            # Airborne: a jump's horizontal speed is constant (only gravity
            # acts on it), and arc coins are placed ON the full-throttle
            # parabola (levelgen.py's _ARC_POINTS assume it). Letting the
            # coin-chase target's exact-landing deceleration touch airborne
            # throttle would decelerate x early relative to that assumed
            # curve, arriving at the coin's x while still high up and then
            # sitting horizontally frozen (throttle pinned at 0, since
            # target == x) for the rest of the fall waiting to sink onto the
            # coin's y — burning up to a second of runway per jump. Full
            # forward throttle for the whole flight keeps the actual
            # trajectory on the assumed one.
            throttle = 1.0
            # ...except when the flight path would graze an enemy before
            # clearing it vertically (a rising jump against a closing
            # walker, or a landing flush against a paused hopper — both
            # measured death modes). Brake back until clear, but only where
            # solid ground exists below: over a gap the full-throttle
            # parabola IS the safe path, so gap jumps are never braked.
            for e in state.enemies:
                if (
                    e.alive
                    and -1.0 <= e.x - x <= 6.0
                    and bottom >= e.y - 1.0
                    and _grounded_y(state.level.solid, x) is not None
                ):
                    throttle = -1.0
                    break
        jump = self._jump_decision(state, throttle, now)
        throttle = self._hesitation(state, throttle, now)
        # --- the unconditional goal fence ---
        # A cap, never a drive: _step's exact-stop value is the largest
        # legal forward throttle toward the hold, and routing through the
        # helper picks up its dt <= 0 guard.
        throttle = min(throttle, self._step(x, state.hold_x, dt))
        return RunnerInput(throttle, jump=jump)

    def _pacing_target(
        self,
        state: PlatformerState,
        sec: float,
        deadline: float | None,
        now: float,
    ) -> float:
        """Due coin first; idle when comfortably ahead; else the hold.

        Coins are in schedule order (strictly increasing x); the first
        untaken coin at or ahead of the runner is the next route coin. If
        its coin-second is due, chase it; if it is still in the future and
        we hold ample slack, idle in place (the idle-bounce lives in
        _jump_decision); otherwise cruise for the hold."""
        coins = state.level.coins
        taken = state.coin_taken
        i = self._coin_cursor
        while i < len(coins) and taken[coins[i].second]:
            i += 1  # the collected prefix never needs rescanning
        self._coin_cursor = i
        nxt = None
        for j in range(i, len(coins)):
            c = coins[j]
            if not taken[c.second] and c.x > state.runner_x - 2.0:
                nxt = c
                break
        if nxt is not None and nxt.second <= sec + 1.0:
            return nxt.x
        if deadline is not None:
            # Reserve = travel to the hold, the final approach, and the
            # fixed flag ceremony — slack is what remains after all three.
            slack = (deadline - now) - (
                (state.hold_x - state.runner_x) / CRUISE_SPEED
                + HOLD_GAP / CRUISE_SPEED
                + CEREMONY_S
            )
            if slack > _SLACK_HIGH_S:
                return state.runner_x          # idle in place
        return state.hold_x

    def _step(self, x: float, target: float, dt: float) -> float:
        step = CRUISE_SPEED * dt
        if step <= 0.0:
            return 0.0
        return min(max((target - x) / step, -1.0), 1.0)

    def _jump_decision(self, state: PlatformerState, throttle: float, now: float) -> bool:
        if not state.grounded:
            return False
        x = state.runner_x
        moving = throttle > 0.2
        if moving and any(0.0 <= m - x <= _MARK_LOOKAHEAD for m in state.level.jump_marks):
            return True
        if moving and x < state.corridor_x and any(
            e.alive
            and e.kind != "bat"
            and _ENEMY_NEAR <= e.x - x <= _ENEMY_FAR
            and abs(e.y - state.runner_y) < 8.0
            for e in state.enemies
        ):
            return True                        # hop the patrol (often a stomp)
        if moving and 0.0 <= state.corridor_x - x <= _MARK_LOOKAHEAD + 4.0:
            return True                        # the 1-tile corridor step
        if not moving:                          # idle-bounce
            if any(
                e.alive
                and e.kind == "bat"
                and abs(e.x - x) <= _BAT_IDLE_CLEARANCE
                for e in state.enemies
            ):
                return False  # stay below the bat until its patrol clears us
            if any(
                e.alive
                and e.kind == "beetle"
                and 10.0 < e.x - x <= _BEETLE_IDLE_HORIZON
                for e in state.enemies
            ):
                return False  # save the jump until the charge enters hop range
            if any(
                not state.coin_taken[coin.second]
                and abs(coin.x - x) <= RUNNER_H / 2
                and coin.y + COIN_SIZE < state.runner_y
                for coin in state.level.coins
            ):
                return True  # collect a due arc coin when joining mid-level
            if any(
                e.alive
                and e.kind != "bat"
                and abs(e.x - x) <= 10.0
                and abs(e.y - state.runner_y) < 8.0
                for e in state.enemies
            ):
                return True  # defensive hop: a patrol is closing on an idler
            if self._next_hop_at is None:
                self._next_hop_at = now + self._rng.uniform(*_IDLE_HOP_S)
            near_mark = any(
                0.0 <= m - x <= _IDLE_MARK_HORIZON for m in state.level.jump_marks
            )
            if now >= self._next_hop_at and not near_mark:
                self._next_hop_at = now + self._rng.uniform(*_IDLE_HOP_S)
                return True
        return False

    def _hesitation(self, state: PlatformerState, throttle: float, now: float) -> float:
        """Bounded cosmetic delay before a big jump, spent only with slack."""
        if now < self._hesitate_until:
            return 0.0
        if throttle <= 0.2 or not state.grounded:
            return throttle
        x = state.runner_x
        for m in state.level.jump_marks:
            if _HESITATE_BAND[0] <= m - x <= _HESITATE_BAND[1] and m != self._hesitate_mark:
                self._hesitate_mark = m
                if self._rng.random() < _HESITATE_P:
                    self._hesitate_until = now + _HESITATE_S
                    return 0.0
        return throttle
