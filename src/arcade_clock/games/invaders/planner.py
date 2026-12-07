"""Pure pacing and shot prediction for Pixel Invasion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from arcade_clock.games.contract import (
    Reachability,
    in_landing_window,
    past_landing_window,
)
from arcade_clock.games.invaders.sim import (
    ALIEN_COUNT,
    ALIEN_HEIGHT,
    ALIEN_WIDTH,
    BOSS_CELEBRATION_S,
    COMMAND_START_S,
    FIRE_COOLDOWN_S,
    FORMATION_DROP,
    FORMATION_ENTRY_S,
    FORMATION_ENTRY_Y,
    FORMATION_MAX_X,
    FORMATION_MIN_X,
    FORMATION_START_Y,
    OUTCOME_WAVE_COMPLETE,
    PLAYER_BULLET_SPEED,
    PLAYER_MAX_X,
    PLAYER_MIN_X,
    PLAYER_SPEED,
    PLAYER_Y,
    SAUCER_HEIGHT,
    SAUCER_MAX_X,
    SAUCER_MAX_HP,
    SAUCER_MIN_X,
    SAUCER_SPEED,
    SAUCER_WIDTH,
    SAUCER_Y,
    Alien,
    InvadersState,
    formation_speed,
)

DT = 1.0 / 30.0
MAX_GHOST_TICKS = 90
FINAL_REGULAR_KILL_OPEN_S = 45.0
PARKED_HORIZON_S = 300.0
COMMAND_HIT_OFFSETS_S = (-11.0, -9.0, -7.0, -5.0)

HitKind = Literal["alien", "bunker", "saucer"]


@dataclass(frozen=True)
class GhostShot:
    x: float
    y: float
    now: float
    allowed: bool


@dataclass(frozen=True)
class PredictedHit:
    kind: HitKind
    target_id: int | None
    ticks: int
    at: float
    elapsed_s: float


_BAND_ANCHORS = (
    (0.0, 0, 0),
    (3.0, 0, 0),
    (15.0, 4, 6),
    (30.0, 9, 11),
    (40.0, 14, 16),
    (47.0, 18, 18),
)


def target_regular_kills(elapsed_s: float) -> tuple[int, int]:
    """The elastic legal band at a point in the minute."""
    if elapsed_s <= 0.0:
        return (0, 0)
    if elapsed_s >= COMMAND_START_S:
        return (ALIEN_COUNT, ALIEN_COUNT)
    for left, right in zip(_BAND_ANCHORS, _BAND_ANCHORS[1:]):
        if elapsed_s <= right[0]:
            span = right[0] - left[0]
            progress = (elapsed_s - left[0]) / span
            low_f = left[1] + (right[1] - left[1]) * progress
            high_f = left[2] + (right[2] - left[2]) * progress
            return (
                max(0, math.floor(low_f + 1e-9)),
                min(ALIEN_COUNT, math.ceil(high_f - 1e-9)),
            )
    return (ALIEN_COUNT, ALIEN_COUNT)


def command_hit_slots(state: InvadersState, deadline: float) -> tuple[float, ...]:
    completed_hits = SAUCER_MAX_HP - state.saucer_hp
    return tuple(
        deadline + offset for offset in COMMAND_HIT_OFFSETS_S[completed_hits:]
    )


def next_command_hit_slot(
    state: InvadersState, deadline: float, now: float
) -> float:
    return next(
        (
            slot
            for slot in command_hit_slots(state, deadline)
            if not past_landing_window(now, slot)
        ),
        deadline - BOSS_CELEBRATION_S,
    )


def _is_scheduled_saucer_hit(
    state: InvadersState, at: float, deadline: float
) -> bool:
    return any(
        in_landing_window(at, slot) for slot in command_hit_slots(state, deadline)
    )


def is_final_saucer_shot(
    state: InvadersState, shot: GhostShot, deadline: float
) -> bool:
    prediction = predict_hit(state, shot)
    return (
        prediction is not None
        and prediction.kind == "saucer"
        and in_landing_window(prediction.at, deadline - BOSS_CELEBRATION_S)
    )


def can_rebind_finisher(
    state: InvadersState, deadline: float, now: float
) -> bool:
    for projectile in state.projectiles():
        if projectile.owner != "player" or projectile.finisher_id is None:
            continue
        prediction = predict_hit(
            state,
            GhostShot(
                x=projectile.x,
                y=projectile.y,
                now=now,
                allowed=True,
            ),
        )
        if (
            prediction is not None
            and prediction.kind == "saucer"
            and in_landing_window(prediction.at, deadline - BOSS_CELEBRATION_S)
        ):
            return True
    return False


def candidate_shot(
    state: InvadersState, move: float, now: float
) -> GhostShot:
    x = min(
        PLAYER_MAX_X,
        max(PLAYER_MIN_X, state.player_x + move * PLAYER_SPEED * DT),
    )
    allowed = (
        state.player_mode == "alive"
        and state.fire_cooldown_s <= 1e-9
        and not any(shot.owner == "player" for shot in state.projectiles())
    )
    return GhostShot(x=x, y=PLAYER_Y - 3.0, now=now, allowed=allowed)


def _segment_crosses(start: float, end: float, top: float, bottom: float) -> bool:
    low = min(start, end)
    high = max(start, end)
    return low <= bottom and high >= top


def _bunker_hit(state: InvadersState, x: float, start_y: float, end_y: float) -> int | None:
    low = min(start_y, end_y) - 0.51
    high = max(start_y, end_y) + 0.51
    candidates: list[tuple[float, int]] = []
    for bunker in state.bunkers():
        for px, py in bunker.pixels:
            absolute_x = bunker.x + px
            absolute_y = bunker.y + py
            if abs(x - absolute_x) <= 0.65 and low <= absolute_y <= high:
                candidates.append((abs(start_y - absolute_y), bunker.id))
    return min(candidates)[1] if candidates else None


def _formation_step(
    x: float,
    y: float,
    direction: int,
    live: int,
    phase: str,
) -> tuple[float, float, int]:
    if phase == "entry":
        next_y = min(
            FORMATION_START_Y,
            y + (FORMATION_START_Y - FORMATION_ENTRY_Y) / FORMATION_ENTRY_S * DT,
        )
        return x, next_y, direction
    if phase != "formation" or live == 0:
        return x, y, direction
    candidate = x + direction * formation_speed(live) * DT
    if candidate < FORMATION_MIN_X or candidate > FORMATION_MAX_X:
        direction *= -1
        y += FORMATION_DROP
        candidate = min(FORMATION_MAX_X, max(FORMATION_MIN_X, candidate))
    return candidate, y, direction


def predict_hit(
    state: InvadersState, ghost: GhostShot
) -> PredictedHit | None:
    """Roll one legal fresh shot over the simulation's 30 Hz rules."""
    if not ghost.allowed:
        return None
    bullet_y = ghost.y
    formation_x = state.formation_x
    formation_y = state.formation_y
    direction = state.formation_direction
    aliens = list(state.aliens())
    saucer_x = state.saucer_x
    saucer_direction = 1.0 if state.saucer_side == "left" else -1.0
    phase = state.phase
    for tick in range(1, MAX_GHOST_TICKS + 1):
        next_x, next_formation_y, direction = _formation_step(
            formation_x,
            formation_y,
            direction,
            len(aliens),
            phase,
        )
        dx = next_x - formation_x
        dy = next_formation_y - formation_y
        if dx or dy:
            aliens = [
                Alien(
                    alien.id,
                    alien.row,
                    alien.col,
                    alien.rank,
                    alien.x + dx,
                    alien.y + dy,
                )
                for alien in aliens
            ]
        formation_x = next_x
        formation_y = next_formation_y
        tick_start_elapsed = state.elapsed_s + (tick - 1) * DT
        if (
            phase == "command"
            and saucer_x is not None
            and tick_start_elapsed >= COMMAND_START_S
        ):
            if saucer_direction > 0.0:
                saucer_x = min(
                    SAUCER_MAX_X, saucer_x + SAUCER_SPEED * DT
                )
            else:
                saucer_x = max(
                    SAUCER_MIN_X, saucer_x - SAUCER_SPEED * DT
                )
        next_y = bullet_y - PLAYER_BULLET_SPEED * DT
        at = ghost.now + (tick - 1) * DT
        elapsed_s = state.elapsed_s + tick * DT
        bunker_id = _bunker_hit(state, ghost.x, bullet_y, next_y)
        if bunker_id is not None:
            return PredictedHit("bunker", bunker_id, tick, at, elapsed_s)
        if phase == "formation":
            for alien in sorted(aliens, key=lambda item: (-item.y, item.id)):
                if (
                    alien.x - 0.5 <= ghost.x <= alien.x + ALIEN_WIDTH + 0.5
                    and _segment_crosses(
                        bullet_y,
                        next_y,
                        alien.y,
                        alien.y + ALIEN_HEIGHT,
                    )
                ):
                    return PredictedHit("alien", alien.id, tick, at, elapsed_s)
        elif phase == "command" and saucer_x is not None:
            if (
                saucer_x - 0.5 <= ghost.x <= saucer_x + SAUCER_WIDTH + 0.5
                and _segment_crosses(
                    bullet_y,
                    next_y,
                    SAUCER_Y,
                    SAUCER_Y + SAUCER_HEIGHT,
                )
            ):
                return PredictedHit("saucer", None, tick, at, elapsed_s)
        bullet_y = next_y
        if bullet_y < -2.0:
            break
    return None


def fire_is_legal(
    state: InvadersState,
    shot: GhostShot,
    *,
    deadline: float,
    now: float,
) -> bool:
    prediction = predict_hit(state, shot)
    if prediction is None or prediction.kind == "bunker":
        return False
    if prediction.kind == "saucer":
        return _is_scheduled_saucer_hit(state, prediction.at, deadline)
    next_kill = state.regular_kills + 1
    _, upper = target_regular_kills(prediction.elapsed_s)
    if next_kill == ALIEN_COUNT and prediction.elapsed_s < FINAL_REGULAR_KILL_OPEN_S:
        return False
    return next_kill <= upper


def assess(
    state: InvadersState,
    outcome: str,
    deadline: float,
    now: float,
) -> Reachability:
    if outcome != OUTCOME_WAVE_COMPLETE:
        return "unreachable"
    if state.lives <= 0 or state.phase == "defeated":
        return "unreachable"
    if deadline - now > PARKED_HORIZON_S:
        return "reachable"
    if state.phase == "complete":
        # The wave label already names the next minute and the short latch
        # deterministically resets into its playable wave. The director may
        # therefore keep the freshly advanced directive live.
        return "reachable"
    if state.phase == "celebrating":
        return (
            "reachable"
            if in_landing_window(now + state.celebration_remaining_s, deadline)
            else "unreachable"
        )
    if state.phase == "command":
        player_ready_at = now
        for projectile in state.projectiles():
            if projectile.owner != "player":
                continue
            prediction = predict_hit(
                state,
                GhostShot(
                    x=projectile.x,
                    y=projectile.y,
                    now=now,
                    allowed=True,
                ),
            )
            if (
                prediction is not None
                and prediction.kind == "saucer"
                and _is_scheduled_saucer_hit(state, prediction.at, deadline)
                and (
                    not in_landing_window(prediction.at, deadline - BOSS_CELEBRATION_S)
                    or projectile.finisher_id is not None
                )
            ):
                return "reachable"
            if prediction is not None:
                player_ready_at = max(player_ready_at, prediction.at + DT)
            else:
                player_ready_at = max(
                    player_ready_at,
                    now + (projectile.y + 2.0) / PLAYER_BULLET_SPEED + DT,
                )
        for move in (-1.0, 0.0, 1.0):
            shot = candidate_shot(state, move, now)
            if fire_is_legal(state, shot, deadline=deadline, now=now):
                return "reachable"
        minimum_flight = (PLAYER_Y - 3.0 - SAUCER_Y - SAUCER_HEIGHT) / PLAYER_BULLET_SPEED
        if player_ready_at + minimum_flight > deadline - BOSS_CELEBRATION_S + 0.100 + 1e-9:
            return "unreachable"
        return "unknown"
    remaining = ALIEN_COUNT - state.regular_kills
    optimistic = remaining * FIRE_COOLDOWN_S + 0.70
    if now + optimistic > deadline + 0.100 + 1e-9:
        return "unreachable"
    return "unknown"
