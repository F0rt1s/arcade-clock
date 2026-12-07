"""Pure 30 FPS planning arithmetic for the Gladius minute outcome."""

from __future__ import annotations

import math

from arcade_clock.games.contract import (
    EDGE_EPSILON,
    LANDING_WINDOW_S,
    Reachability,
    in_landing_window,
)

from .bosses import BOSS_SOURCE_X, BOSS_VOLLEY_DAMAGE, boss_y_for_geometry
from .sim import (
    BOSS_SOURCE_TRAVEL_TICKS,
    DESTRUCTION_S,
    DOUBLE_SPEED_X,
    DOUBLE_SPEED_Y,
    PLAYER_H,
    PLAYER_MAX_Y,
    PLAYER_MIN_Y,
    PLAYER_SPEED,
    GladiusState,
    OUTCOME_MINI_LEVEL_COMPLETE,
)


DT = 1 / 30
PARK_HORIZON_S = 1800.0
WARMUP_LANDINGS = (43.0, 44.5, 46.0, 47.5, 49.0, 50.5, 52.0, 53.5)
FINAL_TRAVEL_TICKS = BOSS_SOURCE_TRAVEL_TICKS[-1]


def ticks_ahead(t_rel: float) -> int:
    """Map a relative event instant to the frame that renders the event."""
    return max(0, math.ceil(t_rel / DT) - 1)


def landing_now(now: float, t_rel: float) -> float:
    """Return the render-frame timestamp for an event ``t_rel`` away."""
    return now + ticks_ahead(t_rel) * DT


def final_fire_frame(deadline: float) -> float:
    """Latest ideal fire frame for the farthest Option's reserved hit."""
    return fire_frame_for_travel_ticks(deadline, FINAL_TRAVEL_TICKS)


def fire_frame_for_travel_ticks(deadline: float, travel_ticks: int) -> float:
    """Return the ideal reserved fire frame for authored boss geometry."""
    target = deadline - DESTRUCTION_S
    return target - travel_ticks * DT


def _completion_after_impact(impact: float) -> float:
    # A live impact installs exactly 150 future destruction ticks.  ``impact``
    # is already the quantized render-frame timestamp, so quantizing again
    # would invent extra frames and can arm fallback before a legal explosion.
    return impact + DESTRUCTION_S


def _hit_ticks(
    state: GladiusState, x: float, y: float, vx: float, vy: float,
    *, spawn_delay: float = 0.0, assume_hit: bool = False,
) -> int | None:
    if vx <= 0.0 or x >= state.boss_hit_x:
        return None
    crossing_s = (state.boss_hit_x - x) / vx
    impact_y = boss_y_for_geometry(
        state.boss_hit_y, state.boss_patrol_amplitude,
        state.boss_patrol_period_s, state.boss_entry_s,
        state.elapsed_s + spawn_delay + crossing_s,
    )
    if not assume_hit and not (
        impact_y - state.boss_hit_height / 2.0
        <= y + vy * crossing_s
        <= impact_y + state.boss_hit_height / 2.0
    ):
        return None
    return max(1, math.ceil(crossing_s / DT - EDGE_EPSILON))


def boss_in_flight_hit_ticks(state: GladiusState) -> tuple[int, ...]:
    """Impact order of real projectiles that will cross the moving hitbox."""
    hits = []
    for projectile in state.projectiles:
        ticks = _hit_ticks(
            state, projectile.x, projectile.y, projectile.vx, projectile.vy,
        )
        if ticks is not None:
            hits.append(ticks)
    return tuple(sorted(hits))


def boss_volley_hit_ticks(
    state: GladiusState, move_y: float = 0.0, *, assume_hits: bool = False,
) -> tuple[int, ...]:
    """Price all forward and DOUBLE shots from the next legal fire input.

    The spawn tick is separate from travel. The optimistic variant is a
    reachability lower bound, not permission for the controller to shoot.
    """
    player_y = max(PLAYER_MIN_Y, min(
        PLAYER_MAX_Y,
        state.player_y + move_y * PLAYER_SPEED * (1 + 0.2 * state.speed_level) * DT,
    ))
    partial = state.barrier_hp == 0 and state.core_hp <= state.boss_final_volley_damage
    hits = []
    for source in range(state.option_count + 1):
        if partial and source < BOSS_VOLLEY_DAMAGE - state.boss_final_volley_damage:
            continue
        y = (
            player_y + PLAYER_H / 2
            if source == 0 else state.option_y_after_tick(source - 1) + 1
        )
        for vx, vy in ((state.boss_primary_projectile_speed, 0.0),
                       (DOUBLE_SPEED_X, DOUBLE_SPEED_Y)):
            if vy != 0.0 and not state.double_active:
                continue
            ticks = _hit_ticks(state, BOSS_SOURCE_X[source], y, vx, vy,
                               spawn_delay=DT, assume_hit=assume_hits)
            if ticks is not None:
                hits.append(ticks)
    return tuple(sorted(hits))


def _boss_completion(
    state: GladiusState, deadline: float, now: float
) -> tuple[float, bool]:
    farthest_travel_ticks = state.boss_farthest_source_travel_ticks
    in_flight = boss_in_flight_hit_ticks(state)
    in_flight_count = len(in_flight)
    hp = state.barrier_hp + state.core_hp
    final_reserve_hp = state.boss_final_volley_damage
    warmup_damage_needed = state.barrier_hp + max(
        0, state.core_hp - final_reserve_hp
    )
    minute_start = deadline - 60.0
    future_warmup_volleys = 0
    for landing in WARMUP_LANDINGS:
        fire = (
            minute_start
            + landing
            - farthest_travel_ticks * DT
        )
        if fire >= now - EDGE_EPSILON:
            future_warmup_volleys += 1
    constructive = warmup_damage_needed <= (
        in_flight_count + BOSS_VOLLEY_DAMAGE * future_warmup_volleys
    )
    constructive = constructive and state.option_count == 2

    if hp > 0 and in_flight_count >= hp:
        impact = landing_now(now, in_flight[hp - 1] * DT)
    else:
        possible_hits = boss_volley_hit_ticks(state, assume_hits=True)
        travel_ticks = (
            possible_hits[hp - 1]
            if 0 < hp <= len(possible_hits) else farthest_travel_ticks
        )
        earliest_fire = max(
            now + state.fire_cooldown_remaining,
            fire_frame_for_travel_ticks(deadline, travel_ticks),
        )
        # This volley does not exist yet: its fire tick first spawns the
        # projectiles, then the lethal shot crosses the authored hit plane.
        impact = earliest_fire + travel_ticks * DT
    return _completion_after_impact(impact), constructive


def assess(
    state: GladiusState,
    outcome: str,
    deadline: float,
    now: float,
) -> Reachability:
    """Assess only outcomes constructible from the visible fixed-grid state."""
    if outcome != OUTCOME_MINI_LEVEL_COMPLETE:
        return "unknown"
    if deadline - now > PARK_HORIZON_S:
        return "unknown"

    if state.phase == "destruction":
        remaining = max(0.0, DESTRUCTION_S - state.destruction_elapsed_s)
        completion = landing_now(now, remaining)
        if in_landing_window(completion, deadline):
            return "reachable"
        if completion > deadline + LANDING_WINDOW_S + EDGE_EPSILON:
            return "unreachable"
        return "unknown"

    if state.phase != "boss":
        return "unknown"

    completion, constructive = _boss_completion(state, deadline, now)
    if constructive and in_landing_window(completion, deadline):
        return "reachable"
    if completion > deadline + LANDING_WINDOW_S + EDGE_EPSILON:
        return "unreachable"
    return "unknown"
