"""Directive-only legal-input controller for a Gladius world."""

from __future__ import annotations

import math
import random

from arcade_clock.games.contract import Directive

from .bosses import BOSS_SOURCE_X, boss_y_for_geometry
from .planner import (
    DT,
    PARK_HORIZON_S,
    WARMUP_LANDINGS,
    boss_in_flight_hit_ticks,
    boss_volley_hit_ticks,
    fire_frame_for_travel_ticks,
)
from .stage_runtime import hazard_height, hazard_width
from .sim import (
    BOSS_DEFEAT_S,
    ENEMY_H,
    ENEMY_W,
    FINAL_RESERVE_HP,
    OPTION_DELAYS,
    OUTCOME_MINI_LEVEL_COMPLETE,
    PLAYER_H,
    PLAYER_MAX_Y,
    PLAYER_MIN_Y,
    PLAYER_SPEED,
    PLAYER_W,
    PLAYER_X,
    CapsuleView,
    EnemyView,
    PowerSlot,
    SCROLL_SPEED,
    GladiusInput,
    GladiusState,
)
from .stages import STAGE_BY_ID, VOLCANO, StageDefinition


_CLEARANCE = 0.5
_CAPSULE_INTERCEPT_X = PLAYER_X + 8.0
_BEAM_REACTION_X = PLAYER_X + 12.0
_ENEMY_REACTION_X = PLAYER_X + PLAYER_W + 18.0
_ENEMY_CLEARANCE = 1.0
_HAZARD_REACTION_X = PLAYER_X + PLAYER_W + 18.0
_HAZARD_CLEARANCE = 1.0
_STAGE_MOVE_REACTION_X = PLAYER_X + PLAYER_W + 6.0
_BOSS_VOLLEY_MIN_GAP_S = 43 * DT


class GladiusController:
    """Choose legal flight, power, and boss inputs from visible state only."""

    def __init__(
        self,
        seed: int,
        *,
        initial_elapsed_s: float = 0.0,
        stage: StageDefinition = VOLCANO,
    ) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"illegal seed: {seed!r}")
        if (
            isinstance(initial_elapsed_s, bool)
            or not isinstance(initial_elapsed_s, (int, float))
            or not math.isfinite(initial_elapsed_s)
            or not 0.0 <= initial_elapsed_s < 60.0
        ):
            raise ValueError(f"illegal initial_elapsed_s: {initial_elapsed_s!r}")
        self._rng = random.Random(seed)
        self._stage = stage
        self._directive_id: int | None = None
        self._power_target_index = 0
        self._fired_volley_latches: set[int] = set()
        self._last_warmup_fire_elapsed_s = -math.inf
        self._second_tracker = int(initial_elapsed_s)

    def decide(
        self,
        state: GladiusState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> GladiusInput:
        if not math.isfinite(dt) or abs(dt - DT) > 1e-9:
            raise ValueError(f"illegal dt: {dt!r}")
        self._track_level(state)
        self._accept_directive(state, directive)

        if directive is not None and directive.deadline - now > PARK_HORIZON_S:
            park_target = self._hazard_avoidance_target(state, dt)
            if park_target is None:
                park_target = self._corridor_center(state, dt)
            return GladiusInput(
                move_y=self._move_toward(
                    state,
                    park_target,
                    dt,
                )
            )

        effective_deadline = (
            directive.deadline
            if directive is not None
            and directive.outcome == OUTCOME_MINI_LEVEL_COMPLETE
            else now + max(0.0, 60.0 - state.elapsed_s)
        )
        if state.phase == "boss":
            return self._boss_input(state, effective_deadline, now, dt)
        if state.phase == "destruction":
            return GladiusInput()
        return self._flight_input(state, dt)

    def _track_level(self, state: GladiusState) -> None:
        if state.stage_id != self._stage.id:
            self._stage = STAGE_BY_ID[state.stage_id]
        second = int(state.elapsed_s)
        if second < self._second_tracker:
            self._power_target_index = 0
            self._fired_volley_latches.clear()
            self._last_warmup_fire_elapsed_s = -math.inf
        self._second_tracker = second
        self._sync_power_target(state)

    def _accept_directive(
        self, state: GladiusState, directive: Directive | None
    ) -> None:
        identifier = None if directive is None else directive.id
        if identifier == self._directive_id:
            return
        self._directive_id = identifier
        self._power_target_index = 0
        self._fired_volley_latches.clear()
        self._last_warmup_fire_elapsed_s = -math.inf
        self._sync_power_target(state)

    def _sync_power_target(self, state: GladiusState) -> None:
        while self._power_target_index < state.power_target_count:
            index = self._power_target_index
            target = state.power_target(index)
            option_target_count = 0
            prior_index = 0
            while prior_index <= index:
                if state.power_target(prior_index) == PowerSlot.OPTION:
                    option_target_count += 1
                prior_index += 1
            complete = (
                target == PowerSlot.SPEED
                and state.speed_level >= 1
                or target == PowerSlot.MISSILE
                and state.missile_active
                or target == PowerSlot.DOUBLE
                and state.double_active
                or target == PowerSlot.LASER
                and state.laser_active
                or target == PowerSlot.OPTION
                and state.option_count >= option_target_count
                or target == PowerSlot.SHIELD
                and state.shield_active
            )
            if not complete:
                break
            self._power_target_index += 1

    def _flight_input(self, state: GladiusState, dt: float) -> GladiusInput:
        target_y = self._flight_target_y(state, dt)
        select = False
        if self._power_target_index < state.power_target_count:
            select = state.meter_cursor == state.power_target(
                self._power_target_index
            )
        live_targets = bool(state.enemies) or self._has_destructible_hazard(state)
        return GladiusInput(
            move_y=self._move_toward(state, target_y, dt),
            fire=live_targets,
            missile=live_targets and state.missile_active,
            select=select,
        )

    def _flight_target_y(self, state: GladiusState, dt: float) -> float:
        volcano = self._stage.id == VOLCANO.id
        if volcano:
            hazard_target = self._hazard_avoidance_target(state, dt)
            if hazard_target is not None:
                return hazard_target

        capsule: CapsuleView | None = None
        capsule_distance = math.inf
        if state.capsules:
            index = 0
            while index < len(state.capsules):
                candidate = state.capsules[index]
                distance = abs(candidate.x - state.player_x)
                if (
                    distance < capsule_distance
                    or distance == capsule_distance
                    and capsule is not None
                    and candidate.id < capsule.id
                ):
                    capsule = candidate
                    capsule_distance = distance
                index += 1

        carrier: EnemyView | None = None
        carrier_distance = math.inf
        enemy: EnemyView | None = None
        enemy_distance = math.inf
        index = 0
        while index < len(state.enemies):
            candidate_enemy = state.enemies[index]
            distance = abs(candidate_enemy.x - state.player_x)
            if (
                distance < enemy_distance
                or distance == enemy_distance
                and enemy is not None
                and candidate_enemy.id < enemy.id
            ):
                enemy = candidate_enemy
                enemy_distance = distance
            if candidate_enemy.carrier and (
                distance < carrier_distance
                or distance == carrier_distance
                and carrier is not None
                and candidate_enemy.id < carrier.id
            ):
                carrier = candidate_enemy
                carrier_distance = distance
            index += 1

        if capsule is not None and capsule.x <= _CAPSULE_INTERCEPT_X:
            target = capsule.y - (PLAYER_H - 2.0) / 2.0
            if volcano:
                return self._clamp_to_corridor(state, target, dt)
            return self._safe_flight_target(state, target, dt)

        if volcano:
            avoidance_target = self._enemy_avoidance_target(state, dt)
            if avoidance_target is not None:
                return avoidance_target

        target_enemy = carrier if carrier is not None else enemy
        if target_enemy is not None:
            target = target_enemy.y + 2.0 - PLAYER_H / 2.0
            if volcano:
                return self._clamp_to_corridor(state, target, dt)
            return self._safe_flight_target(state, target, dt)

        if capsule is not None:
            target = capsule.y - (PLAYER_H - 2.0) / 2.0
            if volcano:
                return self._clamp_to_corridor(state, target, dt)
            return self._safe_flight_target(state, target, dt)

        centre = self._corridor_center(state, dt)
        ceiling_target = self._clamp_to_corridor(state, -math.inf, dt)
        floor_target = self._clamp_to_corridor(state, math.inf, dt)
        amplitude = min(
            5.0,
            max(0.0, (floor_target - ceiling_target) / 2.0 - 1.0),
        )
        jitter = (self._rng.random() - 0.5) * 0.12
        target = centre + amplitude * math.sin(state.elapsed_s * 0.7 + jitter)
        target = min(floor_target, max(ceiling_target, target))
        if volcano:
            return target
        return self._safe_flight_target(state, target, dt)

    def _safe_flight_target(
        self,
        state: GladiusState,
        target_y: float,
        dt: float,
    ) -> float:
        lo = self._clamp_to_corridor(state, -math.inf, dt)
        hi = self._clamp_to_corridor(state, math.inf, dt)
        target_y = min(hi, max(lo, target_y))
        candidate = float(math.ceil(lo))
        best = target_y
        best_target_distance = math.inf
        best_move_distance = math.inf
        threat_seen = False
        while candidate <= hi + 1e-9:
            clear = True
            index = 0
            while index < len(state.stage_hazards):
                hazard = state.stage_hazards[index]
                if (
                    hazard.hp != 0
                    and hazard.x <= _HAZARD_REACTION_X
                    and hazard.x + hazard_width(hazard.kind) >= PLAYER_X
                ):
                    threat_seen = True
                    if (
                        candidate
                        < hazard.y
                        + hazard_height(hazard.kind)
                        + _HAZARD_CLEARANCE
                        and candidate + PLAYER_H
                        > hazard.y - _HAZARD_CLEARANCE
                    ):
                        clear = False
                        break
                index += 1
            if clear:
                index = 0
                while index < len(state.enemies):
                    enemy = state.enemies[index]
                    if (
                        enemy.x + ENEMY_W >= PLAYER_X
                        and enemy.x <= _ENEMY_REACTION_X
                    ):
                        threat_seen = True
                        if (
                            candidate
                            < enemy.y + ENEMY_H + _ENEMY_CLEARANCE
                            and candidate + PLAYER_H
                            > enemy.y - _ENEMY_CLEARANCE
                        ):
                            clear = False
                            break
                    index += 1
            if clear:
                target_distance = abs(candidate - target_y)
                move_distance = abs(candidate - state.player_y)
                if (
                    target_distance < best_target_distance
                    or target_distance == best_target_distance
                    and move_distance < best_move_distance
                ):
                    best = candidate
                    best_target_distance = target_distance
                    best_move_distance = move_distance
            candidate += 1.0
        if not threat_seen:
            return target_y
        if math.isfinite(best_target_distance):
            return best
        return self._corridor_center(state, dt)

    def _has_destructible_hazard(self, state: GladiusState) -> bool:
        index = 0
        while index < len(state.stage_hazards):
            hazard = state.stage_hazards[index]
            if (
                hazard.hp > 0
                and hazard.x < 64.0
                and hazard.x + hazard_width(hazard.kind) > PLAYER_X
            ):
                return True
            index += 1
        return False

    def _hazard_avoidance_target(
        self, state: GladiusState, dt: float
    ) -> float | None:
        lo = self._clamp_to_corridor(state, -math.inf, dt)
        hi = self._clamp_to_corridor(state, math.inf, dt)
        candidate = float(math.ceil(lo))
        best = 0.0
        best_distance = math.inf
        threat_seen = False
        while candidate <= hi + 1e-9:
            clear = True
            index = 0
            while index < len(state.stage_hazards):
                hazard = state.stage_hazards[index]
                if (
                    hazard.hp != 0
                    and hazard.x <= _HAZARD_REACTION_X
                    and hazard.x + hazard_width(hazard.kind) >= PLAYER_X
                ):
                    threat_seen = True
                    if (
                        candidate
                        < hazard.y
                        + hazard_height(hazard.kind)
                        + _HAZARD_CLEARANCE
                        and candidate + PLAYER_H
                        > hazard.y - _HAZARD_CLEARANCE
                    ):
                        clear = False
                        break
                index += 1
            if clear:
                distance = abs(candidate - state.player_y)
                if distance < best_distance or (
                    distance == best_distance and candidate < best
                ):
                    best = candidate
                    best_distance = distance
            candidate += 1.0
        if not threat_seen:
            return None
        if math.isfinite(best_distance):
            return best
        return self._corridor_center(state, dt)

    def _enemy_avoidance_target(
        self, state: GladiusState, dt: float
    ) -> float | None:
        threat_top = math.inf
        threat_bottom = -math.inf
        index = 0
        while index < len(state.enemies):
            enemy = state.enemies[index]
            if (
                enemy.x + ENEMY_W >= PLAYER_X
                and enemy.x <= _ENEMY_REACTION_X
            ):
                threat_top = min(threat_top, enemy.y)
                threat_bottom = max(threat_bottom, enemy.y + ENEMY_H)
            index += 1
        if not math.isfinite(threat_top):
            return None

        above = self._clamp_to_corridor(
            state,
            threat_top - PLAYER_H - _ENEMY_CLEARANCE,
            dt,
        )
        below = self._clamp_to_corridor(
            state,
            threat_bottom + _ENEMY_CLEARANCE,
            dt,
        )
        above_clear = above + PLAYER_H <= threat_top - _ENEMY_CLEARANCE
        below_clear = below >= threat_bottom + _ENEMY_CLEARANCE
        if above_clear and below_clear:
            if abs(above - state.player_y) <= abs(below - state.player_y):
                return above
            return below
        if above_clear:
            return above
        if below_clear:
            return below
        if abs(above - state.player_y) >= abs(below - state.player_y):
            return above
        return below

    def _boss_input(
        self,
        state: GladiusState,
        deadline: float,
        now: float,
        dt: float,
    ) -> GladiusInput:
        farthest_travel_ticks = state.boss_farthest_source_travel_ticks
        target_y = self._boss_target_y(state, deadline, now, dt)
        move_y = self._move_toward(state, target_y, dt)
        final_reserve_hp = state.boss_final_volley_damage
        damage_before_reserve = state.barrier_hp + max(
            0, state.core_hp - final_reserve_hp
        )
        hp = state.barrier_hp + state.core_hp
        volley_hits = boss_volley_hit_ticks(state, move_y)
        in_flight_hits = boss_in_flight_hit_ticks(state)

        # DOUBLE and reconstructed in-flight shots also spend boss health.
        # Only use a warmup volley if the combined damage cannot finish it.
        if damage_before_reserve > 0 and hp > len(volley_hits) + len(in_flight_hits):
            minute_start = deadline - 60.0
            index = 0
            while index < len(WARMUP_LANDINGS):
                if index in self._fired_volley_latches:
                    index += 1
                    continue
                landing = WARMUP_LANDINGS[index]
                fire_frame = (
                    minute_start
                    + landing
                    - farthest_travel_ticks * DT
                )
                if now < fire_frame - 1e-9:
                    break
                if state.fire_cooldown_remaining > 0.0:
                    break
                if (
                    state.elapsed_s - self._last_warmup_fire_elapsed_s
                    < _BOSS_VOLLEY_MIN_GAP_S - 1e-9
                ):
                    break
                if not self._sources_aligned(state, move_y, dt):
                    break
                self._fired_volley_latches.add(index)
                self._last_warmup_fire_elapsed_s = state.elapsed_s
                return GladiusInput(move_y=move_y, fire=True)
            return GladiusInput(move_y=move_y)

        if in_flight_hits:
            return GladiusInput(move_y=move_y)

        final_index = len(WARMUP_LANDINGS)
        if final_index in self._fired_volley_latches:
            return GladiusInput(move_y=move_y)
        if not 0 < hp <= len(volley_hits) or state.option_count != 2:
            return GladiusInput(move_y=move_y)
        if state.fire_cooldown_remaining > 0.0 or not self._sources_aligned(
            state, move_y, dt
        ):
            return GladiusInput(move_y=move_y)

        target_impact = deadline - 5.0
        lethal_travel_ticks = volley_hits[hp - 1]
        if now + lethal_travel_ticks * DT < target_impact - 1e-9:
            return GladiusInput(move_y=move_y)
        # A dropped render frame can put wall time ahead of the fixed-step
        # simulation.  The fire tick spawns the volley after movement, so the
        # lethal shot needs one spawn tick plus its travel ticks before a
        # legal hit at the internal defeat edge.
        simulated_impact = state.elapsed_s + (lethal_travel_ticks + 1) * DT
        if simulated_impact < BOSS_DEFEAT_S - 1e-9:
            return GladiusInput(move_y=move_y)
        self._fired_volley_latches.add(final_index)
        return GladiusInput(move_y=move_y, fire=True)

    def _boss_target_y(
        self,
        state: GladiusState,
        deadline: float,
        now: float,
        dt: float,
    ) -> float:
        farthest_travel_ticks = state.boss_farthest_source_travel_ticks
        threat = None
        threat_distance = math.inf
        index = 0
        while index < len(state.hostile_beams):
            beam = state.hostile_beams[index]
            distance = beam.x - state.player_x
            vertically_near = (
                beam.y + 1.0 >= state.player_y - 3.0
                and beam.y <= state.player_y + PLAYER_H + 3.0
            )
            if (
                beam.x + 6.0 >= state.player_x
                and beam.x <= _BEAM_REACTION_X
                and vertically_near
                and distance < threat_distance
            ):
                threat = beam
                threat_distance = distance
            index += 1
        if threat is not None:
            if threat.y >= state.player_y + PLAYER_H / 2.0:
                dodge_y = threat.y - PLAYER_H - 1.0
            else:
                dodge_y = threat.y + 2.0
            return self._clamp_to_corridor(state, dodge_y, dt)

        minute_start = deadline - 60.0
        upcoming = math.inf
        index = 0
        while index < len(WARMUP_LANDINGS):
            if index not in self._fired_volley_latches:
                fire = (
                    minute_start
                    + WARMUP_LANDINGS[index]
                    - farthest_travel_ticks * DT
                )
                upcoming = min(upcoming, fire)
            index += 1
        if state.core_hp <= state.boss_final_volley_damage:
            upcoming = fire_frame_for_travel_ticks(
                deadline, farthest_travel_ticks
            )
        align_lead = (OPTION_DELAYS[-1] + 6) * DT
        if upcoming - now <= align_lead:
            return self._clamp_to_corridor(
                state,
                state.boss_y - PLAYER_H / 2.0,
                dt,
            )

        dodge_y = 19.0 if self._second_tracker % 2 == 0 else 25.0
        return self._clamp_to_corridor(state, dodge_y, dt)

    @staticmethod
    def _sources_aligned(
        state: GladiusState, move_y: float, dt: float
    ) -> bool:
        if state.option_count != 2:
            return False
        speed = PLAYER_SPEED * (1.0 + 0.2 * state.speed_level)
        player_y_after_tick = max(
            PLAYER_MIN_Y,
            min(PLAYER_MAX_Y, state.player_y + move_y * speed * dt),
        )
        spawn_s = state.elapsed_s + dt
        projectile_speed = state.boss_primary_projectile_speed
        player_source_y = player_y_after_tick + PLAYER_H / 2
        player_impact_y = boss_y_for_geometry(
            state.boss_hit_y,
            state.boss_patrol_amplitude,
            state.boss_patrol_period_s,
            state.boss_entry_s,
            spawn_s
            + (state.boss_hit_x - BOSS_SOURCE_X[0]) / projectile_speed,
        )
        if abs(player_source_y - player_impact_y) > state.boss_hit_height / 2.0:
            return False
        index = 0
        while index < len(state.options):
            option_source_y = state.option_y_after_tick(index) + 1.0
            option_impact_y = boss_y_for_geometry(
                state.boss_hit_y,
                state.boss_patrol_amplitude,
                state.boss_patrol_period_s,
                state.boss_entry_s,
                spawn_s
                + (
                    state.boss_hit_x - BOSS_SOURCE_X[index + 1]
                ) / projectile_speed,
            )
            if (
                abs(option_source_y - option_impact_y)
                > state.boss_hit_height / 2.0
            ):
                return False
            index += 1
        return True

    def _move_toward(
        self, state: GladiusState, target_y: float, dt: float
    ) -> float:
        if state.boss_active:
            collision_lo = PLAYER_MIN_Y
            collision_hi = PLAYER_MAX_Y
            target_lo = PLAYER_MIN_Y
            target_hi = PLAYER_MAX_Y
        else:
            scroll = state.scroll_x + SCROLL_SPEED * dt
            left = int(math.floor(state.player_x))
            right = int(math.ceil(state.player_x + PLAYER_W))
            ceiling = -math.inf
            floor = math.inf
            screen_x = left
            while screen_x < right:
                world_x = int(math.floor(scroll + screen_x))
                terrain_x = world_x % 256
                ceiling = max(ceiling, float(self._stage.terrain_top[terrain_x]))
                floor = min(floor, float(self._stage.terrain_bottom[terrain_x]))
                screen_x += 1
            collision_lo = max(PLAYER_MIN_Y, ceiling)
            collision_hi = min(PLAYER_MAX_Y, floor - PLAYER_H)
            target_lo = max(PLAYER_MIN_Y, ceiling + _CLEARANCE)
            target_hi = max(
                target_lo,
                min(PLAYER_MAX_Y, floor - PLAYER_H - _CLEARANCE),
            )
        target_y = min(target_hi, max(target_lo, target_y))
        move = min(0.75, max(-0.75, (target_y - state.player_y) / 4.0))
        speed_per_tick = (
            PLAYER_SPEED * (1.0 + 0.2 * state.speed_level) * dt
        )
        candidate = state.player_y + move * speed_per_tick
        if candidate < collision_lo:
            move = max(
                move,
                min(1.0, (collision_lo - state.player_y) / speed_per_tick),
            )
        elif candidate > collision_hi:
            move = min(
                move,
                max(-1.0, (collision_hi - state.player_y) / speed_per_tick),
            )
        move = min(1.0, max(-1.0, move))
        if (
            self._stage.id == VOLCANO.id
            or state.boss_active
            or self._stage_move_clear(state, move, dt)
        ):
            return move

        best_move = move
        best_distance = math.inf
        candidate_move = -1.0
        while candidate_move <= 1.0 + 1e-9:
            if self._stage_move_clear(state, candidate_move, dt):
                distance = abs(candidate_move - move)
                if distance < best_distance:
                    best_move = candidate_move
                    best_distance = distance
            candidate_move += 0.25
        return best_move

    def _stage_move_clear(
        self,
        state: GladiusState,
        move_y: float,
        dt: float,
    ) -> bool:
        speed = PLAYER_SPEED * (1.0 + 0.2 * state.speed_level)
        player_y = max(
            PLAYER_MIN_Y,
            min(PLAYER_MAX_Y, state.player_y + move_y * speed * dt),
        )
        scroll = state.scroll_x + SCROLL_SPEED * dt
        left = int(math.floor(state.player_x))
        right = int(math.ceil(state.player_x + PLAYER_W))
        screen_x = left
        while screen_x < right:
            terrain_x = int(math.floor(scroll + screen_x)) % 256
            if (
                player_y < float(self._stage.terrain_top[terrain_x])
                or player_y + PLAYER_H
                > float(self._stage.terrain_bottom[terrain_x])
            ):
                return False
            screen_x += 1

        index = 0
        while index < len(state.enemies):
            enemy = state.enemies[index]
            if (
                enemy.x - 1.0 < _STAGE_MOVE_REACTION_X
                and enemy.x + ENEMY_W > PLAYER_X
                and enemy.y - 1.0 < player_y + PLAYER_H
                and enemy.y + ENEMY_H + 1.0 > player_y
            ):
                return False
            index += 1

        index = 0
        while index < len(state.stage_hazards):
            hazard = state.stage_hazards[index]
            if (
                hazard.hp != 0
                and hazard.x - 1.0 < _STAGE_MOVE_REACTION_X
                and hazard.x + hazard_width(hazard.kind) > PLAYER_X
                and hazard.y - 1.0 < player_y + PLAYER_H
                and hazard.y + hazard_height(hazard.kind) + 1.0 > player_y
            ):
                return False
            index += 1
        return True

    def _corridor_center(self, state: GladiusState, dt: float) -> float:
        scroll = state.scroll_x + SCROLL_SPEED * dt
        left = int(math.floor(state.player_x))
        right = int(math.ceil(state.player_x + PLAYER_W))
        ceiling = -math.inf
        floor = math.inf
        screen_x = left
        while screen_x < right:
            world_x = int(math.floor(scroll + screen_x))
            terrain_x = world_x % 256
            ceiling = max(ceiling, float(self._stage.terrain_top[terrain_x]))
            floor = min(floor, float(self._stage.terrain_bottom[terrain_x]))
            screen_x += 1
        lo = max(PLAYER_MIN_Y, ceiling + _CLEARANCE)
        hi = min(PLAYER_MAX_Y, floor - PLAYER_H - _CLEARANCE)
        return (lo + max(lo, hi)) / 2.0

    def _clamp_to_corridor(
        self, state: GladiusState, target_y: float, dt: float
    ) -> float:
        if state.boss_active:
            return min(PLAYER_MAX_Y, max(PLAYER_MIN_Y, target_y))
        scroll = state.scroll_x + SCROLL_SPEED * dt
        left = int(math.floor(state.player_x))
        right = int(math.ceil(state.player_x + PLAYER_W))
        ceiling = -math.inf
        floor = math.inf
        screen_x = left
        while screen_x < right:
            world_x = int(math.floor(scroll + screen_x))
            terrain_x = world_x % 256
            ceiling = max(ceiling, float(self._stage.terrain_top[terrain_x]))
            floor = min(floor, float(self._stage.terrain_bottom[terrain_x]))
            screen_x += 1
        lo = max(PLAYER_MIN_Y, ceiling + _CLEARANCE)
        hi = max(lo, min(PLAYER_MAX_Y, floor - PLAYER_H - _CLEARANCE))
        return min(hi, max(lo, target_y))
