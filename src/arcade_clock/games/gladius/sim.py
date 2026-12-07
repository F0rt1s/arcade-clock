"""Deterministic, input-only simulation for a Gladius world."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
import math
import random
from typing import Literal

import numpy as np
import numpy.typing as npt

from .bosses import (
    BOSS_DEFEAT_S as _PROFILE_BOSS_DEFEAT_S,
    BOSS_SOURCE_X as _BOSS_SOURCE_X,
    BOSS_START_S as _PROFILE_BOSS_START_S,
    boss_attack_appear_s,
    boss_attack_cue_count,
    boss_attack_lane,
    boss_attack_lane_count,
    boss_barrier_hp_after_hits,
    boss_contains_y,
    boss_core_hp_after_hits,
    boss_final_source_active,
    boss_final_volley_damage,
    boss_reconstruction_impact_s,
    boss_reconstruction_volley_count,
    boss_source_crossing_s,
    boss_source_travel_ticks,
    boss_x_at as _profile_boss_x_at,
    boss_y_at as _profile_boss_y_at,
)
from .debris import StageSparkPool, StageSparkView
from .stage_runtime import StageHazardPool, StageHazardView
from .stages import (
    VOLCANO,
    PowerTarget,
    StageDefinition,
    StageId,
    stage_for_display,
)


DT = 1 / 30
PLAY_W = 64.0
PLAY_H = 49.0
PLAYER_X = 12.0
PLAYER_W = 7.0
PLAYER_H = 5.0
PLAYER_MIN_Y = 1.0
PLAYER_MAX_Y = 43.0
PLAYER_SPEED = 30.0
SCROLL_SPEED = 12.0
ENEMY_W = 4.0
ENEMY_H = 4.0
CAPSULE_SIZE = 2.0
SHOT_SPEED = 30.0
DOUBLE_SPEED_X = 24.0
DOUBLE_SPEED_Y = -18.0
LASER_SPEED = 90.0
SHOT_COOLDOWN_S = 0.50
MISSILE_SPEED_X = 18.0
MISSILE_SPEED_Y = 15.0
BOSS_START_S = _PROFILE_BOSS_START_S
BOSS_DEFEAT_S = _PROFILE_BOSS_DEFEAT_S
BOSS_X = VOLCANO.boss.hit_x - 2.0
BOSS_HIT_X = VOLCANO.boss.hit_x
BOSS_HIT_Y = VOLCANO.boss.hit_y
BOSS_HIT_H = VOLCANO.boss.hit_height
BOSS_PATROL_AMPLITUDE = VOLCANO.boss.patrol_amplitude
BOSS_PATROL_PERIOD_S = VOLCANO.boss.patrol_period_s
BARRIER_HP = VOLCANO.boss.barrier_hp
CORE_HP = VOLCANO.boss.core_hp
FINAL_RESERVE_HP = boss_final_volley_damage(VOLCANO.boss)
LEVEL_END_S = 60.0
DESTRUCTION_S = 5.0
OPTION_X = (6.0, 2.0)
OPTION_DELAYS = (6, 12)
MAX_PROJECTILES = 48
MAX_HOSTILE_BEAMS = 12
MAX_ENEMIES = 32
MAX_CAPSULES = 24
MAX_PARTICLES = 48
OUTCOME_MINI_LEVEL_COMPLETE = "mini_level_complete"
_TIMER_EPSILON = 1e-9
_DT_TOLERANCE_S = 1e-9
_EDGE_EPSILON_S = 1e-9
BOSS_ENTRY_S = VOLCANO.boss.entry_s
BOSS_SOURCE_TRAVEL_TICKS = tuple(
    boss_source_travel_ticks(VOLCANO.boss, source, LASER_SPEED, DT)
    for source in range(len(_BOSS_SOURCE_X))
)
BOSS_SOURCE_CROSSING_S = tuple(
    boss_source_crossing_s(VOLCANO.boss, source, LASER_SPEED)
    for source in range(len(_BOSS_SOURCE_X))
)
_PARTICLE_THRESHOLDS_S = (0.0, 1.0, 3.0, 4.0)
_PARTICLE_COLORS = (
    (255, 120, 24),
    (255, 184, 48),
    (224, 72, 24),
    (120, 184, 255),
)
_HOSTILE_BEAM_X = 50.0
_HOSTILE_BEAM_SPEED = -20.0
_HOSTILE_BEAM_W = 6.0
_HOSTILE_BEAM_H = 1.0
_COLD_CAPSULE_COLLECTION_LEAD_S = 5.0
_COLD_LOADOUT_FIRST_S = 5.0
_COLD_LOADOUT_READY_S = 28.0

Phase = Literal["launch", "stage", "boss", "destruction"]
ProjectileKind = Literal["shot", "double", "laser", "missile"]


def boss_y_at(elapsed_s: float) -> float:
    """Compatibility wrapper for the Volcano boss centre."""
    return _profile_boss_y_at(VOLCANO.boss, elapsed_s)


class PowerSlot(IntEnum):
    SPEED = 1
    MISSILE = 2
    DOUBLE = 3
    LASER = 4
    OPTION = 5
    SHIELD = 6


def _power_slot_for_target(target: PowerTarget) -> PowerSlot:
    if target == "speed":
        return PowerSlot.SPEED
    if target == "missile":
        return PowerSlot.MISSILE
    if target == "double":
        return PowerSlot.DOUBLE
    if target == "laser":
        return PowerSlot.LASER
    if target == "option":
        return PowerSlot.OPTION
    return PowerSlot.SHIELD


@dataclass(frozen=True)
class GladiusInput:
    move_y: float = 0.0
    fire: bool = False
    missile: bool = False
    select: bool = False


@dataclass(frozen=True)
class EnemyDestroyed:
    carrier: bool
    x: float
    y: float


@dataclass(frozen=True)
class CapsuleCollected:
    ordinal: int
    slot: PowerSlot


@dataclass(frozen=True)
class PowerActivated:
    slot: PowerSlot
    option_count: int


@dataclass(frozen=True)
class BarrierDestroyed:
    pass


@dataclass(frozen=True)
class BossDefeated:
    pass


@dataclass(frozen=True)
class MiniLevelComplete:
    completed_hour: int
    completed_minute: int
    next_hour: int
    next_minute: int


GladiusEvent = (
    EnemyDestroyed
    | CapsuleCollected
    | PowerActivated
    | BarrierDestroyed
    | BossDefeated
    | MiniLevelComplete
)
_NO_EVENTS: tuple[GladiusEvent, ...] = ()


@dataclass
class _Enemy:
    id: int
    carrier: bool
    x: float
    y: float
    hp: int
    appear_s: float | None = None
    entry_x: float = 0.0
    base_y: float = 0.0
    formation_index: int = 0
    formation_count: int = 1
    path: Literal["row", "sine", "vee"] = "row"


@dataclass
class _Capsule:
    id: int
    ordinal: int
    x: float
    y: float


@dataclass
class _Projectile:
    id: int
    kind: ProjectileKind
    source: int
    x: float
    y: float
    vx: float
    vy: float


@dataclass
class _HostileBeam:
    id: int
    volley: int
    appear_s: float
    x: float
    y: float
    vx: float
    color: tuple[int, int, int]


@dataclass
class _Option:
    index: int
    x: float
    y: float


@dataclass
class _Particle:
    index: int
    threshold_s: float
    offset_x: float
    offset_y: float
    origin_x: float
    origin_y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    x: float
    y: float


class EnemyView:
    __slots__ = ("_record",)

    def __init__(self, record: _Enemy) -> None:
        self._record = record

    @property
    def id(self) -> int:
        return self._record.id

    @property
    def carrier(self) -> bool:
        return self._record.carrier

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y

    @property
    def hp(self) -> int:
        return self._record.hp


class CapsuleView:
    __slots__ = ("_record",)

    def __init__(self, record: _Capsule) -> None:
        self._record = record

    @property
    def id(self) -> int:
        return self._record.id

    @property
    def ordinal(self) -> int:
        return self._record.ordinal

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y


class ProjectileView:
    __slots__ = ("_record",)

    def __init__(self, record: _Projectile) -> None:
        self._record = record

    @property
    def id(self) -> int:
        return self._record.id

    @property
    def kind(self) -> ProjectileKind:
        return self._record.kind

    @property
    def source(self) -> int:
        return self._record.source

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y

    @property
    def vx(self) -> float:
        return self._record.vx

    @property
    def vy(self) -> float:
        return self._record.vy


class HostileBeamView:
    __slots__ = ("_record",)

    def __init__(self, record: _HostileBeam) -> None:
        self._record = record

    @property
    def id(self) -> int:
        return self._record.id

    @property
    def volley(self) -> int:
        return self._record.volley

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y

    @property
    def vx(self) -> float:
        return self._record.vx

    @property
    def color(self) -> tuple[int, int, int]:
        return self._record.color


class OptionView:
    __slots__ = ("_record",)

    def __init__(self, record: _Option) -> None:
        self._record = record

    @property
    def index(self) -> int:
        return self._record.index

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y


class ParticleView:
    __slots__ = ("_record",)

    def __init__(self, record: _Particle) -> None:
        self._record = record

    @property
    def index(self) -> int:
        return self._record.index

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y

    @property
    def color(self) -> tuple[int, int, int]:
        return self._record.color


class GladiusState:
    """Cached read-only façade over a :class:`GladiusSim`."""

    __slots__ = ("_sim",)

    def __init__(self, sim: GladiusSim) -> None:
        self._sim = sim

    @property
    def display_hour(self) -> int:
        return self._sim._display_hour

    @property
    def display_minute(self) -> int:
        return self._sim._display_minute

    @property
    def stage_id(self) -> StageId:
        return self._sim._stage.id

    @property
    def elapsed_s(self) -> float:
        return self._sim._elapsed_s

    @property
    def phase(self) -> Phase:
        if self._sim._destruction_ticks_remaining is not None:
            return "destruction"
        if self._sim._boss_active:
            return "boss"
        if self._sim._elapsed_s < 8.0:
            return "launch"
        return "stage"

    @property
    def player_x(self) -> float:
        return PLAYER_X

    @property
    def player_y(self) -> float:
        return self._sim._player_y

    @property
    def meter_cursor(self) -> PowerSlot | None:
        return self._sim._meter_cursor

    @property
    def speed_level(self) -> int:
        return self._sim._speed_level

    @property
    def missile_active(self) -> bool:
        return self._sim._missile_active

    @property
    def double_active(self) -> bool:
        return self._sim._double_active

    @property
    def laser_active(self) -> bool:
        return self._sim._laser_active

    @property
    def option_count(self) -> int:
        return self._sim._option_count

    @property
    def shield_active(self) -> bool:
        return self._sim._shield_active

    @property
    def power_target_count(self) -> int:
        return len(self._sim._stage.power_plan.targets)

    def power_target(self, index: int) -> PowerSlot:
        if index < 0 or index >= self.power_target_count:
            raise IndexError(f"illegal power target index: {index}")
        return _power_slot_for_target(
            self._sim._stage.power_plan.targets[index]
        )

    @property
    def power_required_target_count(self) -> int:
        return self._sim._stage.power_plan.required_target_count

    def power_required_target(self, index: int) -> PowerSlot:
        if index < 0 or index >= self.power_required_target_count:
            raise IndexError(f"illegal required power target index: {index}")
        return self.power_target(index)

    @property
    def options(self) -> tuple[OptionView, ...]:
        return self._sim._visible_option_views

    @property
    def enemies(self) -> tuple[EnemyView, ...]:
        return self._sim._enemy_views

    @property
    def capsules(self) -> tuple[CapsuleView, ...]:
        return self._sim._capsule_views

    @property
    def projectiles(self) -> tuple[ProjectileView, ...]:
        return self._sim._projectile_views

    @property
    def hostile_beams(self) -> tuple[HostileBeamView, ...]:
        return self._sim._hostile_beam_views

    @property
    def player_beam_hits(self) -> int:
        return self._sim._player_beam_hits

    @property
    def particles(self) -> tuple[ParticleView, ...]:
        return self._sim._visible_particle_views

    @property
    def stage_sparks(self) -> tuple[StageSparkView, ...]:
        return self._sim._stage_sparks.views

    @property
    def stage_hazards(self) -> tuple[StageHazardView, ...]:
        return self._sim._stage_hazards.views

    @property
    def scroll_x(self) -> float:
        return self._sim._scroll_x

    @property
    def fire_cooldown_remaining(self) -> float:
        return self._sim._fire_cooldown

    @property
    def boss_active(self) -> bool:
        return self._sim._boss_active

    @property
    def boss_x(self) -> float:
        return _profile_boss_x_at(self._sim._stage.boss, self._sim._elapsed_s)

    @property
    def boss_y(self) -> float:
        return _profile_boss_y_at(self._sim._stage.boss, self._sim._elapsed_s)

    @property
    def boss_hit_x(self) -> float:
        return self._sim._stage.boss.hit_x

    @property
    def boss_hit_y(self) -> float:
        return self._sim._stage.boss.hit_y

    @property
    def boss_hit_height(self) -> float:
        return self._sim._stage.boss.hit_height

    @property
    def boss_patrol_amplitude(self) -> float:
        return self._sim._stage.boss.patrol_amplitude

    @property
    def boss_patrol_period_s(self) -> float:
        return self._sim._stage.boss.patrol_period_s

    @property
    def boss_entry_s(self) -> float:
        return self._sim._stage.boss.entry_s

    @property
    def boss_farthest_source_travel_ticks(self) -> int:
        return boss_source_travel_ticks(
            self._sim._stage.boss,
            len(_BOSS_SOURCE_X) - 1,
            self.boss_primary_projectile_speed,
            DT,
        )

    @property
    def boss_primary_projectile_speed(self) -> float:
        if self._sim._laser_active:
            return LASER_SPEED
        return SHOT_SPEED

    @property
    def boss_final_volley_damage(self) -> int:
        return boss_final_volley_damage(self._sim._stage.boss)

    @property
    def barrier_hp(self) -> int:
        return self._sim._barrier_hp

    @property
    def core_hp(self) -> int:
        return self._sim._core_hp

    @property
    def boss_hit_target(self) -> Literal["barrier", "core"] | None:
        return self._sim._boss_hit_target

    @property
    def boss_hit_flash_ticks(self) -> int:
        return self._sim._boss_hit_flash_ticks

    @property
    def destruction_elapsed_s(self) -> float:
        return self._sim._destruction_elapsed_s

    @property
    def destruction_progress(self) -> float:
        return min(1.0, self.destruction_elapsed_s / DESTRUCTION_S)

    @property
    def path_history(self) -> npt.NDArray[np.float32]:
        return self._sim._path_history_readonly

    def option_y_after_tick(self, index: int) -> float:
        """Return the delayed path sample the next fixed tick will expose."""
        if index < 0 or index >= len(OPTION_DELAYS):
            raise IndexError(f"illegal Option index: {index}")
        next_path_index = (self._sim._path_index + 1) % len(
            self._sim._path_history
        )
        sample = (next_path_index - OPTION_DELAYS[index]) % len(
            self._sim._path_history
        )
        return float(self._sim._path_history[sample, 1])


class GladiusSim:
    def __init__(
        self,
        seed: int,
        *,
        display_hour: int,
        display_minute: int,
        elapsed_s: float = 0.0,
        stage: StageDefinition = VOLCANO,
    ) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"illegal seed: {seed!r}")
        if not 0 <= display_hour < 24:
            raise ValueError(f"illegal display_hour: {display_hour!r}")
        if not 0 <= display_minute < 60:
            raise ValueError(f"illegal display_minute: {display_minute!r}")
        if not isinstance(elapsed_s, (int, float)) or isinstance(elapsed_s, bool):
            raise ValueError(f"illegal elapsed_s: {elapsed_s!r}")
        if not 0.0 <= elapsed_s < LEVEL_END_S:
            raise ValueError(f"illegal elapsed_s: {elapsed_s!r}")
        self._seed = seed
        self._display_hour = display_hour
        self._display_minute = display_minute
        self._stage = stage
        self._elapsed_s = float(elapsed_s)
        self._player_y = 22.0
        self._scroll_x = SCROLL_SPEED * min(
            float(elapsed_s), BOSS_START_S + self._stage.boss.entry_s
        )
        self._meter_cursor: PowerSlot | None = None
        self._speed_level = 0
        self._missile_active = False
        self._double_active = False
        self._laser_active = False
        self._option_count = 0
        self._shield_active = False
        self._fire_cooldown = 0.0
        self._barrier_hp = self._stage.boss.barrier_hp
        self._core_hp = self._stage.boss.core_hp
        self._boss_hit_target: Literal["barrier", "core"] | None = None
        self._boss_hit_flash_ticks = 0
        self._boss_active = self._elapsed_s >= BOSS_START_S
        self._destruction_elapsed_s = 0.0
        self._destruction_ticks_remaining: int | None = None
        self._completion_overshoot_s = 0.0
        self._event_scratch: list[GladiusEvent] = []
        self._stage_sparks = StageSparkPool(seed, stage=stage)
        self._stage_hazards = StageHazardPool(stage, seed)
        self._stage_hazards.reconstruct(self._elapsed_s)
        self._enemies: list[_Enemy] = []
        self._enemy_views: tuple[EnemyView, ...] = ()
        self._capsules: list[_Capsule] = []
        self._capsule_views: tuple[CapsuleView, ...] = ()
        self._projectiles: list[_Projectile] = []
        self._projectile_views: tuple[ProjectileView, ...] = ()
        self._hostile_beams: list[_HostileBeam] = []
        self._hostile_beam_views: tuple[HostileBeamView, ...] = ()
        self._next_hostile_beam_id = 0
        self._next_hostile_beam_volley = 0
        self._player_beam_hits = 0
        self._hostile_beam_phase = seed % 3 - 1
        self._options = [
            _Option(index=i + 1, x=x, y=self._player_y)
            for i, x in enumerate(OPTION_X)
        ]
        self._option_views = tuple(OptionView(option) for option in self._options)
        self._visible_option_views: tuple[OptionView, ...] = ()
        self._next_enemy_id = 0
        self._next_formation_index = 0
        self._next_carrier_index = 0
        self._spawn_due_enemies()
        self._advance_enemies()
        self._next_capsule_id = 0
        self._next_capsule_ordinal = 1
        self._next_projectile_id = 0
        effect_rng = random.Random(seed ^ 0x47_4C_41_44_49_55_53)
        self._particles = [
            self._new_particle(index, effect_rng)
            for index in range(MAX_PARTICLES)
        ]
        self._particle_views = tuple(
            ParticleView(particle) for particle in self._particles
        )
        self._particle_view_buckets = (
            (),
            self._particle_views[:12],
            self._particle_views[:24],
            self._particle_views[:36],
            self._particle_views,
        )
        self._visible_particle_views: tuple[ParticleView, ...] = (
            self._particle_view_buckets[0]
        )
        if self._boss_active:
            self._clear_stage_entities()
        self._reconstruct_boss_loadout()
        self._reconstruct_boss_timeline()
        self._spawn_due_hostile_beams()
        self._advance_hostile_beams()
        self._path_history = np.empty((64, 2), dtype=np.float32)
        self._path_history[:, 0] = PLAYER_X
        self._path_history[:, 1] = self._player_y
        self._path_index = 0
        path_view = self._path_history.view()
        path_view.flags.writeable = False
        self._path_history_readonly = path_view
        self._state = GladiusState(self)

    @property
    def state(self) -> GladiusState:
        return self._state

    def tick(
        self, inputs: Sequence[GladiusInput], dt: float
    ) -> tuple[GladiusEvent, ...]:
        inp = self._validated(inputs, dt)
        dt = DT  # canonical fixed-grid step after tolerance-only validation
        if self._boss_hit_flash_ticks > 0:
            self._boss_hit_flash_ticks -= 1
            if self._boss_hit_flash_ticks == 0:
                self._boss_hit_target = None
        if self._destruction_ticks_remaining is not None:
            return self._tick_destruction(dt)
        entering_boss = not self._boss_active and (
            self._elapsed_s + dt + _EDGE_EPSILON_S >= BOSS_START_S
        )
        self._elapsed_s += dt
        if self._elapsed_s + _EDGE_EPSILON_S >= BOSS_START_S:
            self._boss_active = True
        if entering_boss:
            self._clear_stage_entities()
        if self._boss_active:
            self._scroll_x = SCROLL_SPEED * min(
                self._elapsed_s, BOSS_START_S + self._stage.boss.entry_s
            )
        else:
            self._scroll_x += SCROLL_SPEED * dt
            self._stage_hazards.advance(self._elapsed_s, dt)
        self._move_player(inp, dt)
        if not self._boss_active:
            self._spawn_due_enemies()
            self._advance_enemies()
            self._advance_capsules(dt)
            self._stage_sparks.advance(scroll_x=self._scroll_x, dt=dt)
        self._advance_projectiles(dt)
        self._spawn_due_hostile_beams()
        self._advance_hostile_beams()
        self._fire_cooldown = max(0.0, self._fire_cooldown - dt)
        if self._fire_cooldown <= _TIMER_EPSILON:
            self._fire_cooldown = 0.0
        self._record_path()
        events = self._event_scratch
        events.clear()
        self._resolve_boss_hits(events)
        self._resolve_stage_hazard_hits()
        self._resolve_enemy_hits(events)
        self._collect_capsules(events)
        self._resolve_player_beam_hits()
        if inp.select and self._meter_cursor is not None:
            events.append(self._activate_power(self._meter_cursor))
            self._meter_cursor = None
        if not entering_boss:
            self._fire(inp)
        if events:
            return tuple(events)
        return _NO_EVENTS

    def _tick_destruction(self, dt: float) -> tuple[GladiusEvent, ...]:
        self._elapsed_s = min(LEVEL_END_S, self._elapsed_s + dt)
        self._destruction_elapsed_s = min(
            DESTRUCTION_S, self._destruction_elapsed_s + dt
        )
        self._update_particles()
        assert self._destruction_ticks_remaining is not None
        self._destruction_ticks_remaining -= 1
        if self._destruction_ticks_remaining > 0:
            return _NO_EVENTS

        completed_hour = self._display_hour
        completed_minute = self._display_minute
        total_minutes = (completed_hour * 60 + completed_minute + 1) % (24 * 60)
        next_hour, next_minute = divmod(total_minutes, 60)
        overshoot_s = self._completion_overshoot_s
        self._reset_level(
            display_hour=next_hour,
            display_minute=next_minute,
            elapsed_s=overshoot_s,
        )
        return (
            MiniLevelComplete(
                completed_hour,
                completed_minute,
                next_hour,
                next_minute,
            ),
        )

    def _begin_destruction(self) -> None:
        self._destruction_elapsed_s = 0.0
        self._destruction_ticks_remaining = round(DESTRUCTION_S / DT)
        seconds_to_boundary = max(0.0, LEVEL_END_S - self._elapsed_s)
        self._completion_overshoot_s = min(
            DT,
            max(
                0.0,
                self._destruction_ticks_remaining * DT - seconds_to_boundary,
            ),
        )
        self._projectiles.clear()
        self._refresh_projectile_views()
        self._hostile_beams.clear()
        self._refresh_hostile_beam_views()
        self._update_particles()

    def _reset_level(
        self, *, display_hour: int, display_minute: int, elapsed_s: float
    ) -> None:
        self._display_hour = display_hour
        self._display_minute = display_minute
        self._stage = stage_for_display(self._display_hour, self._display_minute)
        self._retarget_particles()
        self._stage_sparks._set_stage(self._stage)
        self._stage_hazards.reset(self._stage)
        self._elapsed_s = elapsed_s
        self._player_y = 22.0
        self._scroll_x = SCROLL_SPEED * elapsed_s
        self._meter_cursor = None
        self._speed_level = 0
        self._missile_active = False
        self._double_active = False
        self._laser_active = False
        self._option_count = 0
        self._visible_option_views = ()
        self._shield_active = False
        self._fire_cooldown = 0.0
        self._barrier_hp = self._stage.boss.barrier_hp
        self._core_hp = self._stage.boss.core_hp
        self._boss_hit_target = None
        self._boss_hit_flash_ticks = 0
        self._boss_active = False
        self._destruction_elapsed_s = 0.0
        self._destruction_ticks_remaining = None
        self._completion_overshoot_s = 0.0
        self._visible_particle_views = self._particle_view_buckets[0]
        self._stage_sparks.clear()
        self._enemies.clear()
        self._refresh_enemy_views()
        self._capsules.clear()
        self._refresh_capsule_views()
        self._projectiles.clear()
        self._refresh_projectile_views()
        self._hostile_beams.clear()
        self._refresh_hostile_beam_views()
        self._next_enemy_id = 0
        self._next_formation_index = 0
        self._next_carrier_index = 0
        self._next_capsule_id = 0
        self._next_capsule_ordinal = 1
        self._next_projectile_id = 0
        self._next_hostile_beam_id = 0
        self._next_hostile_beam_volley = 0
        self._player_beam_hits = 0
        self._path_history[:, 0] = PLAYER_X
        self._path_history[:, 1] = self._player_y
        self._path_index = 0
        for option in self._options:
            option.y = self._player_y

    def _new_particle(self, index: int, rng: random.Random) -> _Particle:
        threshold_s = _PARTICLE_THRESHOLDS_S[index // 12]
        offset_x = rng.uniform(0.0, 18.0)
        offset_y = rng.uniform(-8.0, 8.0)
        origin_x = self._stage.boss.hit_x - 2.0 + offset_x
        origin_y = (
            _profile_boss_y_at(self._stage.boss, BOSS_DEFEAT_S) + offset_y
        )
        return _Particle(
            index=index,
            threshold_s=threshold_s,
            offset_x=offset_x,
            offset_y=offset_y,
            origin_x=origin_x,
            origin_y=origin_y,
            vx=rng.uniform(-8.0, 8.0),
            vy=rng.uniform(-10.0, 5.0),
            color=_PARTICLE_COLORS[index % len(_PARTICLE_COLORS)],
            x=origin_x,
            y=origin_y,
        )

    def _retarget_particles(self) -> None:
        origin_x = self._stage.boss.hit_x - 2.0
        origin_y = _profile_boss_y_at(self._stage.boss, BOSS_DEFEAT_S)
        index = 0
        while index < len(self._particles):
            particle = self._particles[index]
            particle.origin_x = origin_x + particle.offset_x
            particle.origin_y = origin_y + particle.offset_y
            particle.x = particle.origin_x
            particle.y = particle.origin_y
            index += 1

    def _update_particles(self) -> None:
        active_count = 0
        index = 0
        while index < len(self._particles):
            particle = self._particles[index]
            if (
                self._destruction_elapsed_s + _EDGE_EPSILON_S
                < particle.threshold_s
            ):
                break
            age_s = max(
                0.0, self._destruction_elapsed_s - particle.threshold_s
            )
            particle.x = particle.origin_x + particle.vx * age_s
            particle.y = (
                particle.origin_y
                + particle.vy * age_s
                + 2.0 * age_s * age_s
            )
            active_count += 1
            index += 1
        self._visible_particle_views = self._particle_view_buckets[active_count // 12]

    def _reconstruct_boss_timeline(self) -> None:
        profile = self._stage.boss
        if self._elapsed_s < BOSS_START_S:
            return
        if self._elapsed_s >= BOSS_DEFEAT_S:
            self._barrier_hp = 0
            self._core_hp = 0
            self._destruction_elapsed_s = self._elapsed_s - BOSS_DEFEAT_S
            seconds_to_boundary = LEVEL_END_S - self._elapsed_s
            ticks_to_event = math.ceil(seconds_to_boundary / DT) + 1
            self._destruction_ticks_remaining = ticks_to_event
            self._completion_overshoot_s = min(
                DT,
                max(0.0, ticks_to_event * DT - seconds_to_boundary),
            )
            self._update_particles()
            return

        historical_hits = 0
        primary_kind: ProjectileKind = (
            "laser" if self._laser_active else "shot"
        )
        primary_speed = LASER_SPEED if self._laser_active else SHOT_SPEED
        farthest_travel_s = boss_source_travel_ticks(
            profile,
            len(_BOSS_SOURCE_X) - 1,
            primary_speed,
            DT,
        ) * DT
        volley_count = boss_reconstruction_volley_count(profile)
        for volley in range(volley_count):
            farthest_impact_s = boss_reconstruction_impact_s(profile, volley)
            spawn_s = farthest_impact_s - farthest_travel_s
            for source, source_x in enumerate(_BOSS_SOURCE_X):
                if (
                    volley == volley_count - 1
                    and not boss_final_source_active(profile, source)
                ):
                    continue
                travel_s = boss_source_travel_ticks(
                    profile, source, primary_speed, DT
                ) * DT
                impact_s = spawn_s + travel_s
                crossing_s = spawn_s + boss_source_crossing_s(
                    profile, source, primary_speed
                )
                if impact_s <= self._elapsed_s + _EDGE_EPSILON_S:
                    historical_hits += 1
                elif spawn_s <= self._elapsed_s + _EDGE_EPSILON_S:
                    elapsed_since_spawn = max(0.0, self._elapsed_s - spawn_s)
                    completed_ticks = math.floor(
                        (elapsed_since_spawn + _EDGE_EPSILON_S) / DT
                    )
                    age_s = completed_ticks * DT
                    self._spawn_projectile(
                        primary_kind,
                        source,
                        source_x + primary_speed * age_s,
                        _profile_boss_y_at(profile, crossing_s),
                        primary_speed,
                        0.0,
                    )
        self._barrier_hp = boss_barrier_hp_after_hits(profile, historical_hits)
        self._core_hp = boss_core_hp_after_hits(profile, historical_hits)

    def _reconstruct_boss_loadout(self) -> None:
        # Constructor-only seam: approximate the capsules a continuous run
        # would already have collected.  A carrier needs about five seconds
        # to enter, be shot, and return its capsule to the player.  Targets
        # consume their real meter distance, so early starts remain lightly
        # equipped while later starts inherit plausible progress.  Active
        # play never calls this path and must still earn every activation.
        if self._elapsed_s <= 0.0:
            return
        targets = self._stage.power_plan.targets
        required_target_count = self._stage.power_plan.required_target_count
        if self._elapsed_s >= BOSS_START_S - 1.0:
            target_count = required_target_count
            capsule_budget = sum(
                int(_power_slot_for_target(target))
                for target in targets[:required_target_count]
            )
        else:
            target_count = required_target_count
            capsule_budget = 0
            cue_index = 0
            while cue_index < len(self._stage.carriers):
                if (
                    self._stage.carriers[cue_index].appear_s
                    + _COLD_CAPSULE_COLLECTION_LEAD_S
                    > self._elapsed_s + _EDGE_EPSILON_S
                ):
                    break
                capsule_budget += 1
                cue_index += 1
            required_capsules = sum(
                int(_power_slot_for_target(target))
                for target in targets[:required_target_count]
            )
            catchup_fraction = min(
                1.0,
                max(
                    0.0,
                    (self._elapsed_s - _COLD_LOADOUT_FIRST_S)
                    / (_COLD_LOADOUT_READY_S - _COLD_LOADOUT_FIRST_S),
                ),
            )
            capsule_budget = max(
                capsule_budget,
                math.floor(required_capsules * catchup_fraction),
            )

        target_index = 0
        while target_index < target_count:
            slot = _power_slot_for_target(targets[target_index])
            cost = int(slot)
            if capsule_budget < cost:
                break
            capsule_budget -= cost
            self._activate_power(slot)
            target_index += 1

        self._meter_cursor = (
            None
            if capsule_budget == 0
            else PowerSlot((capsule_budget - 1) % len(PowerSlot) + 1)
        )

    def _validated(self, inputs: Sequence[GladiusInput], dt: float) -> GladiusInput:
        if len(inputs) != 1:
            raise ValueError(f"expected 1 input, got {len(inputs)}")
        inp = inputs[0]
        if not isinstance(inp, GladiusInput):
            raise ValueError(f"illegal input: {inp!r}")
        move_y = inp.move_y
        if (
            isinstance(move_y, bool)
            or not isinstance(move_y, (int, float))
            or not -1.0 <= move_y <= 1.0
        ):
            raise ValueError(f"illegal move_y: {move_y!r}")
        if not isinstance(inp.fire, bool):
            raise ValueError(f"illegal fire flag: {inp.fire!r}")
        if not isinstance(inp.missile, bool):
            raise ValueError(f"illegal missile flag: {inp.missile!r}")
        if not isinstance(inp.select, bool):
            raise ValueError(f"illegal select flag: {inp.select!r}")
        if (
            isinstance(dt, bool)
            or not isinstance(dt, (int, float))
            or not math.isfinite(dt)
            or abs(float(dt) - DT) > _DT_TOLERANCE_S
        ):
            raise ValueError(f"illegal dt: {dt!r}")
        return inp

    def _move_player(self, inp: GladiusInput, dt: float) -> None:
        speed = PLAYER_SPEED * (1.0 + 0.2 * self._speed_level)
        target = max(
            PLAYER_MIN_Y,
            min(PLAYER_MAX_Y, self._player_y + inp.move_y * speed * dt),
        )
        if self._terrain_clear(target):
            self._player_y = target

    def _terrain_clear(self, y: float) -> bool:
        if self._boss_active:
            return True
        left = int(math.floor(PLAYER_X))
        right = int(math.ceil(PLAYER_X + PLAYER_W))
        screen_x = left
        while screen_x < right:
            world_x = int(math.floor(self._scroll_x + screen_x))
            terrain_x = world_x % 256
            if (
                y < int(self._stage.terrain_top[terrain_x])
                or y + PLAYER_H > int(self._stage.terrain_bottom[terrain_x])
            ):
                return False
            screen_x += 1
        return not self._stage_hazards.collides(
            PLAYER_X, y, PLAYER_W, PLAYER_H
        )

    def _clear_stage_entities(self) -> None:
        self._stage_sparks.clear()
        self._stage_hazards.reset()
        self._enemies.clear()
        self._refresh_enemy_views()
        self._capsules.clear()
        self._refresh_capsule_views()
        self._projectiles.clear()
        self._refresh_projectile_views()

    def _resolve_stage_hazard_hits(self) -> None:
        if self._boss_active or not self._projectiles:
            return
        index = len(self._projectiles) - 1
        changed = False
        while index >= 0:
            projectile = self._projectiles[index]
            width = 5.0 if projectile.kind == "laser" else 3.0
            height = 2.0 if projectile.kind == "missile" else 1.0
            if self._stage_hazards.projectile_hit(
                projectile.x,
                projectile.y,
                width,
                height,
            ):
                del self._projectiles[index]
                changed = True
            index -= 1
        if changed:
            self._refresh_projectile_views()

    def _record_path(self) -> None:
        self._path_index = (self._path_index + 1) % len(self._path_history)
        self._path_history[self._path_index, 0] = PLAYER_X
        self._path_history[self._path_index, 1] = self._player_y
        first_sample = (self._path_index - OPTION_DELAYS[0]) % len(
            self._path_history
        )
        second_sample = (self._path_index - OPTION_DELAYS[1]) % len(
            self._path_history
        )
        self._options[0].y = float(self._path_history[first_sample, 1])
        self._options[1].y = float(self._path_history[second_sample, 1])

    def _collect_capsules(self, events: list[GladiusEvent]) -> None:
        index = 0
        changed = False
        while index < len(self._capsules):
            capsule = self._capsules[index]
            if (
                PLAYER_X <= capsule.x + CAPSULE_SIZE
                and PLAYER_X + PLAYER_W >= capsule.x
                and self._player_y <= capsule.y + CAPSULE_SIZE
                and self._player_y + PLAYER_H >= capsule.y
            ):
                value = (
                    1
                    if self._meter_cursor is None
                    else int(self._meter_cursor) % 6 + 1
                )
                self._meter_cursor = PowerSlot(value)
                events.append(CapsuleCollected(capsule.ordinal, self._meter_cursor))
                del self._capsules[index]
                changed = True
                continue
            index += 1
        if changed:
            self._refresh_capsule_views()

    def _activate_power(self, slot: PowerSlot) -> PowerActivated:
        if slot == PowerSlot.SPEED:
            self._speed_level = min(5, self._speed_level + 1)
        elif slot == PowerSlot.MISSILE:
            self._missile_active = True
        elif slot == PowerSlot.DOUBLE:
            self._double_active = True
            self._laser_active = False
        elif slot == PowerSlot.LASER:
            self._laser_active = True
            self._double_active = False
        elif slot == PowerSlot.OPTION:
            self._option_count = min(2, self._option_count + 1)
            self._visible_option_views = self._option_views[: self._option_count]
        else:
            self._shield_active = True
        return PowerActivated(slot, self._option_count)

    def _refresh_capsule_views(self) -> None:
        self._capsule_views = tuple(CapsuleView(capsule) for capsule in self._capsules)

    def _refresh_enemy_views(self) -> None:
        self._enemy_views = tuple(EnemyView(enemy) for enemy in self._enemies)

    def _spawn_enemy(
        self,
        *,
        x: float,
        y: float,
        carrier: bool,
        hp: int = 1,
        appear_s: float | None = None,
        formation_index: int = 0,
        formation_count: int = 1,
        path: Literal["row", "sine", "vee"] = "row",
    ) -> None:
        if len(self._enemies) >= MAX_ENEMIES:
            return
        enemy = _Enemy(
            id=self._next_enemy_id,
            carrier=carrier,
            x=x,
            y=y,
            hp=hp,
            appear_s=appear_s,
            entry_x=x,
            base_y=y,
            formation_index=formation_index,
            formation_count=formation_count,
            path=path,
        )
        self._next_enemy_id += 1
        self._enemies.append(enemy)
        self._refresh_enemy_views()

    def _spawn_due_enemies(self) -> None:
        while True:
            formation_due = (
                self._next_formation_index < len(self._stage.formations)
                and self._stage.formations[self._next_formation_index].appear_s
                <= self._elapsed_s + _EDGE_EPSILON_S
            )
            carrier_due = (
                self._next_carrier_index < len(self._stage.carriers)
                and self._stage.carriers[self._next_carrier_index].appear_s
                <= self._elapsed_s + _EDGE_EPSILON_S
            )
            if not formation_due and not carrier_due:
                return
            if carrier_due and (
                not formation_due
                or self._stage.carriers[self._next_carrier_index].appear_s
                <= self._stage.formations[self._next_formation_index].appear_s
            ):
                carrier_cue = self._stage.carriers[self._next_carrier_index]
                self._next_carrier_index += 1
                age = max(0.0, self._elapsed_s - carrier_cue.appear_s)
                if 66.0 - 16.0 * age < -6.0:
                    continue
                self._spawn_enemy(
                    x=66.0,
                    y=float(carrier_cue.y),
                    carrier=True,
                    appear_s=carrier_cue.appear_s,
                )
                continue
            formation_cue = self._stage.formations[self._next_formation_index]
            self._next_formation_index += 1
            age = max(0.0, self._elapsed_s - formation_cue.appear_s)
            for formation_index in range(formation_cue.count):
                entry_x = 66.0 + formation_index * formation_cue.spacing
                if entry_x - 16.0 * age < -6.0:
                    continue
                self._spawn_enemy(
                    x=entry_x,
                    y=float(formation_cue.y),
                    carrier=False,
                    appear_s=formation_cue.appear_s,
                    formation_index=formation_index,
                    formation_count=formation_cue.count,
                    path=formation_cue.path,
                )

    def _advance_enemies(self) -> None:
        changed = False
        index = len(self._enemies) - 1
        while index >= 0:
            enemy = self._enemies[index]
            if enemy.appear_s is not None:
                age = max(0.0, self._elapsed_s - enemy.appear_s)
                enemy.x = enemy.entry_x - 16.0 * age
                if enemy.path == "sine":
                    enemy.y = enemy.base_y + 4.0 * math.sin(
                        age * 2.5 + enemy.formation_index * 0.6
                    )
                elif enemy.path == "vee":
                    middle = (enemy.formation_count - 1) / 2.0
                    enemy.y = (
                        enemy.base_y
                        + abs(enemy.formation_index - middle) * 2.0
                        + 2.0 * math.sin(age * 1.5)
                    )
            if enemy.x < -6.0:
                del self._enemies[index]
                changed = True
            index -= 1
        if changed:
            self._refresh_enemy_views()

    def _advance_capsules(self, dt: float) -> None:
        if not self._capsules:
            return
        index = 0
        while index < len(self._capsules):
            capsule = self._capsules[index]
            capsule.x -= 8.0 * dt
            index += 1
        index = len(self._capsules) - 1
        changed = False
        while index >= 0:
            if self._capsules[index].x < -CAPSULE_SIZE:
                del self._capsules[index]
                changed = True
            index -= 1
        if changed:
            self._refresh_capsule_views()

    def _advance_projectiles(self, dt: float) -> None:
        if not self._projectiles:
            return
        index = len(self._projectiles) - 1
        changed = False
        while index >= 0:
            projectile = self._projectiles[index]
            projectile.x += projectile.vx * dt
            projectile.y += projectile.vy * dt
            if projectile.kind == "missile" and not self._boss_active:
                world_x = int(math.floor(self._scroll_x + projectile.x)) % 256
                floor = float(self._stage.terrain_bottom[world_x])
                if projectile.y + 1.0 >= floor:
                    projectile.y = floor - 1.0
                    projectile.vy = 0.0
            if not (
                -2.0 <= projectile.x <= PLAY_W + 4.0
                and -2.0 <= projectile.y <= PLAY_H + 2.0
            ):
                del self._projectiles[index]
                changed = True
            index -= 1
        if changed:
            self._refresh_projectile_views()

    def _spawn_due_hostile_beams(self) -> None:
        if not self._boss_active or self._destruction_ticks_remaining is not None:
            return
        profile = self._stage.boss
        while self._next_hostile_beam_volley < boss_attack_cue_count(profile):
            volley = self._next_hostile_beam_volley
            appear_s = boss_attack_appear_s(profile, volley)
            if appear_s > self._elapsed_s + _EDGE_EPSILON_S:
                break
            self._next_hostile_beam_volley += 1
            age_s = max(0.0, self._elapsed_s - appear_s)
            x = _HOSTILE_BEAM_X + _HOSTILE_BEAM_SPEED * age_s
            if x + _HOSTILE_BEAM_W < 0.0:
                continue
            phase = float(self._hostile_beam_phase)
            lane = 0
            while lane < boss_attack_lane_count(profile, volley):
                self._spawn_hostile_beam(
                    volley,
                    appear_s,
                    x,
                    boss_attack_lane(profile, volley, lane) + phase,
                    self._stage.render_theme.beam_rgb,
                )
                lane += 1

    def _spawn_hostile_beam(
        self,
        volley: int,
        appear_s: float,
        x: float,
        y: float,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        if len(self._hostile_beams) >= MAX_HOSTILE_BEAMS:
            return
        beam = _HostileBeam(
            id=self._next_hostile_beam_id,
            volley=volley,
            appear_s=appear_s,
            x=x,
            y=y,
            vx=_HOSTILE_BEAM_SPEED,
            color=(
                self._stage.render_theme.beam_rgb if color is None else color
            ),
        )
        self._next_hostile_beam_id += 1
        self._hostile_beams.append(beam)
        self._refresh_hostile_beam_views()

    def _advance_hostile_beams(self) -> None:
        index = len(self._hostile_beams) - 1
        changed = False
        while index >= 0:
            beam = self._hostile_beams[index]
            age_s = max(0.0, self._elapsed_s - beam.appear_s)
            beam.x = _HOSTILE_BEAM_X + beam.vx * age_s
            if beam.x + _HOSTILE_BEAM_W < 0.0:
                del self._hostile_beams[index]
                changed = True
            index -= 1
        if changed:
            self._refresh_hostile_beam_views()

    def _resolve_player_beam_hits(self) -> None:
        index = len(self._hostile_beams) - 1
        changed = False
        while index >= 0:
            beam = self._hostile_beams[index]
            if (
                beam.x <= PLAYER_X + PLAYER_W
                and beam.x + _HOSTILE_BEAM_W >= PLAYER_X
                and beam.y <= self._player_y + PLAYER_H
                and beam.y + _HOSTILE_BEAM_H >= self._player_y
            ):
                del self._hostile_beams[index]
                self._player_beam_hits += 1
                changed = True
            index -= 1
        if changed:
            self._refresh_hostile_beam_views()

    def _resolve_enemy_hits(self, events: list[GladiusEvent]) -> None:
        projectile_index = 0
        projectiles_changed = False
        enemies_changed = False
        while projectile_index < len(self._projectiles):
            projectile = self._projectiles[projectile_index]
            enemy_index = 0
            hit = False
            while enemy_index < len(self._enemies):
                enemy = self._enemies[enemy_index]
                if not (
                    enemy.x <= projectile.x <= enemy.x + ENEMY_W
                    and enemy.y <= projectile.y <= enemy.y + ENEMY_H
                ):
                    enemy_index += 1
                    continue
                enemy.hp -= 1
                if enemy.hp == 0:
                    events.append(EnemyDestroyed(enemy.carrier, enemy.x, enemy.y))
                    self._stage_sparks.emit(
                        enemy_id=enemy.id,
                        carrier=enemy.carrier,
                        origin_world_x=(
                            self._scroll_x + enemy.x + ENEMY_W / 2.0
                        ),
                        origin_y=enemy.y + ENEMY_H / 2.0,
                        scroll_x=self._scroll_x,
                    )
                    if enemy.carrier:
                        self._spawn_capsule(enemy.x, enemy.y)
                    del self._enemies[enemy_index]
                    enemies_changed = True
                del self._projectiles[projectile_index]
                projectiles_changed = True
                hit = True
                break
            if not hit:
                projectile_index += 1
        if projectiles_changed:
            self._refresh_projectile_views()
        if enemies_changed:
            self._refresh_enemy_views()

    def _resolve_boss_hits(self, events: list[GladiusEvent]) -> None:
        profile = self._stage.boss
        if (
            not self._boss_active
            or self._elapsed_s + _EDGE_EPSILON_S
            < BOSS_START_S + profile.entry_s
            or self._destruction_ticks_remaining is not None
        ):
            return
        projectile_index = 0
        changed = False
        while projectile_index < len(self._projectiles):
            projectile = self._projectiles[projectile_index]
            previous_x = projectile.x - projectile.vx * DT
            travelled_x = projectile.x - previous_x
            if not (
                travelled_x > 0.0
                and previous_x < profile.hit_x
                and projectile.x >= profile.hit_x
            ):
                projectile_index += 1
                continue
            crossing_fraction = (profile.hit_x - previous_x) / travelled_x
            crossing_s = self._elapsed_s - DT + crossing_fraction * DT
            previous_y = projectile.y - projectile.vy * DT
            crossing_y = previous_y + projectile.vy * DT * crossing_fraction
            if not boss_contains_y(profile, crossing_s, crossing_y):
                projectile_index += 1
                continue
            del self._projectiles[projectile_index]
            changed = True
            if self._barrier_hp > 0:
                self._boss_hit_target = "barrier"
                self._boss_hit_flash_ticks = 3
                self._barrier_hp -= 1
                if self._barrier_hp == 0:
                    events.append(BarrierDestroyed())
                continue
            if self._core_hp > 0:
                self._boss_hit_target = "core"
                self._boss_hit_flash_ticks = 3
                self._core_hp -= 1
                if self._core_hp == 0:
                    assert self._elapsed_s + _EDGE_EPSILON_S >= BOSS_DEFEAT_S
                    events.append(BossDefeated())
                    self._begin_destruction()
                    break
        if changed:
            self._refresh_projectile_views()

    def _refresh_projectile_views(self) -> None:
        self._projectile_views = tuple(
            ProjectileView(projectile) for projectile in self._projectiles
        )

    def _refresh_hostile_beam_views(self) -> None:
        self._hostile_beam_views = tuple(
            HostileBeamView(beam) for beam in self._hostile_beams
        )

    def _fire(self, inp: GladiusInput) -> None:
        if self._fire_cooldown > 0.0:
            return
        before = len(self._projectiles)
        final_partial = (
            self._boss_active
            and self._barrier_hp == 0
            and 0 < self._core_hp <= boss_final_volley_damage(self._stage.boss)
        )
        if not final_partial or boss_final_source_active(self._stage.boss, 0):
            self._fire_source(
                inp,
                0,
                PLAYER_X + 9.0,
                self._player_y + PLAYER_H / 2,
            )
        if self._option_count >= 1 and (
            not final_partial
            or boss_final_source_active(self._stage.boss, 1)
        ):
            option = self._options[0]
            self._fire_source(inp, 1, option.x + 3.0, option.y + 1.0)
        if self._option_count >= 2 and (
            not final_partial
            or boss_final_source_active(self._stage.boss, 2)
        ):
            option = self._options[1]
            self._fire_source(inp, 2, option.x + 3.0, option.y + 1.0)
        if len(self._projectiles) > before:
            self._fire_cooldown = SHOT_COOLDOWN_S

    def _fire_source(
        self,
        inp: GladiusInput,
        source: int,
        x: float,
        y: float,
    ) -> None:
        if inp.fire:
            kind: ProjectileKind = "laser" if self._laser_active else "shot"
            speed = LASER_SPEED if kind == "laser" else SHOT_SPEED
            self._spawn_projectile(kind, source, x, y, speed, 0.0)
            if self._double_active:
                self._spawn_projectile(
                    "double", source, x, y, DOUBLE_SPEED_X, DOUBLE_SPEED_Y
                )
        if inp.missile and self._missile_active:
            self._spawn_projectile(
                "missile",
                source,
                x,
                y,
                MISSILE_SPEED_X,
                MISSILE_SPEED_Y,
            )

    def _spawn_projectile(
        self,
        kind: ProjectileKind,
        source: int,
        x: float,
        y: float,
        vx: float,
        vy: float,
    ) -> None:
        if len(self._projectiles) >= MAX_PROJECTILES:
            return
        projectile = _Projectile(
            id=self._next_projectile_id,
            kind=kind,
            source=source,
            x=x,
            y=y,
            vx=vx,
            vy=vy,
        )
        self._next_projectile_id += 1
        self._projectiles.append(projectile)
        self._refresh_projectile_views()

    def _spawn_capsule(self, x: float, y: float) -> None:
        if len(self._capsules) >= MAX_CAPSULES:
            return
        capsule = _Capsule(
            id=self._next_capsule_id,
            ordinal=self._next_capsule_ordinal,
            x=x,
            y=y,
        )
        self._next_capsule_id += 1
        self._next_capsule_ordinal += 1
        self._capsules.append(capsule)
        self._refresh_capsule_views()

    def _spawn_capsule_for_test(self, *, x: float, y: float) -> None:
        """Construct a real capsule record at a requested collision position."""
        self._spawn_capsule(x, y)

    def _complete_level_for_test(self) -> None:
        """Complete the active level on its next fixed simulation tick."""
        self._destruction_ticks_remaining = 1
        self._completion_overshoot_s = min(
            DT, max(0.0, self._elapsed_s + DT - LEVEL_END_S)
        )

    def _spawn_projectile_for_test(
        self, *, x: float, y: float, vx: float, vy: float
    ) -> None:
        """Construct a real projectile record at a collision position."""
        self._spawn_projectile("shot", 0, x, y, vx, vy)

    def _spawn_enemy_for_test(
        self, *, x: float, y: float, carrier: bool = False, hp: int = 1
    ) -> None:
        """Construct a real enemy record at a requested collision position."""
        if hp <= 0:
            raise ValueError(f"illegal hp: {hp!r}")
        self._spawn_enemy(x=x, y=y, carrier=carrier, hp=hp)

    def _spawn_boss_hit_for_test(
        self, *, target: Literal["barrier", "core"]
    ) -> None:
        """Construct a real player shot one fixed step before boss impact."""
        if target == "barrier":
            if self._barrier_hp <= 0:
                raise ValueError("barrier is already destroyed")
        elif target == "core":
            if self._barrier_hp > 0:
                raise ValueError("core is protected by the barrier")
            if self._core_hp <= 0:
                raise ValueError("core is already destroyed")
        else:
            raise ValueError(f"illegal boss target: {target!r}")
        self._spawn_projectile(
            "shot",
            0,
            self._stage.boss.hit_x - SHOT_SPEED * DT,
            _profile_boss_y_at(self._stage.boss, self._elapsed_s + DT),
            SHOT_SPEED,
            0.0,
        )

    def _set_player_y_for_test(self, y: float) -> None:
        """Place the real player record for a collision fixture."""
        self._player_y = max(PLAYER_MIN_Y, min(PLAYER_MAX_Y, float(y)))
