"""Deterministic fixed-shooter simulation for Pixel Invasion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

ALIEN_ROWS = 3
ALIEN_COLS = 6
ALIEN_COUNT = ALIEN_ROWS * ALIEN_COLS
ALIEN_COL_SPACING = 8.0
ALIEN_ROW_SPACING = 6.0
FORMATION_MIN_X = 4.0
FORMATION_MAX_X = 14.0
FORMATION_START_X = 6.0
FORMATION_START_Y = 18.0
FORMATION_ENTRY_Y = -2.0
FORMATION_ENTRY_S = 3.0
FORMATION_DROP = 0.5
PLAYER_MIN_X = 2.0
PLAYER_MAX_X = 61.0
PLAYER_START_X = 31.0
PLAYER_Y = 60.0
PLAYER_SPEED = 42.0
ALIEN_WIDTH = 5.0
ALIEN_HEIGHT = 3.0
PLAYER_BULLET_SPEED = 48.0
ENEMY_BULLET_SPEED = 26.0
BOSS_LASER_SPEED = 48.0
BOSS_BOMB_SPEED = 30.0
BOSS_FIRE_INTERVAL_S = 0.65
BOSS_FIRE_CEASE_S = 52.5
FIRE_COOLDOWN_S = 0.28
ENEMY_FIRE_INTERVAL_S = 1.6
RESPAWN_S = 0.8
INVULNERABLE_S = 0.7
EXPLOSION_S = 0.45
SAUCER_Y = 17.0
SAUCER_WIDTH = 11.0
SAUCER_HEIGHT = 3.0
SAUCER_SPEED = 8.0
SAUCER_MIN_X = 1.0
SAUCER_MAX_X = 52.0
SAUCER_MAX_HP = 4
COMMAND_START_S = 47.0
BOSS_DEFEAT_S = 55.0
BOSS_CELEBRATION_S = 5.0
COMPLETE_LATCH_S = 0.45
MAX_SAUCER_PARTICLES = 48
SAUCER_PARTICLE_GRAVITY = 28.0
SAUCER_PARTICLE_GROUND_Y = 62.0
SAUCER_PARTICLE_SETTLE_S = 0.2
SAUCER_PARTICLE_COLORS = (
    (255, 255, 255),
    (255, 224, 64),
    (255, 128, 24),
    (255, 48, 16),
)
_PARTICLE_X_SPEEDS = (
    -9.0,
    -6.0,
    -3.0,
    3.0,
    6.0,
    9.0,
    -7.0,
    7.0,
    -4.0,
    4.0,
)
_PARTICLE_Y_SPEEDS = (
    -10.0,
    -8.0,
    -12.0,
    -7.0,
    -11.0,
    -9.0,
    -6.0,
    -13.0,
    -5.0,
    -8.0,
)

Rank = Literal["scout", "striker", "brute"]
Theme = Literal["classic_patrol", "bio_swarm", "mech_armada", "void_phantoms"]
PlayerMode = Literal["alive", "exploding", "respawning", "defeated"]
Phase = Literal["entry", "formation", "command", "celebrating", "complete", "defeated"]

THEMES: tuple[Theme, ...] = (
    "classic_patrol",
    "bio_swarm",
    "mech_armada",
    "void_phantoms",
)

OUTCOME_WAVE_COMPLETE = "wave_complete"


@dataclass(frozen=True)
class InvadersInput:
    move: float
    fire: bool = False
    finisher: bool = False
    directive_id: int | None = None
    rebind_finisher: bool = False


@dataclass(frozen=True)
class Alien:
    id: int
    row: int
    col: int
    rank: Rank
    x: float
    y: float


@dataclass(frozen=True)
class Projectile:
    id: int
    owner: Literal["player", "enemy"]
    x: float
    y: float
    vy: float
    kind: Literal["bolt", "laser", "bomb"] = "bolt"
    finisher_id: int | None = None


@dataclass(frozen=True)
class Bunker:
    id: int
    x: int
    y: int
    pixels: frozenset[tuple[int, int]]


@dataclass(frozen=True)
class Explosion:
    x: float
    y: float
    kind: Literal["alien", "player", "saucer"]
    age_s: float


@dataclass(frozen=True)
class Particle:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    age_s: float
    settled_s: float
    color: tuple[int, int, int]


@dataclass(frozen=True)
class AlienDestroyed:
    alien_id: int
    rank: Rank
    points: int


@dataclass(frozen=True)
class PlayerHit:
    lives: int


@dataclass(frozen=True)
class PlayerRespawned:
    lives: int


@dataclass(frozen=True)
class BunkerDamaged:
    bunker_id: int
    removed_pixels: int


@dataclass(frozen=True)
class FormationCleared:
    points: int


@dataclass(frozen=True)
class SaucerEntered:
    side: Literal["left", "right"]


@dataclass(frozen=True)
class SaucerDamaged:
    remaining_hp: int


@dataclass(frozen=True)
class SaucerDestroyed:
    points: int


@dataclass(frozen=True)
class WaveComplete:
    wave_h: int
    wave_m: int
    points: int


@dataclass(frozen=True)
class PlayerDefeated:
    pass


@dataclass(frozen=True)
class InvasionReachedBase:
    pass


InvadersEvent = (
    AlienDestroyed
    | PlayerHit
    | PlayerRespawned
    | BunkerDamaged
    | FormationCleared
    | SaucerEntered
    | SaucerDamaged
    | SaucerDestroyed
    | WaveComplete
    | PlayerDefeated
    | InvasionReachedBase
)


def formation_speed(live_aliens: int) -> float:
    return 2.4 + (ALIEN_COUNT - live_aliens) * 0.28


def cold_start_regular_kills(elapsed_s: float) -> int:
    """Conservative lower edge of the approved pacing band."""
    anchors = ((0.0, 0), (3.0, 0), (15.0, 4), (30.0, 9), (40.0, 14), (47.0, 18))
    if elapsed_s >= COMMAND_START_S:
        return ALIEN_COUNT
    for left, right in zip(anchors, anchors[1:]):
        if elapsed_s <= right[0]:
            progress = (elapsed_s - left[0]) / (right[0] - left[0])
            return math.floor(left[1] + (right[1] - left[1]) * progress + 1e-9)
    return ALIEN_COUNT


def cold_start_saucer_hp(elapsed_s: float) -> int:
    if elapsed_s < COMMAND_START_S:
        return SAUCER_MAX_HP
    prior_hits = sum(elapsed_s >= hit_at for hit_at in (49.0, 51.0, 53.0))
    return SAUCER_MAX_HP - prior_hits


def _new_aliens(origin_x: float, origin_y: float) -> list[Alien]:
    ranks: tuple[Rank, ...] = ("scout", "striker", "brute")
    return [
        Alien(
            id=row * ALIEN_COLS + col,
            row=row,
            col=col,
            rank=ranks[row],
            x=origin_x + col * ALIEN_COL_SPACING,
            y=origin_y + row * ALIEN_ROW_SPACING,
        )
        for row in range(ALIEN_ROWS)
        for col in range(ALIEN_COLS)
    ]


_KILL_ORDER = (12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11, 0, 1, 3, 4, 5, 2)


def _new_bunkers() -> list[Bunker]:
    shape = frozenset(
        (x, y)
        for y, row in enumerate((".#####.", "#######", "##...##", "##...##"))
        for x, pixel in enumerate(row)
        if pixel == "#"
    )
    return [Bunker(index, x, 50, shape) for index, x in enumerate((8, 28, 48))]


class InvadersState:
    __slots__ = ("_sim",)

    def __init__(self, sim: InvadersSim) -> None:
        self._sim = sim

    @property
    def wave_h(self) -> int:
        return self._sim._wave_h

    @property
    def wave_m(self) -> int:
        return self._sim._wave_m

    @property
    def points(self) -> int:
        return self._sim._points

    @property
    def theme(self) -> Theme:
        return self._sim._theme

    @property
    def lives(self) -> int:
        return self._sim._lives

    @property
    def elapsed_s(self) -> float:
        return self._sim._elapsed_s

    @property
    def phase(self) -> Phase:
        return self._sim._phase

    @property
    def player_x(self) -> float:
        return self._sim._player_x

    @property
    def player_y(self) -> float:
        return PLAYER_Y

    @property
    def player_mode(self) -> PlayerMode:
        return self._sim._player_mode

    @property
    def invulnerable_s(self) -> float:
        return self._sim._invulnerable_s

    @property
    def formation_x(self) -> float:
        return self._sim._formation_x

    @property
    def formation_y(self) -> float:
        return self._sim._formation_y

    @property
    def formation_direction(self) -> int:
        return self._sim._formation_direction

    @property
    def regular_kills(self) -> int:
        return self._sim._regular_kills

    @property
    def fire_cooldown_s(self) -> float:
        return self._sim._fire_cooldown_s

    @property
    def saucer_x(self) -> float | None:
        return self._sim._saucer_x

    @property
    def saucer_y(self) -> float:
        return SAUCER_Y

    @property
    def saucer_width(self) -> float:
        return SAUCER_WIDTH

    @property
    def saucer_hp(self) -> int:
        return self._sim._saucer_hp

    @property
    def saucer_side(self) -> Literal["left", "right"] | None:
        return self._sim._saucer_side

    def aliens(self) -> tuple[Alien, ...]:
        return tuple(self._sim._aliens)

    def bunkers(self) -> tuple[Bunker, ...]:
        return tuple(self._sim._bunkers)

    def projectiles(self) -> tuple[Projectile, ...]:
        return tuple(self._sim._projectiles)

    def explosions(self) -> tuple[Explosion, ...]:
        return tuple(self._sim._explosions)

    @property
    def celebration_remaining_s(self) -> float:
        return max(0.0, self._sim._celebration_end_s - self._sim._elapsed_s)

    def particles(self) -> tuple[Particle, ...]:
        return tuple(self._sim._particles)


class InvadersSim:
    """The one mutable owner of Pixel Invasion state."""

    def __init__(
        self,
        *,
        wave_h: int,
        wave_m: int,
        seed: int,
        elapsed_s: float = 0.0,
        regular_kills: int | None = None,
        excluded_theme: Theme | None = None,
    ) -> None:
        if not 0 <= wave_h <= 23:
            raise ValueError("wave_h must be in 0..23")
        if not 0 <= wave_m <= 59:
            raise ValueError("wave_m must be in 0..59")
        if not math.isfinite(elapsed_s) or not 0.0 <= elapsed_s < 60.0:
            raise ValueError("elapsed_s must be in [0, 60)")
        kills = (
            cold_start_regular_kills(elapsed_s)
            if regular_kills is None
            else regular_kills
        )
        if not isinstance(kills, int) or isinstance(kills, bool) or not 0 <= kills <= 18:
            raise ValueError("regular_kills must be in 0..18")
        self._wave_h = wave_h
        self._wave_m = wave_m
        self._seed = seed
        theme_index = (seed + 1) % len(THEMES)
        if THEMES[theme_index] == excluded_theme:
            theme_step = 1 + (seed // len(THEMES)) % (len(THEMES) - 1)
            theme_index = (theme_index + theme_step) % len(THEMES)
        self._theme = THEMES[theme_index]
        self._elapsed_s = elapsed_s
        self._regular_kills = kills
        self._points = kills * 3
        planned_deaths = seed % 3
        deaths_so_far = sum(
            elapsed_s >= death_at
            for death_at in (20.0, 38.0)[:planned_deaths]
        )
        self._lives = 3 - deaths_so_far
        self._player_x = (
            PLAYER_START_X
            if elapsed_s == 0.0
            else 9.0 + float((seed * 17 + int(elapsed_s * 3)) % 45)
        )
        self._player_mode: PlayerMode = "alive"
        self._respawn_remaining_s = 0.0
        self._invulnerable_s = 0.0
        self._fire_cooldown_s = 0.0
        travel = max(0.0, elapsed_s - FORMATION_ENTRY_S) * formation_speed(
            ALIEN_COUNT - kills
        )
        span = FORMATION_MAX_X - FORMATION_MIN_X
        leg = int(travel // span) if span else 0
        offset = travel % span if span else 0.0
        self._formation_x = (
            FORMATION_MIN_X + offset
            if leg % 2 == 0
            else FORMATION_MAX_X - offset
        )
        if elapsed_s < FORMATION_ENTRY_S:
            self._formation_x = FORMATION_START_X
        entry_progress = min(1.0, elapsed_s / FORMATION_ENTRY_S)
        self._formation_y = FORMATION_ENTRY_Y + entry_progress * (
            FORMATION_START_Y - FORMATION_ENTRY_Y
        )
        self._formation_direction = 1 if leg % 2 == 0 else -1
        self._phase: Phase
        if kills == ALIEN_COUNT:
            self._phase = "command"
        else:
            self._phase = "entry" if elapsed_s < FORMATION_ENTRY_S else "formation"
        killed_ids = frozenset(_KILL_ORDER[:kills])
        self._aliens = [
            alien
            for alien in _new_aliens(self._formation_x, self._formation_y)
            if alien.id not in killed_ids
        ]
        self._bunkers = _new_bunkers()
        erosion = kills // 2
        if erosion:
            eroded: list[Bunker] = []
            for bunker in self._bunkers:
                ordered = sorted(
                    bunker.pixels,
                    key=lambda pixel: ((pixel[0] * 5 + pixel[1] * 3 + seed) % 17, pixel),
                )
                remove = min(len(ordered), erosion // 3 + (bunker.id < erosion % 3))
                eroded.append(
                    replace(bunker, pixels=bunker.pixels.difference(ordered[:remove]))
                )
            self._bunkers = eroded
        self._projectiles: list[Projectile] = []
        self._explosions: list[Explosion] = []
        self._particles: list[Particle] = []
        self._next_particle_id = 0
        self._next_projectile_id = 0
        self._enemy_fire_remaining_s = max(
            0.2, ENEMY_FIRE_INTERVAL_S - elapsed_s % ENEMY_FIRE_INTERVAL_S
        )
        self._boss_fire_remaining_s = 0.15
        self._boss_attack_index = 0
        self._saucer_side: Literal["left", "right"] | None = None
        self._saucer_x: float | None = None
        self._saucer_hp = (
            cold_start_saucer_hp(elapsed_s)
            if self._phase == "command"
            else SAUCER_MAX_HP
        )
        self._complete_remaining_s = 0.0
        self._celebration_end_s = 0.0
        self._celebration_x = 0.0
        self._celebration_burst = -1
        if self._phase == "command":
            self._enter_saucer(cold_elapsed_s=elapsed_s)
            self._player_x = 58.5 if self._saucer_side == "left" else 5.5
            if elapsed_s >= BOSS_DEFEAT_S:
                self._begin_celebration(60.0)
        self._state = InvadersState(self)

    @property
    def state(self) -> InvadersState:
        return self._state

    def tick(
        self, inputs: Sequence[InvadersInput], dt: float
    ) -> tuple[InvadersEvent, ...]:
        inp = self._validated(inputs, dt)
        events: list[InvadersEvent] = []
        self._reconcile_finisher(inp.directive_id, inp.rebind_finisher)
        self._age_effects(dt)
        if self._phase == "celebrating":
            if self._elapsed_s >= self._celebration_end_s - 1e-9:
                self._finish_wave(events)
                self._elapsed_s = 0.0
            else:
                self._celebrate()
                self._elapsed_s += dt
            return tuple(events)
        if self._phase == "complete":
            self._complete_remaining_s -= dt
            self._elapsed_s += dt
            if self._complete_remaining_s <= 1e-9:
                self._reset_after_complete()
            return tuple(events)
        if self._phase == "defeated":
            self._elapsed_s += dt
            return tuple(events)
        self._advance_respawn(dt, events)
        self._advance_player(inp, dt)
        self._advance_formation(dt)
        self._advance_saucer(dt)
        self._advance_cooldowns(dt)
        self._accept_fire(inp)
        self._spawn_enemy_fire(dt)
        completed = self._advance_projectiles(dt, events)
        self._check_invasion(events)
        if completed:
            self._elapsed_s = 0.0
        else:
            self._elapsed_s += dt
        return tuple(events)

    def _validated(self, inputs: Sequence[InvadersInput], dt: float) -> InvadersInput:
        if len(inputs) != 1:
            raise ValueError(f"expected 1 input, got {len(inputs)}")
        inp = inputs[0]
        if (
            isinstance(inp.move, bool)
            or not isinstance(inp.move, (int, float))
            or not math.isfinite(float(inp.move))
            or not -1.0 <= float(inp.move) <= 1.0
        ):
            raise ValueError(f"illegal move: {inp.move!r}")
        if not isinstance(inp.fire, bool):
            raise ValueError(f"illegal fire: {inp.fire!r}")
        if not isinstance(inp.finisher, bool):
            raise ValueError(f"illegal finisher: {inp.finisher!r}")
        if not isinstance(inp.rebind_finisher, bool):
            raise ValueError(f"illegal rebind finisher: {inp.rebind_finisher!r}")
        if (
            inp.directive_id is not None
            and (
                not isinstance(inp.directive_id, int)
                or isinstance(inp.directive_id, bool)
            )
        ):
            raise ValueError(f"illegal directive id: {inp.directive_id!r}")
        if inp.finisher and (not inp.fire or inp.directive_id is None):
            raise ValueError("finisher requires fire and a directive id")
        if inp.rebind_finisher and inp.directive_id is None:
            raise ValueError("rebind finisher requires a directive id")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"illegal dt: {dt!r}")
        return inp

    def _reconcile_finisher(
        self, directive_id: int | None, rebind: bool
    ) -> None:
        reconciled: list[Projectile] = []
        for shot in self._projectiles:
            if shot.finisher_id is None or shot.finisher_id == directive_id:
                reconciled.append(shot)
            elif rebind:
                reconciled.append(replace(shot, finisher_id=directive_id))
            else:
                reconciled.append(replace(shot, finisher_id=None))
        self._projectiles = reconciled

    def _advance_player(self, inp: InvadersInput, dt: float) -> None:
        if self._player_mode != "alive":
            return
        self._player_x = min(
            PLAYER_MAX_X,
            max(PLAYER_MIN_X, self._player_x + float(inp.move) * PLAYER_SPEED * dt),
        )

    def _advance_formation(self, dt: float) -> None:
        old_x = self._formation_x
        old_y = self._formation_y
        if self._phase == "entry":
            self._formation_y = min(
                FORMATION_START_Y,
                self._formation_y
                + (FORMATION_START_Y - FORMATION_ENTRY_Y) / FORMATION_ENTRY_S * dt,
            )
            if self._formation_y >= FORMATION_START_Y - 1e-9:
                self._formation_y = FORMATION_START_Y
                self._phase = "formation"
        elif self._phase == "formation" and self._aliens:
            candidate = self._formation_x + (
                self._formation_direction * formation_speed(len(self._aliens)) * dt
            )
            if candidate < FORMATION_MIN_X or candidate > FORMATION_MAX_X:
                self._formation_direction *= -1
                self._formation_y += FORMATION_DROP
                candidate = min(FORMATION_MAX_X, max(FORMATION_MIN_X, candidate))
            self._formation_x = candidate
        dx = self._formation_x - old_x
        dy = self._formation_y - old_y
        if dx or dy:
            self._aliens = [
                replace(alien, x=alien.x + dx, y=alien.y + dy)
                for alien in self._aliens
            ]

    def _age_effects(self, dt: float) -> None:
        self._explosions = [
            replace(explosion, age_s=explosion.age_s + dt)
            for explosion in self._explosions
            if explosion.age_s + dt < EXPLOSION_S
        ]
        self._advance_particles(dt)

    def _advance_particles(self, dt: float) -> None:
        survivors: list[Particle] = []
        for particle in self._particles:
            age_s = particle.age_s + dt
            if particle.settled_s > 0.0:
                settled_s = particle.settled_s + dt
                if settled_s < SAUCER_PARTICLE_SETTLE_S:
                    survivors.append(
                        replace(particle, age_s=age_s, settled_s=settled_s)
                    )
                continue
            vy = particle.vy + SAUCER_PARTICLE_GRAVITY * dt
            x = particle.x + particle.vx * dt
            y = particle.y + vy * dt
            settled_s = 0.0
            if y >= SAUCER_PARTICLE_GROUND_Y:
                y = SAUCER_PARTICLE_GROUND_Y
                vy = 0.0
                settled_s = dt
            if not 0.0 <= x < 64.0 or age_s >= 2.5:
                continue
            if settled_s > 0.0:
                color = SAUCER_PARTICLE_COLORS[3]
            elif age_s >= 0.8:
                color = SAUCER_PARTICLE_COLORS[2]
            elif age_s >= 0.4:
                color = SAUCER_PARTICLE_COLORS[1]
            else:
                color = SAUCER_PARTICLE_COLORS[0]
            survivors.append(
                replace(
                    particle,
                    x=x,
                    y=y,
                    vy=vy,
                    age_s=age_s,
                    settled_s=settled_s,
                    color=color,
                )
            )
        self._particles = survivors

    def _advance_respawn(
        self, dt: float, events: list[InvadersEvent]
    ) -> None:
        if self._player_mode in ("exploding", "respawning"):
            self._respawn_remaining_s -= dt
            if self._respawn_remaining_s <= 1e-9:
                self._player_mode = "alive"
                self._player_x = PLAYER_START_X
                self._invulnerable_s = INVULNERABLE_S
                events.append(PlayerRespawned(self._lives))
            else:
                self._player_mode = "respawning"
        self._invulnerable_s = max(0.0, self._invulnerable_s - dt)

    def _advance_cooldowns(self, dt: float) -> None:
        self._fire_cooldown_s = max(0.0, self._fire_cooldown_s - dt)

    def _accept_fire(self, inp: InvadersInput) -> None:
        if (
            not inp.fire
            or self._player_mode != "alive"
            or self._fire_cooldown_s > 1e-9
            or any(shot.owner == "player" for shot in self._projectiles)
        ):
            return
        self._projectiles.append(
            Projectile(
                id=self._take_projectile_id(),
                owner="player",
                x=self._player_x,
                y=PLAYER_Y - 3.0,
                vy=-PLAYER_BULLET_SPEED,
                finisher_id=inp.directive_id if inp.finisher else None,
            )
        )
        self._fire_cooldown_s = FIRE_COOLDOWN_S

    def _spawn_enemy_fire(self, dt: float) -> None:
        if self._phase == "command":
            self._spawn_boss_fire(dt)
            return
        if self._phase != "formation" or not self._aliens:
            return
        self._enemy_fire_remaining_s -= dt
        if self._enemy_fire_remaining_s > 1e-9:
            return
        self._enemy_fire_remaining_s += ENEMY_FIRE_INTERVAL_S
        columns: dict[int, Alien] = {}
        for alien in self._aliens:
            current = columns.get(alien.col)
            if current is None or alien.y > current.y:
                columns[alien.col] = alien
        shooter = min(
            columns.values(),
            key=lambda alien: (abs(alien.x + ALIEN_WIDTH / 2 - self._player_x), alien.id),
        )
        self._projectiles.append(
            Projectile(
                id=self._take_projectile_id(),
                owner="enemy",
                x=shooter.x + ALIEN_WIDTH / 2,
                y=shooter.y + ALIEN_HEIGHT,
                vy=ENEMY_BULLET_SPEED,
                kind="bolt",
            )
        )

    def _spawn_boss_fire(self, dt: float) -> None:
        if (
            self._saucer_x is None
            or self._elapsed_s < COMMAND_START_S
            or self._elapsed_s >= BOSS_FIRE_CEASE_S
            or self._saucer_x + SAUCER_WIDTH / 2 < 0.0
            or self._saucer_x + SAUCER_WIDTH / 2 > 63.0
        ):
            return
        self._boss_fire_remaining_s -= dt
        if self._boss_fire_remaining_s > 1e-9:
            return
        self._boss_fire_remaining_s += BOSS_FIRE_INTERVAL_S
        kind: Literal["laser", "bomb"] = (
            "laser" if self._boss_attack_index % 2 == 0 else "bomb"
        )
        self._boss_attack_index += 1
        self._projectiles.append(
            Projectile(
                id=self._take_projectile_id(),
                owner="enemy",
                x=self._saucer_x + SAUCER_WIDTH / 2,
                y=SAUCER_Y + SAUCER_HEIGHT,
                vy=BOSS_LASER_SPEED if kind == "laser" else BOSS_BOMB_SPEED,
                kind=kind,
            )
        )

    def _take_projectile_id(self) -> int:
        projectile_id = self._next_projectile_id
        self._next_projectile_id += 1
        return projectile_id

    def _advance_saucer(self, dt: float) -> None:
        if (
            self._phase != "command"
            or self._saucer_x is None
            or self._elapsed_s < COMMAND_START_S
        ):
            return
        if self._saucer_side == "left":
            self._saucer_x = min(
                SAUCER_MAX_X, self._saucer_x + SAUCER_SPEED * dt
            )
        else:
            self._saucer_x = max(
                SAUCER_MIN_X, self._saucer_x - SAUCER_SPEED * dt
            )

    def _advance_projectiles(
        self, dt: float, events: list[InvadersEvent]
    ) -> bool:
        survivors: list[Projectile] = []
        for shot in sorted(self._projectiles, key=lambda item: item.id):
            next_y = shot.y + shot.vy * dt
            hit = self._hit_bunker(shot, next_y, events)
            if not hit and shot.owner == "player":
                hit = self._hit_player_shot(shot, next_y, events)
            elif not hit:
                hit = self._hit_enemy_shot(shot, next_y, events)
            if self._phase in ("celebrating", "complete"):
                self._projectiles = []
                return self._phase == "complete"
            if not hit and -2.0 <= next_y <= 66.0:
                survivors.append(replace(shot, y=next_y))
        self._projectiles = survivors
        return False

    def _hit_bunker(
        self,
        shot: Projectile,
        next_y: float,
        events: list[InvadersEvent],
    ) -> bool:
        shot_radius = 1.5 if shot.kind == "bomb" else 0.51
        low = min(shot.y, next_y) - shot_radius
        high = max(shot.y, next_y) + shot_radius
        candidates: list[tuple[float, int, tuple[int, int]]] = []
        for index, bunker in enumerate(self._bunkers):
            for pixel in bunker.pixels:
                px = bunker.x + pixel[0]
                py = bunker.y + pixel[1]
                if (
                    abs(shot.x - px) <= max(0.65, shot_radius)
                    and low <= py <= high
                ):
                    distance = abs(shot.y - py)
                    candidates.append((distance, index, pixel))
        if not candidates:
            return False
        _, index, pixel = min(candidates)
        bunker = self._bunkers[index]
        removed = {pixel}
        if shot.kind == "bomb":
            impact_y = bunker.y + pixel[1]
            removed = {
                candidate
                for candidate in bunker.pixels
                if abs(bunker.x + candidate[0] - shot.x) <= 1.5
                and abs(bunker.y + candidate[1] - impact_y) <= 1.0
            }
        self._bunkers[index] = replace(
            bunker, pixels=bunker.pixels.difference(removed)
        )
        events.append(BunkerDamaged(bunker.id, len(removed)))
        return True

    def _hit_player_shot(
        self,
        shot: Projectile,
        next_y: float,
        events: list[InvadersEvent],
    ) -> bool:
        if self._phase == "formation":
            low = min(shot.y, next_y)
            high = max(shot.y, next_y)
            targets = sorted(self._aliens, key=lambda alien: (-alien.y, alien.id))
            for alien in targets:
                if (
                    alien.x - 0.5 <= shot.x <= alien.x + ALIEN_WIDTH + 0.5
                    and low <= alien.y + ALIEN_HEIGHT
                    and high >= alien.y
                ):
                    self._destroy_alien(alien, events)
                    return True
        if self._phase == "command" and self._saucer_x is not None:
            low = min(shot.y, next_y)
            high = max(shot.y, next_y)
            if (
                self._saucer_x - 0.5
                <= shot.x
                <= self._saucer_x + SAUCER_WIDTH + 0.5
                and low <= SAUCER_Y + SAUCER_HEIGHT
                and high >= SAUCER_Y
            ):
                self._damage_saucer(shot, events)
                return True
        return False

    def _destroy_alien(
        self, alien: Alien, events: list[InvadersEvent]
    ) -> None:
        self._aliens.remove(alien)
        self._regular_kills += 1
        self._points += 3
        self._explosions.append(Explosion(alien.x + 2, alien.y + 1, "alien", 0.0))
        events.append(AlienDestroyed(alien.id, alien.rank, self._points))
        if not self._aliens:
            self._points = 54
            self._phase = "command"
            events.append(FormationCleared(self._points))
            self._enter_saucer(events=events)

    def _enter_saucer(
        self,
        *,
        cold_elapsed_s: float | None = None,
        events: list[InvadersEvent] | None = None,
    ) -> None:
        self._saucer_side = "left" if self._seed % 2 == 0 else "right"
        progress = max(0.0, (cold_elapsed_s or COMMAND_START_S) - COMMAND_START_S)
        if self._saucer_side == "left":
            self._saucer_x = -SAUCER_WIDTH + progress * SAUCER_SPEED
        else:
            self._saucer_x = 64.0 - progress * SAUCER_SPEED
        if events is not None:
            events.append(SaucerEntered(self._saucer_side))

    def _hit_enemy_shot(
        self,
        shot: Projectile,
        next_y: float,
        events: list[InvadersEvent],
    ) -> bool:
        if self._player_mode != "alive" or self._invulnerable_s > 1e-9:
            return False
        low = min(shot.y, next_y)
        high = max(shot.y, next_y)
        if (
            low <= PLAYER_Y + 1.0
            and high >= PLAYER_Y - 1.0
            and abs(shot.x - self._player_x) <= self._player_hit_radius(shot)
        ):
            self._hit_player(events)
            return True
        return False

    @staticmethod
    def _player_hit_radius(shot: Projectile) -> float:
        if shot.kind == "bomb":
            return 4.5
        if shot.kind == "laser":
            return 3.5
        return 3.0

    def _hit_player(self, events: list[InvadersEvent]) -> None:
        self._lives -= 1
        events.append(PlayerHit(self._lives))
        self._explosions.append(Explosion(self._player_x, PLAYER_Y, "player", 0.0))
        if self._lives <= 0:
            self._player_mode = "defeated"
            self._phase = "defeated"
            events.append(PlayerDefeated())
            return
        self._player_mode = "exploding"
        self._respawn_remaining_s = RESPAWN_S

    def _damage_saucer(
        self, shot: Projectile, events: list[InvadersEvent]
    ) -> None:
        self._emit_saucer_particles()
        if shot.finisher_id is not None:
            self._saucer_hp = 0
        elif self._saucer_hp > 1:
            self._saucer_hp -= 1
        if self._saucer_hp <= 0:
            self._destroy_saucer(events)
            return
        events.append(SaucerDamaged(self._saucer_hp))

    def _emit_saucer_particles(self, origin_x: float | None = None) -> None:
        x = self._saucer_x if origin_x is None else origin_x
        assert x is not None
        available = MAX_SAUCER_PARTICLES - len(self._particles)
        requested = min(10, available)
        phase = (self._seed + (SAUCER_MAX_HP - self._saucer_hp) * 3) % 10
        for ordinal in range(requested):
            pattern = (phase + ordinal) % 10
            self._particles.append(
                Particle(
                    id=self._next_particle_id,
                    x=x + SAUCER_WIDTH / 2 + float(pattern % 3 - 1),
                    y=SAUCER_Y + 1.0 + float((pattern // 3) % 3 - 1),
                    vx=_PARTICLE_X_SPEEDS[pattern],
                    vy=_PARTICLE_Y_SPEEDS[pattern],
                    age_s=0.0,
                    settled_s=0.0,
                    color=SAUCER_PARTICLE_COLORS[0],
                )
            )
            self._next_particle_id += 1

    def _destroy_saucer(self, events: list[InvadersEvent]) -> None:
        self._begin_celebration(self._elapsed_s + BOSS_CELEBRATION_S)
        events.append(SaucerDestroyed(self._points))

    def _begin_celebration(self, end_s: float) -> None:
        assert self._saucer_x is not None
        self._celebration_x = self._saucer_x
        self._saucer_x = None
        self._saucer_hp = 0
        self._celebration_end_s = end_s
        self._celebration_burst = -1
        self._phase = "celebrating"
        self._projectiles.clear()
        self._celebrate()

    def _celebrate(self) -> None:
        age = max(0.0, BOSS_CELEBRATION_S - (self._celebration_end_s - self._elapsed_s))
        self._points = min(59, 55 + int(age))
        pulse = int(age / 0.35)
        if pulse == self._celebration_burst:
            return
        self._celebration_burst = pulse
        # Successive explosions travel across the wreck; particles continue
        # falling for the entire finale rather than vanishing after one puff.
        offset = (0.0, -4.0, 4.0, -2.0, 2.0)[pulse % 5]
        x = min(53.0, max(0.0, self._celebration_x + offset))
        self._explosions.append(Explosion(x + SAUCER_WIDTH / 2, SAUCER_Y + pulse % 3, "saucer", 0.0))
        self._emit_saucer_particles(x)

    def _finish_wave(self, events: list[InvadersEvent]) -> None:
        self._points = 60
        self._advance_wave_label()
        self._phase = "complete"
        self._complete_remaining_s = COMPLETE_LATCH_S
        self._projectiles.clear()
        events.append(WaveComplete(self._wave_h, self._wave_m, self._points))

    def _advance_wave_label(self) -> None:
        self._wave_m += 1
        if self._wave_m == 60:
            self._wave_m = 0
            self._wave_h = (self._wave_h + 1) % 24

    def _reset_after_complete(self) -> None:
        current_theme = THEMES.index(self._theme)
        minute_ordinal = self._wave_h * 60 + self._wave_m
        theme_offset = 1 + (self._seed + minute_ordinal) % (len(THEMES) - 1)
        self._theme = THEMES[(current_theme + theme_offset) % len(THEMES)]
        self._points = 0
        self._regular_kills = 0
        self._lives = 3
        self._player_mode = "alive"
        self._player_x = PLAYER_START_X
        self._formation_x = FORMATION_START_X
        self._formation_y = FORMATION_ENTRY_Y
        self._formation_direction = 1 if self._seed % 2 == 0 else -1
        self._aliens = _new_aliens(self._formation_x, self._formation_y)
        self._bunkers = _new_bunkers()
        self._projectiles.clear()
        self._particles.clear()
        self._saucer_side = None
        self._saucer_x = None
        self._saucer_hp = SAUCER_MAX_HP
        self._boss_fire_remaining_s = 0.15
        self._boss_attack_index = 0
        self._phase = "entry"

    def _check_invasion(self, events: list[InvadersEvent]) -> None:
        if self._phase != "formation" or not self._aliens:
            return
        if max(alien.y + ALIEN_HEIGHT for alien in self._aliens) < 50.0:
            return
        self._phase = "defeated"
        self._player_mode = "defeated"
        events.append(InvasionReachedBase())
