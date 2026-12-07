"""Platformer simulation: a pure state machine, inputs are the only mutator.

No score-write or coin-write API exists. Initial state (session seed, target
world, spawn second) is constructor input — that constructor is the
session-lifecycle seam. Everything else (runner motion, deaths, respawns,
scroll-in) is derived deterministically inside tick().
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from .levelgen import (
    CRUISE_SPEED,
    FIELD_H,
    RUNNER_H,
    RUNNER_W,
    TILE,
    EnemyKind,
    Level,
    _grounded_y,
    biome_for_world,
    build_level,
    level_seed,
    spawn_for,
)

GRAVITY = 150.0
JUMP_SPEED = 60.0
TERMINAL_FALL = 90.0
WALKER_SPEED = 8.0
HOPPER_JUMP_SPEED = 30.0
HOPPER_PAUSE_S = 0.8
BAT_SPEED = 6.0
BAT_BOB_AMPLITUDE = 2.0
BAT_BOB_HZ = 0.65
BEETLE_CHARGE_SPEED = 16.0
BEETLE_PAUSE_S = 0.5
BEETLE_CHARGE_S = 0.75
STOMP_TOLERANCE = 2.0
STOMP_BOUNCE_SPEED = 40.0
RESPAWN_PAUSE_S = 0.7
SCROLL_IN_S = 1.0
# The flag ceremony: contact pins the knight at the pole, the red pennant
# comes down, his own banner goes up, and the atomic flag tick fires when
# the ceremony completes. FIXED length (exactly 60 ticks at 1/30 s) — the
# planner prices contact at deadline - CEREMONY_S, so never-early holds
# unchanged at the event.
CEREMONY_S = 2.0
ENEMY_SIZE = 4.0
COIN_SIZE = 2.0
OUTCOME_FLAG = "flag_reached"

# Counting a pause down by dt accumulates rounding dust: 30 subtractions of
# 1/30 leave ~2e-16 rather than 0.0. Treat anything under this as expired, so
# a pause of N*dt always ends on tick N instead of one tick late.
_TIMER_EPSILON = 1e-9

@dataclass(frozen=True)
class RunnerInput:
    throttle: float
    jump: bool = False


@dataclass(frozen=True)
class FlagReached:
    world_h: int
    world_m: int


@dataclass(frozen=True)
class CoinCollected:
    second: int
    total: int


@dataclass(frozen=True)
class EnemyStomped:
    x: float


@dataclass(frozen=True)
class RunnerDied:
    cause: str


PlatformerEvent = FlagReached | CoinCollected | EnemyStomped | RunnerDied


@dataclass
class _Enemy:
    """Mutable per-session enemy record, seeded from the level's EnemySpawn.

    `lo`/`hi` are the walker's patrol bounds (unused by hoppers). `dir` is
    the walker's current heading (+1/-1). `vy`/`timer` drive the hopper's
    pause-then-parabola cycle, gated by `timer`'s SIGN (not `vy`'s value —
    GRAVITY*dt evenly divides HOPPER_JUMP_SPEED, so `vy` legitimately
    passes through exactly 0.0 at the parabola's apex, which would make
    `vy == 0.0` misread the apex as a landing): `timer >= 0.0` means
    grounded, counting the pause down to a launch; `timer < 0.0` means
    airborne, integrating under gravity until landing hard-resets `y` to
    the enemy's spawn `y`, `vy` to 0.0, and `timer` back to HOPPER_PAUSE_S.
    """

    kind: EnemyKind
    x: float
    y: float
    lo: float
    hi: float
    variant: int
    alive: bool = True
    dir: float = 1.0
    vy: float = 0.0
    timer: float = 0.0


class EnemyView:
    """Read-only view over an _Enemy record — properties, no setters."""

    __slots__ = ("_enemy",)

    def __init__(self, enemy: _Enemy) -> None:
        self._enemy = enemy

    @property
    def kind(self) -> EnemyKind:
        return self._enemy.kind

    @property
    def x(self) -> float:
        return self._enemy.x

    @property
    def y(self) -> float:
        return self._enemy.y

    @property
    def alive(self) -> bool:
        return self._enemy.alive

    @property
    def variant(self) -> int:
        return self._enemy.variant


class PlatformerState:
    """Read-only view over a PlatformerSim — properties, no setters."""

    __slots__ = ("_sim",)

    def __init__(self, sim: PlatformerSim) -> None:
        self._sim = sim

    @property
    def world_h(self) -> int:
        return self._sim._world_h

    @property
    def world_m(self) -> int:
        return self._sim._world_m

    @property
    def coins(self) -> int:
        return self._sim._coins

    @property
    def runner_x(self) -> float:
        return self._sim._runner_x

    @property
    def runner_y(self) -> float:
        return self._sim._runner_y

    @property
    def runner_vy(self) -> float:
        return self._sim._runner_vy

    @property
    def grounded(self) -> bool:
        return self._sim._grounded

    @property
    def phase(self) -> Literal["scrolling_in", "ceremony", "play"]:
        if self._sim._scroll_timer > 0.0:
            return "scrolling_in"
        if self._sim._ceremony_timer > 0.0:
            return "ceremony"
        return "play"

    @property
    def ceremony_seconds_remaining(self) -> float:
        return max(0.0, self._sim._ceremony_timer)

    @property
    def flag_wave_t(self) -> float:
        """The sim's deterministic wind clock — the renderer keys the flag's
        wave frame off it, so animation never needs renderer-side time."""
        return self._sim._wave_t

    @property
    def respawning(self) -> bool:
        return self._sim._respawn_timer > 0.0

    @property
    def active_play(self) -> bool:
        """The runner is free to act: play phase, not respawning, not mid
        flag ceremony — the one spelling of "actively controllable"
        (planner and controller read it)."""
        return (
            self._sim._scroll_timer <= 0.0
            and self._sim._respawn_timer <= 0.0
            and self._sim._ceremony_timer <= 0.0
        )

    @property
    def respawn_seconds_remaining(self) -> float:
        return max(0.0, self._sim._respawn_timer)

    @property
    def scroll_seconds_remaining(self) -> float:
        return max(0.0, self._sim._scroll_timer)

    @property
    def level(self) -> Level:
        return self._sim._level

    @property
    def enemies(self) -> tuple[EnemyView, ...]:
        return self._sim._enemy_views

    @property
    def coin_taken(self) -> np.ndarray:
        return self._sim._coin_taken_readonly

    @property
    def hold_x(self) -> float:
        return self._sim._level.hold_x

    @property
    def goal_contact_x(self) -> float:
        return self._sim._level.goal_contact_x

    @property
    def runway_x(self) -> float:
        return self._sim._level.runway_x

    @property
    def corridor_x(self) -> float:
        return self._sim._level.corridor_x


class PlatformerSim:
    def __init__(
        self,
        session_seed: int,
        *,
        world_h: int,
        world_m: int,
        start_second: int = 0,
    ) -> None:
        self._session_seed = session_seed
        self._world_h, self._world_m = world_h, world_m
        self._wave_t = 0.0     # wind clock: sim-lifetime, deterministic per tick
        # Defaults only for type inference — _install_level assigns the real
        # values (and tick's ceremony-contact branch also writes them, which
        # otherwise leaves mypy unable to anchor the attribute types).
        self._ceremony_timer = 0.0
        self._runner_x = 0.0
        self._runner_y = 0.0
        self._runner_vy = 0.0
        self._grounded = True
        self._level: Level = build_level(
            level_seed(session_seed, world_h, world_m),
            castle=(world_m == 59),
            biome=biome_for_world(world_h, world_m, castle=(world_m == 59)),
        )
        self._install_level(start_second)          # coins + spawn + enemies + views
        self._scroll_timer = SCROLL_IN_S            # every session opens scrolling in
        self._respawn_timer = 0.0
        self._state = PlatformerState(self)

    @property
    def state(self) -> PlatformerState:
        return self._state

    def tick(self, inputs: Sequence[RunnerInput], dt: float) -> tuple[PlatformerEvent, ...]:
        self._validate(inputs)
        inp = inputs[0]
        self._wave_t += dt                           # the flag's wind clock
        if self._scroll_timer > 0.0:
            self._scroll_timer -= dt
            if self._scroll_timer <= _TIMER_EPSILON:
                self._scroll_timer = 0.0
            return ()
        events: list[PlatformerEvent] = []
        self._advance_enemies(dt)
        if self._ceremony_timer > 0.0:
            self._ceremony_timer -= dt
            if self._ceremony_timer <= _TIMER_EPSILON:
                self._ceremony_timer = 0.0
                events.append(self._reach_flag())    # atomic flag tick (spec §2)
            return tuple(events)
        if self._respawn_timer > 0.0:
            self._respawn_timer -= dt
            if self._respawn_timer <= _TIMER_EPSILON:
                self._respawn_timer = 0.0            # runner already at checkpoint
            return ()
        self._move_runner(inp, dt)
        # Hazards before rewards: a lethal hit this tick pre-empts that
        # tick's pickups (a coin can sit right next to the enemy guarding it).
        self._enemy_contact(events, dt)
        if self._respawn_timer <= 0.0:
            self._collect_coins(events)
        if self._runner_y > FIELD_H:                 # pit
            events.append(self._die("pit"))
        elif self._runner_x + RUNNER_W >= self._level.goal_x:
            # Contact starts the flag ceremony: the knight is pinned at the
            # pole and the world flips only when the ceremony completes.
            self._runner_x = self._level.goal_contact_x
            self._runner_vy = 0.0
            self._grounded = True
            self._ceremony_timer = CEREMONY_S
        return tuple(events)

    def _validate(self, inputs: Sequence[RunnerInput]) -> None:
        if len(inputs) != 1:
            raise ValueError(f"expected 1 input, got {len(inputs)}")
        inp = inputs[0]
        if not isinstance(inp, RunnerInput):
            raise ValueError(f"illegal input: {inp!r}")
        throttle = inp.throttle
        if (
            isinstance(throttle, bool)
            or not isinstance(throttle, (int, float))
            or not -1.0 <= throttle <= 1.0  # also rejects NaN
        ):
            raise ValueError(f"illegal throttle: {throttle!r}")
        if not isinstance(inp.jump, bool):
            raise ValueError(f"illegal jump flag: {inp.jump!r}")

    def _install_level(self, start_second: int) -> None:
        """Owns the per-level coin_taken allocation (one write-protected
        exposure: a private writable array plus a read-only view over the
        SAME buffer, rebuilt fresh here — once at construction, again on
        every flag tick) and mid-minute construction's exact marking:
        every coin with second < start_second is pre-taken, coins ==
        start_second exactly."""
        self._coin_taken = np.zeros(60, dtype=bool)
        coin_taken_view = self._coin_taken.view()
        coin_taken_view.setflags(write=False)
        self._coin_taken_readonly = coin_taken_view
        for coin in self._level.coins:
            if coin.second < start_second:
                self._coin_taken[coin.second] = True
        self._coins = start_second
        self._coin_cursor = 0  # first possibly-untaken index; taken prefix skipped
        self._ceremony_timer = 0.0
        self._runner_x, self._runner_y = spawn_for(self._level, start_second)
        self._runner_vy = 0.0
        self._grounded = True
        self._enemies: list[_Enemy] = [
            _Enemy(
                kind=spawn.kind,
                x=spawn.x,
                y=spawn.y,
                lo=spawn.lo,
                hi=spawn.hi,
                variant=spawn.variant,
                alive=(start_second == 0 or spawn.x - self._runner_x >= 8.0),
                timer=(
                    HOPPER_PAUSE_S
                    if spawn.kind == "hopper"
                    else BEETLE_PAUSE_S
                    if spawn.kind == "beetle"
                    else spawn.variant * 0.25
                    if spawn.kind == "bat"
                    else 0.0
                ),
            )
            for spawn in self._level.enemies
        ]
        self._enemy_views: tuple[EnemyView, ...] = tuple(EnemyView(e) for e in self._enemies)

    def _move_runner(self, inp: RunnerInput, dt: float) -> None:
        if inp.jump and self._grounded:
            self._runner_vy = -JUMP_SPEED
        self._runner_vy = min(self._runner_vy + GRAVITY * dt, TERMINAL_FALL)
        self._runner_x = self._resolve_x(self._runner_x + inp.throttle * CRUISE_SPEED * dt)
        self._runner_y, self._grounded = self._resolve_y(
            self._runner_y + self._runner_vy * dt
        )

    def _solid_at(self, x: float, y: float) -> bool:
        if x < 0 or y < 0 or y >= FIELD_H:
            return x < 0                             # left edge is a wall; top open
        col = int(x) // TILE
        if col >= self._level.solid.shape[1]:
            return False
        return bool(self._level.solid[int(y) // TILE, col])

    def _resolve_x(self, target_x: float) -> float:
        """Single-substep horizontal resolve: per-tick displacement (<=
        CRUISE_SPEED*dt = 0.8 px) is under one tile, so sampling only the
        destination's leading edge is exact — no swept search needed."""
        old_x = self._runner_x
        heights = (
            self._runner_y,
            self._runner_y + RUNNER_H / 2,
            self._runner_y + RUNNER_H - 1e-6,
        )
        if target_x > old_x:
            edge = target_x + RUNNER_W
            for h in heights:
                if self._solid_at(edge, h):
                    col = int(edge) // TILE
                    return float(col * TILE) - RUNNER_W
            return target_x
        if target_x < old_x:
            if target_x < 0.0:                       # left edge of the level is a wall
                return 0.0
            for h in heights:
                if self._solid_at(target_x, h):
                    col = int(target_x) // TILE
                    return float((col + 1) * TILE)
            return target_x
        return target_x

    def _surface_row(self, col: int, probe_row: int) -> int:
        """Topmost row of the solid block containing `probe_row` in `col`.

        Ordinarily `probe_row` (the row the falling probe first lands in)
        already IS the surface, since the single-substep invariant keeps
        normal falls from overshooting more than one tile. But
        `teleport_for_test` (tests reaching into sim privates, per the
        module's sanctioned convention) can place an oversized runner
        already a full tile into the ground — e.g. matching an enemy's y,
        since the runner is taller than the enemy. Walking up through the
        contiguous solid run finds the true surface instead of resting the
        runner one tile too deep, which would otherwise wedge it in place
        (also blocking `_resolve_x`, since every sampled height would read
        solid) for good."""
        solid_col = self._level.solid[:, col]
        row = probe_row
        while row > 0 and solid_col[row - 1]:
            row -= 1
        return row

    def _resolve_y(self, target_y: float) -> tuple[float, bool]:
        """Single-substep vertical resolve, same exactness argument as
        _resolve_x (TERMINAL_FALL*dt = 3 px, under one tile) — except the
        landing row is corrected via `_surface_row` (see its docstring)."""
        old_y = self._runner_y
        xs = (self._runner_x, self._runner_x + RUNNER_W - 1e-6)
        if target_y > old_y:                          # falling
            for x in xs:
                if self._solid_at(x, target_y + RUNNER_H):
                    col = int(x) // TILE
                    probe_row = int(target_y + RUNNER_H) // TILE
                    row = self._surface_row(col, probe_row)
                    self._runner_vy = 0.0
                    return float(row * TILE) - RUNNER_H, True
            return target_y, False
        if target_y < old_y:                          # rising
            for x in xs:
                if self._solid_at(x, target_y):
                    row = int(target_y) // TILE
                    self._runner_vy = 0.0
                    return float((row + 1) * TILE), False
            return target_y, False
        return target_y, self._grounded

    def _ground_y(self, x: float) -> float:
        """Grounded y at a given x column — used to place a respawned runner.
        Delegates to levelgen's lookup (one owner for the row math);
        checkpoints sit on solid chunk ground by construction, so the
        fallback only guards against a malformed level."""
        y = _grounded_y(self._level.solid, x)
        return self._level.start_y if y is None else y

    def _die(self, cause: str) -> RunnerDied:
        candidates = [c for c in self._level.checkpoints if c <= self._runner_x]
        x = max(candidates) if candidates else self._level.start_x
        self._runner_x = x
        self._runner_y = self._ground_y(x)
        self._runner_vy = 0.0
        self._grounded = True
        self._respawn_timer = RESPAWN_PAUSE_S
        return RunnerDied(cause)

    def _advance_enemies(self, dt: float) -> None:
        for enemy, spawn in zip(self._enemies, self._level.enemies, strict=True):
            if not enemy.alive:
                continue
            if enemy.kind == "walker":
                self._advance_walker(enemy, dt)
            elif enemy.kind == "hopper":
                self._advance_hopper(enemy, spawn.y, dt)
            elif enemy.kind == "bat":
                self._advance_bat(enemy, spawn.y, dt)
            else:
                self._advance_beetle(enemy, dt)

    def _advance_walker(self, enemy: _Enemy, dt: float) -> None:
        """Move at a constant WALKER_SPEED, flipping direction in place
        (never a partial step) whenever the flip-free move would leave the
        patrol span, walk into a wall, or step off a ledge."""
        self._advance_ground_patrol(enemy, dt, WALKER_SPEED)

    def _advance_ground_patrol(self, enemy: _Enemy, dt: float, speed: float) -> None:
        step = speed * dt
        next_x = enemy.x + enemy.dir * step
        if self._walker_blocked(enemy, next_x):
            enemy.dir = -enemy.dir
            next_x = enemy.x + enemy.dir * step
        enemy.x = next_x

    def _walker_blocked(self, enemy: _Enemy, next_x: float) -> bool:
        if next_x < enemy.lo or next_x > enemy.hi:
            return True
        leading_x = next_x + ENEMY_SIZE if enemy.dir > 0 else next_x
        if self._solid_at(leading_x, enemy.y):                    # wall at head height
            return True
        return not self._solid_at(leading_x, enemy.y + ENEMY_SIZE)  # no floor ahead

    def _advance_hopper(self, enemy: _Enemy, spawn_y: float, dt: float) -> None:
        """timer >= 0.0: grounded, counting the pause down, then launch.
        timer < 0.0 is the in-flight marker: GRAVITY*dt (5.0) evenly divides
        HOPPER_JUMP_SPEED (30.0), so vy legitimately passes through exactly
        0.0 at the parabola's apex — using vy == 0.0 as the grounded test
        would misread that apex as a landing and re-launch mid-air."""
        if enemy.timer >= 0.0:
            enemy.timer -= dt
            if enemy.timer <= _TIMER_EPSILON:
                enemy.vy = -HOPPER_JUMP_SPEED
                enemy.timer = -1.0                      # now in flight
            return
        enemy.vy += GRAVITY * dt
        enemy.y += enemy.vy * dt
        if enemy.y >= spawn_y:
            enemy.y = spawn_y
            enemy.vy = 0.0
            enemy.timer = HOPPER_PAUSE_S

    def _advance_bat(self, enemy: _Enemy, spawn_y: float, dt: float) -> None:
        """Patrol its roost while a deterministic phase clock drives a bob."""
        step = BAT_SPEED * dt
        next_x = enemy.x + enemy.dir * step
        if next_x < enemy.lo or next_x > enemy.hi:
            enemy.dir = -enemy.dir
            next_x = enemy.x + enemy.dir * step
        enemy.x = next_x
        enemy.timer += dt
        enemy.y = spawn_y + BAT_BOB_AMPLITUDE * math.sin(
            enemy.timer * math.tau * BAT_BOB_HZ
        )

    def _advance_beetle(self, enemy: _Enemy, dt: float) -> None:
        """Alternate a readable crouch with a short, fast ground charge."""
        if enemy.timer > 0.0:
            enemy.timer -= dt
            if enemy.timer <= _TIMER_EPSILON:
                enemy.timer = -BEETLE_CHARGE_S
            return
        self._advance_ground_patrol(enemy, dt, BEETLE_CHARGE_SPEED)
        enemy.timer += dt
        if enemy.timer >= -_TIMER_EPSILON:
            enemy.timer = BEETLE_PAUSE_S

    def _collect_coins(self, events: list[PlatformerEvent]) -> None:
        coins = self._level.coins
        i = self._coin_cursor
        while i < len(coins) and self._coin_taken[coins[i].second]:
            i += 1  # the collected prefix never needs rescanning
        self._coin_cursor = i
        runner_left, runner_right = self._runner_x, self._runner_x + RUNNER_W
        runner_top, runner_bottom = self._runner_y, self._runner_y + RUNNER_H
        for j in range(i, len(coins)):
            coin = coins[j]
            if self._coin_taken[coin.second]:
                continue
            if abs(coin.x - self._runner_x) >= 8.0:              # cheap prefilter
                continue
            if (
                runner_left <= coin.x + COIN_SIZE
                and runner_right >= coin.x
                and runner_top <= coin.y + COIN_SIZE
                and runner_bottom >= coin.y
            ):
                self._coin_taken[coin.second] = True
                self._coins += 1
                events.append(CoinCollected(coin.second, self._coins))

    def _enemy_contact(self, events: list[PlatformerEvent], dt: float) -> None:
        runner_left, runner_right = self._runner_x, self._runner_x + RUNNER_W
        runner_top, runner_bottom = self._runner_y, self._runner_y + RUNNER_H
        for enemy in self._enemies:
            if not enemy.alive:
                continue
            enemy_left, enemy_right = enemy.x, enemy.x + ENEMY_SIZE
            enemy_top, enemy_bottom = enemy.y, enemy.y + ENEMY_SIZE
            if not (
                runner_left <= enemy_right
                and runner_right >= enemy_left
                and runner_top <= enemy_bottom
                and runner_bottom >= enemy_top
            ):
                continue
            if self._runner_vy > 0.0 and (runner_bottom - enemy_top) <= (
                STOMP_TOLERANCE + self._runner_vy * dt
            ):
                enemy.alive = False
                self._runner_vy = -STOMP_BOUNCE_SPEED
                events.append(EnemyStomped(enemy.x))
            else:
                events.append(self._die("enemy"))
                return

    def _reach_flag(self) -> FlagReached:
        """The atomic flag tick (spec section 2): world increments, the event
        carries the POST-increment world, and the next level is already
        installed when this tick's frame renders."""
        self._world_m += 1
        if self._world_m == 60:
            self._world_m = 0
            self._world_h = (self._world_h + 1) % 24
        self._level = build_level(
            level_seed(self._session_seed, self._world_h, self._world_m),
            castle=(self._world_m == 59),
            biome=biome_for_world(
                self._world_h, self._world_m, castle=(self._world_m == 59)
            ),
        )
        self._install_level(0)                      # coins reset, spawn at level start
        self._scroll_timer = SCROLL_IN_S
        return FlagReached(self._world_h, self._world_m)
