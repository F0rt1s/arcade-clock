"""Grid arcade physics. Civil time is accepted only at construction."""
from __future__ import annotations
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from typing import Literal
from arcade_clock.games.dig_dug.levels import LEVELS, Level

JewelKind = Literal["ruby", "emerald", "sapphire", "diamond"]
JEWEL_KINDS: tuple[JewelKind, ...] = ("ruby", "emerald", "sapphire", "diamond")

DT = 1 / 30
COMPLETE = 'dig_complete'
MOVE_TICKS = 6
ROWS = 24
FINAL_ROW = ROWS - 1
SUPPORT_ROW = ROWS - 2
ROCK_ROW = ROWS - 3
PUMP_TICKS = 27
ENCOUNTER_ROWS = (1, 2, 4, 5, 6, 9, 10, 12, 13, 14, 17, 18, 20, 21)
ROCK_WARNING_TICKS = 12
ROCK_FALL_TICKS = 6
ROCK_DELIVERY_TICKS = ROCK_WARNING_TICKS + ROCK_FALL_TICKS

@dataclass(frozen=True)
class DigInput:
    dx: int = 0
    dy: int = 0
    pump: tuple[int, int] = (0, 0)

@dataclass(frozen=True)
class Enemy:
    x: int
    y: int
    dragon: bool
    inflation: int = 0
    stun: int = 0
    alive: bool = True
    credit: int = 0
    patrol: tuple[tuple[int, int], ...] = ()
    patrol_step: int = 0


@dataclass(frozen=True)
class PopBurst:
    x: int
    y: int
    dragon: bool
    age: int = 0

@dataclass(frozen=True)
class Jewel:
    x: int
    y: int
    collected: bool = False
    kind: JewelKind = "diamond"


@dataclass(frozen=True)
class DigEvent:
    kind: str

@dataclass(frozen=True)
class _World:
    hour: int
    minute: int
    seed: int
    frame: int
    x: int
    y: int
    tunnels: int
    enemies: tuple[Enemy, ...]
    trap: int
    camera: float = 0.0
    rock_y: int = ROCK_ROW * 6
    rock_phase: str = 'rest'
    rock_timer: int = 0
    cooldown: int = 0
    pump_cooldown: int = 0
    hose: tuple[int, int] = (0, 0)
    hose_timer: int = 0
    celebration: int = 0
    dust: int = 0
    deaths: int = 0
    jewels: tuple[Jewel, ...] = ()
    bonus_flash: int = 0
    fuse_ticks: int = 0
    level_id: int = 0
    bursts: tuple[PopBurst, ...] = ()

    def dug(self, x: int, y: int) -> bool:
        return bool(self.tunnels & (1 << (y * 10 + x)))


@dataclass(frozen=True)
class DigState:
    """One permanent, read-only view; held references stay current across ticks."""
    _read: Callable[[], _World]

    @property
    def level_id(self) -> int:
        return self._read().level_id

    @property
    def level(self) -> Level:
        return LEVELS[self.level_id]

    @property
    def hour(self) -> int:
        return self._read().hour

    @property
    def minute(self) -> int:
        return self._read().minute

    @property
    def seed(self) -> int:
        return self._read().seed

    @property
    def frame(self) -> int:
        return self._read().frame

    @property
    def x(self) -> int:
        return self._read().x

    @property
    def y(self) -> int:
        return self._read().y

    @property
    def tunnels(self) -> int:
        return self._read().tunnels

    @property
    def enemies(self) -> tuple[Enemy, ...]:
        return self._read().enemies

    @property
    def bursts(self) -> tuple[PopBurst, ...]:
        return self._read().bursts

    @property
    def trap(self) -> int:
        return self._read().trap

    @property
    def camera(self) -> float:
        return self._read().camera

    @property
    def rock_y(self) -> int:
        return self._read().rock_y

    @property
    def rock_phase(self) -> str:
        return self._read().rock_phase

    @property
    def rock_timer(self) -> int:
        return self._read().rock_timer

    @property
    def cooldown(self) -> int:
        return self._read().cooldown

    @property
    def pump_cooldown(self) -> int:
        return self._read().pump_cooldown

    @property
    def hose(self) -> tuple[int, int]:
        return self._read().hose

    @property
    def hose_timer(self) -> int:
        return self._read().hose_timer

    @property
    def celebration(self) -> int:
        return self._read().celebration

    @property
    def dust(self) -> int:
        return self._read().dust

    @property
    def deaths(self) -> int:
        return self._read().deaths

    @property
    def jewels(self) -> tuple[Jewel, ...]:
        return self._read().jewels

    @property
    def bonus(self) -> int:
        return sum(j.collected for j in self.jewels) * 100

    @property
    def bonus_flash(self) -> int:
        return self._read().bonus_flash

    @property
    def fuse_seconds(self) -> float:
        return min(60.0, self._read().fuse_ticks / 30)

    @property
    def points(self) -> int:
        # Pressure credit is permanent even if a monster subsequently deflates.
        # The last dragon's four points belong to its defeat, not the setup stun.
        return sum(e.credit for e in self.enemies[:-1]) + (0 if self.enemies[-1].alive else 4)

    def dug(self, x: int, y: int) -> bool:
        return self._read().dug(x, y)


def layout(hour: int, minute: int, seed: int, elapsed: float, frame: int = 0) -> _World:
    # The final rock lies across the chamber from the last normal encounter.
    # Reaching it is a useful final excavation, not a timed shuttle route.
    level_id = (hour * 60 + minute + 1) % len(LEVELS)
    level = LEVELS[level_id]
    variant = seed + hour * 60 + minute
    trap = 7 if variant % 2 else 2
    enemies = tuple(
        Enemy(1 if (i + variant) % 2 == 0 else 8, row, i % level.dragon_stride == 1,
              alive=i >= math.ceil(elapsed / 4.0),
              credit=4 if i < math.ceil(elapsed / 4.0) else 0)
        for i, row in enumerate(level.rows)
    ) + (Enemy(trap, FINAL_ROW, True),)
    # Narrow galleries, shafts and elbows; no open rooms.
    # Mirror them across the mine and rotate by round.
    shapes = (
        ((0,0),(1,0),(2,0),(1,0)),
        ((0,0),(0,1)),
        ((0,0),(1,0),(1,1),(1,0)),
        ((0,0),(0,1),(1,1),(0,1)),
    )
    roaming = []
    for i, enemy in enumerate(enemies[:-1]):
        inward = 1 if enemy.x < 5 else -1
        vertical = -1 if enemy.y == ROCK_ROW else 1
        route = tuple((enemy.x+dx*inward, enemy.y+dy*vertical)
                      for dx, dy in shapes[(i+variant) % len(shapes)])
        roaming.append(replace(enemy, patrol=route))
    enemies = tuple(roaming) + enemies[-1:]
    tunnels = 1 << 4
    for enemy in enemies:
        tunnels |= 1 << (enemy.y * 10 + enemy.x)
        for cx, cy in enemy.patrol:
            tunnels |= 1 << (cy * 10 + cx)
    if not any(e.alive for e in enemies[:-1]):
        x, y = trap + (1 if trap == 2 else -1), SUPPORT_ROW
    elif elapsed > 0:
        target = next(e for e in enemies if e.alive)
        x, y = target.x, target.y-1
    else:
        x, y = 4, 0
    tunnels |= 1 << (y * 10 + x)
    camera = float(min((ROWS-8)*6, max(0, y*6-18)))
    jewels = tuple(Jewel(jx, jy) for base in (0, 8, 16)
                   for jx, jy in ((4, base+1), (0, base+7)))
    jewels += (Jewel(trap + (1 if trap == 2 else -1), SUPPORT_ROW-1),)
    jewels = tuple(replace(j, kind=JEWEL_KINDS[(i+variant)%4])
                   for i, j in enumerate(jewels))
    return _World(hour, minute, seed, frame, x, y, tunnels, enemies, trap,
                  camera=camera, jewels=jewels, fuse_ticks=int(elapsed*30), level_id=level_id)


def fire_cells(state: DigState | _World, frame: int | None = None) -> tuple[tuple[int, int], ...]:
    """Dragons breathe through open tunnels, never through solid earth."""
    result = []
    frame = state.frame if frame is None else frame
    for i, enemy in enumerate(state.enemies):
        if not enemy.alive or not enemy.dragon or enemy.stun:
            continue
        phase = (frame + i * 31) % 180
        if not 150 <= phase < 168:
            continue
        dx = 1 if (frame // 180 + i) % 2 else -1
        for k in (1, 2):
            x = enemy.x + dx*k
            if not 0 <= x < 10 or not state.dug(x, enemy.y):
                break
            result.append((x, enemy.y))
    level_id = state.level_id
    result.extend(vent_cells(level_id, frame))
    return tuple(result)


def vent_cells(level_id: int, frame: int) -> tuple[tuple[int, int], ...]:
    return tuple((x,y) for x,y in LEVELS[level_id].vents
                 if (frame + y*11) % 180 >= 100)


class DigSim:
    def __init__(self, hour: int, minute: int, seed: int, elapsed_s: float = 0) -> None:
        self._state = layout(hour, minute, seed, elapsed_s)
        self._view = DigState(lambda: self._state)

    @property
    def state(self) -> DigState:
        return self._view

    def tick(self, inputs: Sequence[DigInput], dt: float) -> tuple[DigEvent, ...]:
        if len(inputs) != 1 or not math.isclose(dt, DT, abs_tol=1e-12):
            raise ValueError('Deep Dig needs one input at 30 fps')
        action = inputs[0]
        cardinal = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        if (not isinstance(action, DigInput)
                or type(action.dx) is not int or type(action.dy) is not int
                or not isinstance(action.pump, tuple) or len(action.pump) != 2
                or any(type(value) is not int for value in action.pump)
                or (action.dx, action.dy) not in cardinal or action.pump not in cardinal):
            raise ValueError('Only integer cardinal movement and pumping are legal')
        s = self._state
        level = LEVELS[s.level_id]
        if s.celebration:
            self._state = (replace(layout(s.hour, s.minute, s.seed, 0, s.frame + 1),
                                   fuse_ticks=s.fuse_ticks+1)
                           if s.celebration == 1 else replace(
                               s, celebration=s.celebration-1, frame=s.frame+1,
                               fuse_ticks=s.fuse_ticks+1))
            return ()
        events: list[DigEvent] = []
        bursts = [replace(b, age=b.age+1) for b in s.bursts if b.age < 23]
        x, y, tunnels = s.x, s.y, s.tunnels
        cooldown = max(0, s.cooldown - 1)
        pump_cd = max(0, s.pump_cooldown - 1)
        dust = max(0, s.dust - 1)
        if cooldown == 0 and (action.dx or action.dy):
            nx, ny = x + action.dx, y + action.dy
            if (0 <= nx < 10 and 0 <= ny < ROWS and (nx, ny) not in level.walls
                    and not (nx == s.trap and ny * 6 == s.rock_y)):
                x, y = nx, ny
                if not s.dug(x, y):
                    dust = 6
                tunnels |= 1 << (y * 10 + x)
                cooldown = (12 if (x,y) in level.roots else level.dig_ticks) if not s.dug(x,y) else MOVE_TICKS
        jewels = list(s.jewels)
        bonus_flash = max(0, s.bonus_flash-1)
        if (x, y) != (s.x, s.y):
            for i, jewel in enumerate(jewels):
                if not jewel.collected and (jewel.x, jewel.y) == (x, y):
                    jewels[i] = replace(jewel, collected=True)
                    bonus_flash = 18
                    events.append(DigEvent('jewel'))
        enemies = list(s.enemies)
        hose, hose_timer = s.hose, max(0, s.hose_timer - 1)
        if action.pump != (0, 0):
            hose, hose_timer = action.pump, 2
        if action.pump != (0, 0) and pump_cd == 0:
            hose, hose_timer, pump_cd = action.pump, 6, level.pump_ticks
            for distance in range(1, 4):
                px, py = x + hose[0] * distance, y + hose[1] * distance
                if not (0 <= px < 10 and 0 <= py < ROWS) or not tunnels & (1 << (py * 10 + px)):
                    break
                hit = False
                for i, enemy in enumerate(enemies):
                    if enemy.alive and (enemy.x, enemy.y) == (px, py):
                        n = enemy.inflation + 1
                        enemies[i] = replace(enemy, inflation=n, stun=60, alive=n < 4,
                                             credit=min(4, enemy.credit+1))
                        if n == 4:
                            events.append(DigEvent('pop'))
                            bursts.append(PopBurst(enemy.x, enemy.y, enemy.dragon))
                        hit = True
                if hit:
                    break
        for i, enemy in enumerate(enemies):
            if not enemy.alive:
                continue
            if enemy.stun:
                enemies[i] = replace(
                    enemy,
                    stun=30 if enemy.stun == 1 and enemy.inflation > 1 else enemy.stun-1,
                    inflation=max(0, enemy.inflation-1) if enemy.stun == 1 else enemy.inflation,
                )
            elif i < len(enemies)-1 and (s.frame + i * 7) % level.patrol_ticks == 0:
                # Store progress on the enemy, so pumping pauses its route.
                route = enemy.patrol
                if route:
                    index = enemy.patrol_step % len(route)
                    nx, ny = route[(index+1) % len(route)]
                    if not any(j != i and e.alive and (e.x,e.y) == (nx,ny)
                               for j,e in enumerate(enemies)):
                        enemies[i] = replace(enemy, x=nx, y=ny,
                                             patrol_step=(index+1) % len(route))
        rock_y, phase, timer = s.rock_y, s.rock_phase, s.rock_timer
        if phase == 'rest' and tunnels & (1 << (SUPPORT_ROW * 10 + s.trap)):
            phase, timer = 'shake', ROCK_WARNING_TICKS
        elif phase == 'shake':
            timer -= 1
            if timer == 0:
                phase = 'fall'
        elif phase == 'fall':
            rock_y += 2
            for i, enemy in enumerate(enemies):
                if enemy.alive and enemy.x == s.trap and s.rock_y < enemy.y * 6 <= rock_y:
                    enemies[i] = replace(enemy, alive=False, credit=4)
                    events.append(DigEvent('crush'))
            if rock_y >= FINAL_ROW * 6:
                rock_y, phase = FINAL_ROW * 6, 'land'
        deaths = s.deaths
        collision = any(e.alive and e.stun == 0 and (e.x, e.y) == (x, y) for e in enemies)
        collision |= s.rock_phase == 'fall' and x == s.trap and s.rock_y < y * 6 <= rock_y
        collision |= (x, y) in fire_cells(replace(s, enemies=tuple(enemies), frame=s.frame+1))
        if collision:
            x, y, deaths = 4, (s.y // 8) * 8, deaths + 1
            tunnels |= 1 << (y * 10 + x)
            events.append(DigEvent('respawn'))
        hour, minute, celebration = s.hour, s.minute, 0
        if not any(e.alive for e in enemies):
            total = (hour * 60 + minute + 1) % 1440
            hour, minute, celebration = total // 60, total % 60, 30
            events.append(DigEvent(COMPLETE))
        self._state = _World(hour, minute, s.seed, s.frame+1, x, y, tunnels, tuple(enemies),
                               s.trap, s.camera + max(-1.0, min(1.0, min((ROWS-8)*6, max(0, y*6-18)) - s.camera)),
                               rock_y, phase, timer, cooldown, pump_cd, hose, hose_timer,
                               celebration, dust, deaths, tuple(jewels), bonus_flash, 0 if celebration else s.fuse_ticks+1, s.level_id, tuple(bursts))
        return tuple(events)
