"""Level generation: seeded chunk assembly with an exact schedule.

Base module of the platformer package: geometry constants and the Level
data live here so sim/planner/ai/render can all import them without
cycles. CRUISE_SPEED lives here (not sim.py) because the schedule
timeline is generation's business; the sim imports and enforces it as
the speed its throttle scales.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import numpy as np

TILE = 4
ROWS = 14                    # 56 px playfield height / 4
FIELD_W = 64
FIELD_H = ROWS * TILE        # 56
CRUISE_SPEED = 24.0          # px/s; 6 tiles/s
RUNNER_W = 4.0
RUNNER_H = 8.0
PATH_SECONDS = 55            # schedule seconds 0..54 map to path positions
HOLD_GAP = 8.0               # hold point sits 2 tiles short of goal contact

_BASE_H = 2                  # base ground: bottom 2 rows solid
_CORRIDOR_H = 3              # the runway corridor's raised ground height (rows)
# ~51 s at cruise, start to hold: a 60 s minute must also fit the 1 s
# scroll-in, the hold-to-contact approach, and the fixed 2 s flag ceremony
# (sim.CEREMONY_S), and still absorb a death (respawn pause + checkpoint
# setback, ~2 s). 96 px below the original 1320 = the ceremony plus that
# recovery reserve, at cruise speed — measured: at -48 px a single death
# still tipped a minute into fallback by 0.13 s.
_TARGET_PATH_PX = 1224.0

Biome = Literal["meadow", "dusk", "frost", "ember"]
EnemyKind = Literal["walker", "hopper", "bat", "beetle"]

_BIOME_CYCLE: tuple[Biome, ...] = ("dusk", "frost", "ember", "meadow")


def biome_for_world(hour: int, minute: int, *, castle: bool = False) -> Biome:
    """Return the minute's deterministic visual world.

    The cycle changes every level and repeats only after all four biomes.
    Castle minutes always use the ember palette so the hour finale reads as
    a fire fortress rather than an ordinary flag level.
    """
    if castle:
        return "ember"
    return _BIOME_CYCLE[(hour * 60 + minute) % len(_BIOME_CYCLE)]


def level_seed(session_seed: int, hour: int, minute: int) -> int:
    """Stable 64-bit mix of (session_seed, world) — splitmix64 finalizer.

    Replaces the superseded HH:MM-derived seed (spec section 9): fully
    determined by the session pair, so the replay contract holds, and
    distinct per level, so no two minutes look alike.
    """
    mask = 0xFFFFFFFFFFFFFFFF
    x = (session_seed ^ (hour * 0x9E3779B97F4A7C15) ^ (minute * 0xBF58476D1CE4E5B9)) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


@dataclass(frozen=True)
class EnemySpawn:
    kind: EnemyKind
    x: float
    y: float
    lo: float   # patrol bounds, px (walker reverses inside [lo, hi])
    hi: float
    variant: int = 0


@dataclass(frozen=True)
class Coin:
    x: float
    y: float
    second: int


@dataclass(frozen=True)
class Level:
    solid: np.ndarray
    width_px: int
    coins: tuple[Coin, ...]
    enemies: tuple[EnemySpawn, ...]
    jump_marks: tuple[float, ...]
    checkpoints: tuple[float, ...]
    spawn_points: tuple[tuple[float, float], ...]  # seconds 0..54
    start_x: float
    start_y: float
    runway_x: float
    corridor_x: float
    hold_x: float
    hold_y: float
    goal_x: float
    goal_contact_x: float
    castle: bool
    biome: Biome


@dataclass(frozen=True)
class _Chunk:
    name: str
    heights: tuple[int, ...]          # solid rows from the bottom, per column; 0 = gap
    platforms: tuple[tuple[int, int], ...] = ()  # extra solid cells (row, col)
    jump_cols: tuple[int, ...] = ()   # grounded take-off, px mark = col*TILE - 3
    coin_cols: tuple[int, ...] = ()   # feet-height coin slots (schedule candidates)
    arc_from: tuple[int, ...] = ()    # jump cols whose parabola carries arc coins
    walker_span: tuple[int, int] | None = None   # (lo_col, hi_col) patrol
    hopper_col: int | None = None
    bat_span: tuple[int, int] | None = None
    beetle_span: tuple[int, int] | None = None


_MIDDLE_CHUNKS = (
    _Chunk("flat", (2,) * 8, coin_cols=(3, 5, 7)),
    _Chunk("gap2", (2, 2, 0, 0, 2, 2, 2), jump_cols=(2,), arc_from=(2,), coin_cols=(5,)),
    _Chunk("gap3", (2, 2, 0, 0, 0, 2, 2, 2), jump_cols=(2,), arc_from=(2,), coin_cols=(6,)),
    _Chunk(
        "stair",
        (2, 2, 4, 4, 4, 2, 2, 2),
        jump_cols=(1, 2),
        coin_cols=(3, 4, 6),
    ),
    _Chunk(
        "hop",
        (2, 2, 0, 0, 0, 2, 2),
        platforms=((ROWS - 4, 3),),
        jump_cols=(2, 4),
        coin_cols=(5,),
        arc_from=(2,),
    ),
    _Chunk("patrol", (2,) * 10, walker_span=(2, 8), coin_cols=(9,)),
    _Chunk("hopper", (2,) * 8, hopper_col=4, coin_cols=(6,)),
    _Chunk(
        "bridge",
        (2, 2, 0, 0, 2, 2, 2, 0, 0, 2, 2),
        jump_cols=(2, 7),
        arc_from=(2, 7),
        coin_cols=(5, 10),
    ),
    _Chunk(
        "terraces",
        (2, 2, 3, 3, 4, 4, 3, 3, 2, 2),
        jump_cols=(1, 2, 3, 4),
        coin_cols=(2, 4, 6, 8),
    ),
    _Chunk("bat_roost", (2,) * 10, bat_span=(2, 8), coin_cols=(5, 9)),
    _Chunk("beetle_run", (2,) * 11, beetle_span=(2, 9), coin_cols=(10,)),
)
_ENTRY = _Chunk("entry", (2,) * 8, coin_cols=(4, 6))
# Runway (spec section 5): 6 patrol cols at base height, then a 1-tile step
# up into a 6-col enemy-free corridor, then the goal column.
_RUNWAY_HEIGHTS = (_BASE_H,) * 6 + (_CORRIDOR_H,) * 7
_RUNWAY_COLS = len(_RUNWAY_HEIGHTS)  # 13


def _has_ground_monster(chunk: _Chunk) -> bool:
    return (
        chunk.walker_span is not None
        or chunk.hopper_col is not None
        or chunk.beetle_span is not None
    )


def _ground_top_row(heights_col: int) -> int:
    return ROWS - heights_col


def build_level(seed: int, *, castle: bool, biome: Biome | None = None) -> Level:
    rng = random.Random(seed)
    # Cosmetic variants must not consume the layout/schedule stream: adding
    # a colour choice must never move coins or alter the playable route for
    # an existing seed.
    variant_rng = random.Random(seed ^ 0x51A7C0DE)
    if biome is None:
        biome = _BIOME_CYCLE[seed % len(_BIOME_CYCLE)]
    if castle:
        biome = "ember"
    chunks: list[_Chunk] = [_ENTRY]
    path_px = len(_ENTRY.heights) * TILE
    runway_px = _RUNWAY_COLS * TILE
    while path_px < _TARGET_PATH_PX - runway_px:
        choices: tuple[_Chunk, ...] = _MIDDLE_CHUNKS
        if _has_ground_monster(chunks[-1]):
            choices = tuple(chunk for chunk in choices if 0 not in chunk.heights)
        chunks.append(rng.choice(choices))
        path_px += len(chunks[-1].heights) * TILE
    chunks.append(
        _Chunk(
            "runway",
            _RUNWAY_HEIGHTS,
        )
    )

    heights: list[int] = []
    jump_marks: list[float] = []
    checkpoints: list[float] = []
    enemies: list[EnemySpawn] = []
    platform_cells: list[tuple[int, int]] = []
    coin_slots: list[tuple[float, float]] = []   # candidates for _schedule's coin placement
    arc_marks: list[float] = []                   # candidates for _schedule's coin placement
    x0_cols = 0
    for i, chunk in enumerate(chunks):
        base = x0_cols
        if i == 0:  # entry chunk: checkpoint at start position
            checkpoints.append(8.0)
        else:
            checkpoints.append(float(base * TILE + TILE))
        for col in chunk.jump_cols:
            jump_marks.append(float((base + col) * TILE - 3))
        for col in chunk.arc_from:
            arc_marks.append(float((base + col) * TILE - 3))
        for row, col in chunk.platforms:
            platform_cells.append((row, base + col))
        for col in chunk.coin_cols:
            top = _ground_top_row(chunk.heights[col])
            coin_slots.append((float((base + col) * TILE + 1), float(top * TILE - 4)))
        if chunk.walker_span is not None:
            lo_c, hi_c = chunk.walker_span
            top = _ground_top_row(2)
            enemies.append(
                EnemySpawn(
                    "walker",
                    x=float((base + (lo_c + hi_c) // 2) * TILE),
                    y=float(top * TILE - 4),
                    lo=float((base + lo_c) * TILE),
                    hi=float((base + hi_c) * TILE),
                    variant=variant_rng.randrange(3),
                )
            )
        if chunk.hopper_col is not None:
            top = _ground_top_row(2)
            enemies.append(
                EnemySpawn(
                    "hopper",
                    x=float((base + chunk.hopper_col) * TILE),
                    y=float(top * TILE - 4),
                    lo=float(base * TILE),
                    hi=float((base + len(chunk.heights)) * TILE),
                    variant=variant_rng.randrange(3),
                )
            )
        if chunk.bat_span is not None:
            lo_c, hi_c = chunk.bat_span
            top = _ground_top_row(2)
            enemies.append(
                EnemySpawn(
                    "bat",
                    x=float((base + (lo_c + hi_c) // 2) * TILE),
                    y=float(top * TILE - 16),
                    lo=float((base + lo_c) * TILE),
                    hi=float((base + hi_c) * TILE),
                    variant=variant_rng.randrange(3),
                )
            )
        if chunk.beetle_span is not None:
            lo_c, hi_c = chunk.beetle_span
            top = _ground_top_row(2)
            enemies.append(
                EnemySpawn(
                    "beetle",
                    x=float((base + (lo_c + hi_c) // 2) * TILE),
                    y=float(top * TILE - 4),
                    lo=float((base + lo_c) * TILE),
                    hi=float((base + hi_c) * TILE),
                    variant=variant_rng.randrange(3),
                )
            )
        heights.extend(chunk.heights)
        x0_cols += len(chunk.heights)

    cols = len(heights)
    solid = np.zeros((ROWS, cols), dtype=bool)
    for c, h in enumerate(heights):
        if h > 0:
            solid[ROWS - h :, c] = True
    for row, col in platform_cells:
        solid[row, col] = True
    solid.setflags(write=False)

    width_px = cols * TILE
    runway_col0 = cols - _RUNWAY_COLS
    runway_x = float(runway_col0 * TILE)
    corridor_x = float((runway_col0 + 6) * TILE)
    goal_x = float((cols - 1) * TILE)
    goal_contact_x = goal_x - RUNNER_W
    hold_x = goal_contact_x - HOLD_GAP
    hold_y = float(_ground_top_row(_CORRIDOR_H) * TILE - RUNNER_H)  # raised corridor
    start_x = 8.0
    start_y = float((ROWS - _BASE_H) * TILE - RUNNER_H)  # 40.0

    coins, spawn_points = _schedule(
        rng, solid, start_x, hold_x, corridor_x, goal_contact_x, coin_slots, arc_marks
    )
    return Level(
        solid=solid,
        width_px=width_px,
        coins=coins,
        enemies=tuple(enemies),
        jump_marks=tuple(jump_marks),
        checkpoints=tuple(checkpoints),
        spawn_points=spawn_points,
        start_x=start_x,
        start_y=start_y,
        runway_x=runway_x,
        corridor_x=corridor_x,
        hold_x=hold_x,
        hold_y=hold_y,
        goal_x=goal_x,
        goal_contact_x=goal_contact_x,
        castle=castle,
        biome=biome,
    )


# The jump parabola under the sim's constants (GRAVITY 150, JUMP 60, full
# throttle): x(t) = 24 t, y(t) = -60 t + 75 t^2 — so dy(0.2) = -9.0 and
# dy(0.4) = -12.0. Arc coins sit ON it so schedule-following traversal
# collects them; test_cruise_traverses_levels_without_death_and_collects_coins
# (tests/test_platformer_ai.py, floor >= 53 of 55) is the pin.
_ARC_POINTS = ((0.20, -9.0), (0.40, -12.0))   # (t, dy) after take-off; dx = 24 t


def _coin_at(cx: float, ground_y: float, second: int) -> Coin:
    """A coin in the runner's feet band above ground level `ground_y` (a
    _grounded_y result) — the one owner of the feet-offset arithmetic."""
    return Coin(cx, ground_y + RUNNER_H - 4.0, second)


def _grounded_y(solid: np.ndarray, x: float) -> float | None:
    # Lower-clamp too: a negative x must not wrap to the level's end columns.
    col = min(max(int(x) // TILE, 0), solid.shape[1] - 1)
    rows = np.flatnonzero(solid[:, col])
    if rows.size == 0:
        return None
    return float(rows[0] * TILE - RUNNER_H)


def _snap_grounded(solid: np.ndarray, x: float) -> tuple[float, float]:
    """Nearest column at or around x whose ground supports a runner."""
    for delta in range(0, 16 * TILE, TILE):
        for cand in (x - delta, x + delta):
            y = _grounded_y(solid, cand)
            if y is not None and y >= 0:
                col = int(cand) // TILE
                return (float(col * TILE), y)  # Align so int(x+2.0)//TILE matches col
    raise AssertionError("no grounded column near schedule position")  # by construction


def _schedule(
    rng: random.Random,
    solid: np.ndarray,
    start_x: float,
    hold_x: float,
    corridor_x: float,
    goal_contact_x: float,
    coin_slots: list[tuple[float, float]],
    arc_marks: list[float],
) -> tuple[tuple[Coin, ...], tuple[tuple[float, float], ...]]:
    span = hold_x - start_x
    # Candidate coin positions: feet-height slots plus two points per arc.
    candidates = sorted(coin_slots)
    for mark in arc_marks:
        for t, dy in _ARC_POINTS:
            gy = _grounded_y(solid, mark)
            if gy is not None:
                candidates.append((mark + 24.0 * t + 3.0, gy + dy))
    candidates.sort()
    coins: list[Coin] = []
    prev_x = start_x - 1.0
    used: set[int] = set()
    limit = corridor_x - 4.0  # Structural bound: reserves space for all pre-corridor coins
    for k in range(PATH_SECONDS):
        ideal = start_x + span * k / PATH_SECONDS
        # Calculate cap that reserves 1px per remaining coin
        cap = limit - float(PATH_SECONDS - 1 - k)
        best, best_d = None, float("inf")
        for i, (cx, cy) in enumerate(candidates):
            if i in used or cx <= prev_x or cx >= cap:
                continue
            d = abs(cx - ideal)
            if d < best_d:
                best, best_d = i, d
        if best is None:  # no free slot ahead: drop one on the ground line
            # Structural placement: guaranteed strictly increasing and under cap
            cx = min(max(prev_x + 1.0, ideal), cap)
            cy_opt = _grounded_y(solid, cx)
            if cy_opt is not None:
                cy = cy_opt
            else:
                cx_alt = cx + 2 * TILE
                if cx_alt <= cap:
                    cy_opt = _grounded_y(solid, cx_alt)
                    if cy_opt is not None:
                        cx = cx_alt
                        cy = cy_opt
                    else:
                        cy = 40.0
                else:
                    cy = 40.0
            coins.append(_coin_at(cx, cy, k))
        else:
            used.add(best)
            cx, cy = candidates[best]
            coins.append(_coin_at(cx, cy, k))
        prev_x = coins[-1].x
    # Corridor coins: seconds 55-58 spaced along the corridor, 59 past hold.
    # Spacing 3.0 keeps all four strictly left of hold_x: the corridor entry
    # to hold spans hold_x - corridor_x = 12 px, and 1 + 3*3 = 10 < 12.
    corridor_top_y = _ground_top_row(_CORRIDOR_H) * TILE - 4.0
    for i, s in enumerate(range(PATH_SECONDS, 59)):
        coins.append(Coin(corridor_x + 1.0 + i * 3.0, corridor_top_y, s))
    coins.append(Coin(goal_contact_x - 2.0, corridor_top_y, 59))
    coins.sort(key=lambda c: c.second)

    spawn_points: list[tuple[float, float]] = []
    for s in range(PATH_SECONDS):
        ideal = start_x + span * s / PATH_SECONDS
        x, y = _snap_grounded(solid, ideal)
        spawn_points.append((x, y))
    return tuple(coins), tuple(spawn_points)


def spawn_for(level: Level, second: int) -> tuple[float, float]:
    """The schedule timeline, total over 0..59 (spec sections 2, 5)."""
    if second >= PATH_SECONDS:
        return (level.hold_x, level.hold_y)
    return level.spawn_points[second]
