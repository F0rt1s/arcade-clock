"""Maze Muncher simulation: `tick(inputs, dt)` is the only mutator.

Same integrity shape as Pong: the state view is allocated once and is
read-only, events leave through the return value, and no wall clock is
ever read. Four controllers in a fixed order — 0 muncher, 1 chaser,
2 ambusher, 3 patroller — each speaking one frozen `MazeInput`, and the
sim owns every speed, so no input can teleport anything.

Movement is the heart of this module. Entities are POINTS on corridor
centerlines (a 5x5 sprite would not fit a 4 px corridor), moved
center-to-center by a swept loop that visits every center crossed in the
tick. That is what makes a 2-second tick and sixty 1/30-second ticks land
in the same place, and it is why the tunnel — one ordinary 4 px edge
between the two mouths — costs exactly one crossing.

The centers and directed edges each entity crosses are recorded per tick;
pickups, contacts and ghost modes are resolved from that record.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

from arcade_clock.games.maze_muncher.maze import (
    DOT_COUNT,
    DOT_SURPLUS,
    dots_on_board_target,
    PEN_DOOR,
    PEN_INTERIOR,
    PEN_TILES,
    TILE_COLS,
    TUNNEL_EAST,
    TUNNEL_WEST,
    Maze,
    Tile,
    bfs_dist,
    generate_maze,
    without as _without,
)

TILE_PX = 4.0
PLAYFIELD_TOP = 8.0

# Spec §5's speeds. The muncher's 3 tiles/s is what makes the minute
# AFFORDABLE: dots are seconds, so a level's 59 ordinary dots have to be
# walked inside the minute, and a shortest-tour router needs 105-133 edges
# to collect them on real layouts. At the original 8 px/s the minute
# afforded 118 edges — over-subscribed for any controller, whatever its
# routing — and at 12 px/s it affords 177.
# The tick the frame grid is defined against — the registry pins 30 fps
# (spec §5), and `EDGE_S` and the speed quantization below are both stated
# in it. It is NOT the `dt` a tick is called with: a caller that passes a
# different one still gets correct motion, just off the grid, which is the
# same latitude every other estimate in this game has.
_DT_NOMINAL = 1.0 / 30.0
MUNCHER_SPEED = 12.0
# THE MUNCHER RUNS FASTER WHEN IT IS BEHIND THE CLOCK (a USER DESIGN RULING,
# from the user's question "what are our options to finish a game on time? A
# little bit cheating is allowed, we are building a clock not a game").
# Rubber banding, and genre-authentic: the arcade original varies its speeds
# by level and by state.
#
# THE BASE IS STILL THE PLANNER'S ONLY UNIT. `EDGE_S` below is derived from
# `MUNCHER_SPEED` and nothing else, so every estimate in `planner.py` is
# made at 12 px/s whatever the sim is doing. That is safe in one direction
# and unsafe in the other, so the gate in `_muncher_speed` is load-bearing
# rather than a nicety — see it for the never-early argument.
# THE BOOST IS QUANTIZED TO THE FRAME GRID, and that is not a refinement —
# it is the difference between this working and destroying the minute. An
# edge must take a WHOLE number of ticks, so the only speeds available are
# `TILE_PX / (ticks * DT)` = `120 / ticks`:
#
#     10 ticks -> 12.00 px/s   the base
#      9 ticks -> 13.33 px/s   +11%
#      8 ticks -> 15.00 px/s   +25%
#      7 ticks -> 17.14 px/s   +43%
#
# WHAT GOES WRONG OFF THE GRID, measured before this was quantized: at an
# arbitrary 14 px/s an arrival lands PART WAY THROUGH a tick with distance
# still to spend, so `_move` runs on, calls `_depart` for the next edge, and
# commits the muncher to it using the latch from the PREVIOUS center — a
# tick before the controller has seen the arrival at all. `seq` is the
# controller's decision key, so it then re-decides every tick, and the
# muncher settles into a two-tick vibration against one center: 942 center
# crossings in a minute against 190 edges of actual travel, dots at `:59`
# falling 54.5 -> 49.7 on average and drift reaching -29.
#
# On the grid an arrival exhausts the tick's distance EXACTLY, `_move`
# returns, and the controller sees every center before anything is chosen
# for it — which is the same property `EDGE_S == 10 * DT` was buying all
# along, now stated as a rule instead of a coincidence of one constant.
_EDGE_TICKS_BASE = 10
_EDGE_TICKS_MIN = 8              # the cap; A/B'd, see the table in §5
# Debt is `floor(elapsed) - dots_eaten`, the same subtraction the drift
# metric reports. One dot down is ordinary — a dot is only ever eaten at a
# center, so the count lags the clock by up to an edge just by walking — so
# the boost starts past that and reaches the cap at six.
_SPEED_DEBT_FREE = 1
_SPEED_DEBT_FULL = 6
GHOST_SPEED = 9.0
FRIGHT_SPEED = 5.0
EYES_SPEED = 16.0
# One 4 px edge at muncher speed — the unit every pacing estimate counts in.
# Derived, not written down, because the whole point of it is that it IS
# the muncher's edge; and frame-aligned by choice: 4/12 s is exactly ten
# ticks at the 30 fps the registry pins, so an arrival lands ON a center
# instead of a sliver past one.
EDGE_S = TILE_PX / MUNCHER_SPEED
BUILD_S = 1.0
# The LEVEL COMPLETE beat (a USER DESIGN RULING from the visual check): the
# cleared maze holds the screen for this long before its successor builds,
# walls strobing and the counter reading 60. It is sim state rather than a
# renderer flourish so the renderer stays a pure state -> pixels map, and it
# is the NEW minute's own time — the clear advances the level first, so the
# strobe is already showing the minute it just delivered the boundary for.
#
# It costs the NEXT minute 0.7 s of walking time, and that cost was measured
# rather than argued about before keeping it: only a minute that follows a
# DELIVERED one pays it at all — a fresh session never celebrates (there is
# no cleared maze behind it) and an hour delivery swaps the session — which
# is 5 of the §12 corpus's 432 minutes. Trimming the beat could not move a
# delivery rate; overlapping it with the build would mean two mazes live at
# once, for 0.7 s.
CLEAR_S = 0.7
# TWENTY seconds of fright, and the frenzy is exactly one fright long (a
# USER DESIGN CHANGE, in the user's own words: "the frenzy only has 10
# seconds to find a pellet and hunt the ghosts. This sometimes is not
# enough, lets start the frenzy at :40 and give muncher 20 seconds").
FRIGHT_S = 20.0
# ...and the warning blink scales with it: the last three seconds rather
# than the last two of ten, so it still reads as "this is ending" at the
# same glance-able fraction of the window.
FRIGHT_BLINK_S = 3.0
CAUGHT_FREEZE_S = 0.5
# TEN seconds in the pen for an eaten ghost (the same ruling: "Ghost eaten
# should only respawn after 10 seconds"). Half a frenzy, so a ghost caught
# early is gone for a third of it and one caught late does not come back at
# all — the escalating emptiness that buys is the point, not a side effect.
RESPAWN_S = 10.0

# The minute a level is paced to: one dot a second, dot 60 on the boundary.
_MINUTE_S = 60.0
# The rampage timeline of spec §5, in seconds INTO the rampage, and it is
# EVERY minute's (as ruled from the visual check): the pellet opens it at
# `:40` — the rampage is exactly one fright long, and a fright is twenty
# seconds now (the user's change) — and the canonical hunts land at u = 6.0
# and 12.0. Those marks are the old 3.0/6.0 kept at the same FRACTIONS of
# the window (30% and 60%), because what they encode is "early in the hunt"
# and "half way through it" rather than any particular second. They are a
# CONSTRUCTION, not a prediction: `_start_mid_rampage` uses them to build a
# plausible mid-rampage state, while live play hunts whatever the latched
# plan finds catchable. There is no scheduled dot inside the window (as
# ruled): the dots simply keep arriving at one a second, the last of them
# inside the fright.
_RAMPAGE_START_S = _MINUTE_S - FRIGHT_S
_HUNT_S: tuple[float, ...] = (6.0, 12.0)
# A seeded ghost opens the session at least this far from the muncher: near
# enough to be a threat, never near enough to have already caught it.
_GHOST_SEED_EDGES = 4
_SEED_ATTEMPTS = 64

# The x span the tunnel wraps through: the playfield is exactly the grid.
_WRAP_X = TILE_COLS * TILE_PX
# Every 2 px of travel flips the ordinary movement animation. The renderer
# supplies the final-dot hold's time-driven anticipation chomp separately.
_ANIM_PX = 2.0

ENTITY_COUNT = 4

OUTCOME_MAZE_CLEAR = "maze_clear"

# Counting a timer down by dt accumulates rounding dust: 30 subtractions of
# 1/30 leave ~2e-16 rather than 0.0. Treat anything under this as expired, so
# a phase of N*dt always ends on tick N instead of one tick late.
_TIMER_EPSILON = 1e-9
# The same dust in pixels: ten 0.4 px steps leave a sliver rather than 0.
# Anything under this counts as ARRIVAL, so a center exactly N ticks away is
# crossed on tick N — the swept loop's determinism rests on it. It is also
# the tolerance the CONTROLLERS read a position with (`offset_step` below,
# and everything built on it): the sim's arrival rule and "is it on the
# center" are the same question asked from two sides, so they are one
# number and it lives here, where the arriving happens.
_DISTANCE_EPSILON = 1e-9

Phase = Literal["clearing", "building", "play"]


class Direction(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


# Screen coordinates: y grows DOWNWARD, so north is -1.
DELTA: dict[Direction, tuple[int, int]] = {
    Direction.NORTH: (0, -1),
    Direction.EAST: (1, 0),
    Direction.SOUTH: (0, 1),
    Direction.WEST: (-1, 0),
}

# DELTA read backwards, and the two tables everything else about direction
# is built from. Both are DERIVED rather than written out: a literal
# `_OPPOSITE` is a second statement of what `DELTA` already says, and the
# two used to be written once each in this module and in `ai.py`.
_BY_STEP: dict[tuple[int, int], Direction] = {
    step: direction for direction, step in DELTA.items()
}
_OPPOSITE: dict[Direction, Direction] = {
    direction: _BY_STEP[(-dx, -dy)] for direction, (dx, dy) in DELTA.items()
}

# Px/s by ghost mode. A frightened ghost is slower than the muncher (that
# differential is what the rampage's catches are made of), eyes are twice
# its speed, and a respawning ghost waits where it stands.
_GHOST_SPEED_BY_MODE: dict[str, float] = {
    "normal": GHOST_SPEED,
    "frightened": FRIGHT_SPEED,
    "eyes": EYES_SPEED,
    "respawning": 0.0,
}

# Where the ghosts wait while the maze builds — in the pen, behind the door.
_GHOST_BUILD: tuple[Tile, ...] = (PEN_INTERIOR[0], PEN_INTERIOR[1], PEN_DOOR[1])
# ...and where the build leaves them when play starts (spec §5): the two
# hunters abreast just north of the pen, the patroller still on the door,
# from which it files out over its first play ticks.
_GHOST_START: tuple[tuple[Tile, Direction], ...] = (
    ((7, 5), Direction.WEST),
    ((8, 5), Direction.EAST),
    (PEN_DOOR[1], Direction.NORTH),
)


@dataclass(frozen=True)
class MazeInput:
    """One controller's desire for one tick.

    A turn toward a wall is a legal desire: it latches and applies at the
    next center where it is legal. `hold` stops the entity at the next
    center (immediately if it is already on one) and any later turn
    releases it — that is what makes idling, waiting and guarding total
    through legal inputs alone.
    """

    turn: Direction | None = None
    hold: bool = False


@dataclass(frozen=True)
class DotEaten:
    count: int


@dataclass(frozen=True)
class PelletEaten:
    pass


@dataclass(frozen=True)
class GhostEaten:
    ghost: int


@dataclass(frozen=True)
class MuncherCaught:
    pass


@dataclass(frozen=True)
class MazeCleared:
    """The level that was CLEARED, not the one that follows it."""

    level_h: int
    level_m: int


MazeMuncherEvent = DotEaten | PelletEaten | GhostEaten | MuncherCaught | MazeCleared


def tile_center(tile: Tile) -> tuple[float, float]:
    """The continuous center of a tile — where every entity's path runs."""
    tx, ty = tile
    return (TILE_PX * tx + TILE_PX / 2, PLAYFIELD_TOP + TILE_PX * ty + TILE_PX / 2)


def tile_of(x: float, y: float) -> Tile:
    """The tile containing a point: tile (tx, ty) spans [4tx, 4tx+4)."""
    return (int(x // TILE_PX), int((y - PLAYFIELD_TOP) // TILE_PX))


def _sign(value: float) -> int:
    return 1 if value > 0.0 else -1


def offset_step(state: MazeState, entity: int) -> tuple[int, int] | None:
    """Which way this entity sits off its geometric tile's center, as a unit
    step — or None when it is standing exactly ON the center.

    THE reading that decides which center a decision belongs to, and it is
    written once because two copies drifting would mean the muncher and the
    planner disagreeing about which half of an edge it is on. Entities are
    points on centerlines, so exactly one axis is nonzero and it points
    along a real edge: the one being walked, or the one just walked once
    `tile_of` has flipped to the far tile past the halfway mark.

    The dust bound is the sim's own arrival tolerance — see
    `_DISTANCE_EPSILON`. Anything inside it is a center, here and in the
    movement loop alike.
    """
    center_x, center_y = tile_center(state.tile(entity))
    dx, dy = state.x(entity) - center_x, state.y(entity) - center_y
    if abs(dx) <= _DISTANCE_EPSILON and abs(dy) <= _DISTANCE_EPSILON:
        return None
    return (_sign(dx), 0) if abs(dx) > abs(dy) else (0, _sign(dy))


def _wrapped_x(x: float) -> float:
    """`x` brought back inside the playfield, seam and all.

    The modulo alone is NOT enough, and the gap it leaves is a real crash.
    Python's float `%` takes the divisor's sign and then rounds the exact
    result to the nearest representable double — so a value a hair BELOW
    zero, which is what a westward glide through the seam produces once the
    sweep's dust has accumulated, has a true remainder a hair below
    `_WRAP_X`, and the doubles near 64.0 are 7.1e-15 apart: anything closer
    than that rounds UP to `_WRAP_X` itself. `(-1e-16) % 64.0` is `64.0`,
    not `63.999...`.

    One pixel column past the east wall is column 16, which is a tile of no
    maze — `tile_of` hands back `(16, TUNNEL_ROW)` and the next graph lookup
    on it raises `KeyError`, in whichever of the controllers, the ghost
    drivers or the renderer reads the position first. Seen with the muncher
    merely HELD: seed 23, ordinal 845, `elapsed_s=40.0`, ghost 1, t ~ 14.1 s.

    So the wrap is closed at the TOP as well as the bottom: `_WRAP_X` and
    0.0 name the same column of the world, and this returns the one that is
    inside the grid.
    """
    wrapped = x % _WRAP_X
    return 0.0 if wrapped >= _WRAP_X else wrapped


def _neighbor(
    tile: Tile, direction: Direction, graph: dict[Tile, tuple[Tile, ...]]
) -> Tile | None:
    """The center one edge away in `direction`, or None when a wall blocks.

    The tunnel is one ordinary edge between the two mouths, so heading west
    off (0, 7) leads to (15, 7) — 4 px of screen away through the seam, not
    fifteen tiles across the board.
    """
    neighbors = graph.get(tile, ())
    if tile == TUNNEL_WEST and direction is Direction.WEST:
        return TUNNEL_EAST if TUNNEL_EAST in neighbors else None
    if tile == TUNNEL_EAST and direction is Direction.EAST:
        return TUNNEL_WEST if TUNNEL_WEST in neighbors else None
    dx, dy = DELTA[direction]
    step = (tile[0] + dx, tile[1] + dy)
    return step if step in neighbors else None


def _speed_of(entity: int, actor: _Actor, muncher_speed: float) -> float:
    """Px/s for this entity — the muncher's, and a ghost's by mode.

    A frozen muncher and a waiting ghost are speed 0 rather than a special
    case in the swept loop: no distance means no crossings, so the record
    they leave behind is honestly empty.
    """
    if entity == 0:
        return 0.0 if actor.mode == "caught_freeze" else muncher_speed
    return _GHOST_SPEED_BY_MODE[actor.mode]


def _accepts_input(entity: int, actor: _Actor) -> bool:
    """False wherever the SIM is driving instead of the controller: a
    muncher in its caught freeze, and eyes or a respawning ghost, whose
    route home and wait are scripted (spec §5)."""
    if entity == 0:
        return actor.mode == "active"
    return actor.mode in ("normal", "frightened")


def _exit_only(ggraph: dict[Tile, tuple[Tile, ...]]) -> dict[Tile, tuple[Tile, ...]]:
    """The ghost graph with the pen door one-way (spec §3).

    Only edges leading INTO the pen from outside are dropped, so a ghost
    that starts inside still files out and its door tiles stay nodes; the
    return trip belongs to eyes, which walk the unrestricted graph.
    """
    return {
        tile: tuple(n for n in neighbors if n not in PEN_TILES or tile in PEN_TILES)
        for tile, neighbors in ggraph.items()
    }


def _pen_distance(ggraph: dict[Tile, tuple[Tile, ...]]) -> dict[Tile, int]:
    """Edges to the NEAREST pen interior tile — the eyes' entire route plan.

    Greedy descent of this map is a shortest path by construction, so a
    returning ghost needs no stored waypoints and no search per departure.
    """
    maps = [bfs_dist(ggraph, tile) for tile in PEN_INTERIOR]
    return {
        tile: min(reach[tile] for reach in maps if tile in reach)
        for tile in ggraph
        if any(tile in reach for reach in maps)
    }


def heading_to(tile: Tile, target: Tile) -> Direction:
    """The heading that walks the graph edge `tile -> target`.

    `_neighbor` read backwards, and the exact inverse of it: x is WRAPPED,
    so the tunnel edge answers WEST out of the west mouth rather than the
    fourteen tiles east its coordinates suggest. Total on real graph
    neighbours, which is the only thing it is ever asked about — the
    controllers ask it of a neighbour they just read out of a graph.

    One spelling for the whole game. `ai.py` and `planner.py` used to carry
    a copy each (`_direction_to`, `_step`), which is one rule with three
    places to drift apart in.
    """
    half = TILE_COLS // 2
    return _BY_STEP[
        (((target[0] - tile[0] + half) % TILE_COLS) - half, target[1] - tile[1])
    ]


def _descend(
    graph: dict[Tile, tuple[Tile, ...]], src: Tile, dist: dict[Tile, int]
) -> list[Tile]:
    """The steps of one shortest walk from `src` down `dist` to its source.

    Ties break by tile order, so a replay walks the same corridor twice.
    """
    walk: list[Tile] = []
    tile = src
    while dist[tile] > 0:
        tile = min((n for n in graph[tile] if n in dist), key=lambda n: (dist[n], n))
        walk.append(tile)
    return walk


def _aim(
    graph: dict[Tile, tuple[Tile, ...]], src: Tile, pool: set[Tile], hidden: set[Tile]
) -> tuple[dict[Tile, tuple[Tile, ...]], Tile]:
    """The nearest tile of `pool` and the graph to walk to it by.

    `hidden` is routed AROUND — the trail's way of leaving a dot for later
    rather than eating it in passing. Hiding tiles can cut a corridor,
    though, so a pool that becomes unreachable is aimed at on the open
    graph instead: an awkward dot eaten early beats one never eaten.
    """
    for candidate in (_without(graph, hidden), graph):
        reach = bfs_dist(candidate, src)
        targets = [tile for tile in pool if tile in reach]
        if targets:
            return candidate, min(targets, key=lambda tile: (reach[tile], tile))
    raise AssertionError(f"no dot of {sorted(pool)} is reachable from {src}")


def _place_along(
    actor: _Actor,
    route: tuple[Tile, ...],
    travelled: float,
    mode: str,
    graph: dict[Tile, tuple[Tile, ...]],
) -> None:
    """Set `actor` down `travelled` px along `route`, mid-edge and all.

    Reconstruction's one geometric primitive: whole edges pick the tile and
    the remainder is walked with the same `glide` a tick would use, so the
    actor lands in exactly the shape a played one would be in. Running out
    of route parks it on the last center rather than past it.
    """
    edges = len(route) - 1
    assert edges >= 1, "a route to be placed along needs an edge to face down"
    steps = min(int(travelled // TILE_PX), edges)
    ahead = route[steps + 1] if steps < edges else None
    if ahead is None:
        # Out of route: parked on its last center, still facing the way it came.
        behind = route[steps - 1]
        actor.place(route[steps], heading_to(behind, route[steps]), mode)
        return
    actor.place(route[steps], heading_to(route[steps], ahead), mode)
    left = travelled - steps * TILE_PX
    if left > 0.0:
        actor.next_tile = ahead
        actor.dist_left = TILE_PX
        actor.glide(left)


def _validate(inputs: Sequence[MazeInput]) -> None:
    """Loud and strict: raw ints and `True` are wiring bugs, not turns."""
    if len(inputs) != ENTITY_COUNT:
        raise ValueError(f"expected {ENTITY_COUNT} inputs, got {len(inputs)}")
    for command in inputs:
        if not isinstance(command, MazeInput):
            raise ValueError(f"illegal input: {command!r}")
        if command.turn is not None and not isinstance(command.turn, Direction):
            raise ValueError(f"illegal turn: {command.turn!r}")
        if command.hold and command.turn is not None:
            raise ValueError(f"hold takes no turn: {command!r}")


@dataclass
class _Actor:
    """One entity's movement state, mutated only from within `tick`.

    Between ticks the actor is in exactly one of two shapes: sitting ON
    `tile`'s center (`next_tile is None`), or `dist_left` px short of
    `next_tile`'s center along `heading`, having left `tile`'s center.
    """

    x: float
    y: float
    tile: Tile
    heading: Direction
    mode: str
    next_tile: Tile | None = None
    dist_left: float = 0.0
    # Px/s for the edge IN FLIGHT. Latched at departure so a speed that
    # changes mid-edge cannot leave a fractional number of ticks behind it
    # — see the frame-grid note beside `_EDGE_TICKS_BASE`.
    speed: float = 0.0
    mode_timer: float = 0.0
    latch: Direction | None = None
    hold: bool = False
    seq: int = 0
    distance: float = 0.0

    def place(self, tile: Tile, heading: Direction, mode: str) -> None:
        """Set the actor down on a center, clearing anything in flight."""
        self.x, self.y = tile_center(tile)
        self.tile = tile
        self.heading = heading
        self.mode = mode
        self.next_tile = None
        self.dist_left = 0.0
        self.latch = None
        self.hold = False

    def glide(self, step: float) -> None:
        """Move `step` px along the current edge, short of its far center.

        x wraps because one edge — the tunnel — crosses the seam, so a
        westward step off (0, 7) comes back in at the east wall. `_wrapped_x`
        and not a bare modulo: the bare one can land exactly ON the east
        wall, which is a column outside the grid.
        """
        dx, dy = DELTA[self.heading]
        self.x = _wrapped_x(self.x + dx * step)
        self.y += dy * step
        self.dist_left -= step
        self.distance += step

    def arrive(self, target: Tile) -> tuple[Tile, Tile]:
        """Land exactly on `target`'s center, returning the edge just walked.

        Arrivals SNAP rather than accumulate, so a level's worth of
        floating-point dust can never drift an entity off its centerline.
        """
        edge = (self.tile, target)
        self.distance += self.dist_left
        self.x, self.y = tile_center(target)
        self.tile = target
        self.next_tile = None
        self.dist_left = 0.0
        self.seq += 1
        return edge


def _expired(actor: _Actor, dt: float) -> bool:
    """Has this actor's mode timer run out? Count it down if not.

    The one shape all three of `_advance_timers`' passes are made of, and
    the ORDER inside it is the load-bearing part: the expiry check precedes
    the subtraction, so a timer that ran out mid-`dt` flips its state on the
    FOLLOWING tick and an entity always moves in the state its contacts were
    resolved against. An expiring timer is zeroed rather than left negative,
    because `mode_seconds_remaining` is public and the renderer reads it.
    """
    if actor.mode_timer <= _TIMER_EPSILON:
        actor.mode_timer = 0.0
        return True
    actor.mode_timer -= dt
    return False


class MazeState:
    """Read-only view over a MazeMuncherSim — properties, no setters."""

    __slots__ = ("_sim",)

    def __init__(self, sim: MazeMuncherSim) -> None:
        self._sim = sim

    @property
    def phase(self) -> Phase:
        return self._sim._phase

    @property
    def build_progress(self) -> float:
        """0 at the first build tick, 1 once play has started."""
        return (BUILD_S - self._sim._build_timer) / BUILD_S

    @property
    def clear_progress(self) -> float:
        """0 at the first celebration tick, 1 once the build has started.

        TEST-ONLY, where `build_progress` is not: the renderer draws the
        beat from `phase` and `elapsed_in_level` alone — the strobe is
        phased on the clear's own reset timer — so this exists to let a test
        say where in the beat a state is without reaching into the sim.
        """
        return (CLEAR_S - self._sim._clear_timer) / CLEAR_S

    @property
    def level_h(self) -> int:
        return self._sim._level_h

    @property
    def level_m(self) -> int:
        return self._sim._level_m

    @property
    def minute_ordinal(self) -> int:
        return self._sim._minute_ordinal

    @property
    def maze(self) -> Maze:
        return self._sim._maze

    @property
    def dots_eaten(self) -> int:
        return self._sim._dots_eaten

    @property
    def dots_remaining(self) -> frozenset[Tile]:
        return self._sim._dots_remaining

    @property
    def pellet_alive(self) -> bool:
        return self._sim._pellet_alive

    @property
    def elapsed_in_level(self) -> float:
        return self._sim._elapsed_in_level

    @property
    def tick_seq(self) -> int:
        """How many ticks this session has run — monotonic, never reset.

        The key a per-tick memo needs, and the only honest one there is:
        `id(state)` is constant (one view object per session),
        `elapsed_in_level` COLLIDES (the clear resets it while the maze is
        still the old one, through the whole level-complete beat), and a
        maze id is a minute ordinal. This counts ticks and nothing else, so
        two reads of it are the same world exactly when they are the same
        tick.
        """
        return self._sim._tick_seq

    def _actor(self, entity: int) -> _Actor:
        if not 0 <= entity < ENTITY_COUNT:
            raise IndexError(f"no entity {entity}")
        return self._sim._actors[entity]

    def x(self, entity: int) -> float:
        return self._actor(entity).x

    def y(self, entity: int) -> float:
        return self._actor(entity).y

    def tile(self, entity: int) -> Tile:
        actor = self._actor(entity)
        return tile_of(actor.x, actor.y)

    def heading(self, entity: int) -> Direction:
        return self._actor(entity).heading

    def mode(self, entity: int) -> str:
        return self._actor(entity).mode

    def mode_seconds_remaining(self, entity: int) -> float:
        return max(0.0, self._actor(entity).mode_timer)

    def center_visit_seq(self, entity: int) -> int:
        """Monotonic count of centers crossed — the controllers' latch key."""
        return self._actor(entity).seq

    def anim_frame(self, entity: int) -> int:
        return int(self._actor(entity).distance / _ANIM_PX) % 2

    def is_held(self, entity: int) -> bool:
        """Whether an entity is stationary on a center under a hold input."""
        actor = self._actor(entity)
        return actor.hold and actor.next_tile is None


class MazeMuncherSim:
    def __init__(
        self,
        rng: random.Random,
        *,
        session_seed: int,
        level_h: int,
        level_m: int,
        minute_ordinal: int,
        elapsed_s: float = 0.0,
    ) -> None:
        """`minute_ordinal` is passed in, never derived: the sim never
        touches a calendar. `session_seed` is retained because every
        successor maze is drawn from it as the ordinal advances.

        `elapsed_s` is how far into the minute the session opens. Under the
        build it reconstructs that point of the reveal; past it, the play
        phase is RECONSTRUCTED rather than fast-forwarded — no history is
        simulated, so no historical events exist to emit.
        """
        if elapsed_s < 0.0:
            raise ValueError(f"elapsed_s must not be negative: {elapsed_s!r}")
        building = elapsed_s < BUILD_S
        self._rng = rng
        self._session_seed = session_seed
        self._level_h = level_h
        self._level_m = level_m
        self._minute_ordinal = minute_ordinal
        self._elapsed_in_level = elapsed_s
        self._phase: Phase = "building" if building else "play"
        self._build_timer = BUILD_S - elapsed_s if building else 0.0
        # A STARTUP never celebrates: the minute it would be celebrating was
        # never played here, and there is no cleared maze to strobe. The
        # celebration is reachable only by delivering a boundary, so a cold
        # session's timeline is the build's and then play's, as it always was.
        self._clear_timer = 0.0
        self._load_maze(generate_maze(session_seed, minute_ordinal))
        # Four actors of no fixed abode: the placement rules below set every
        # one of them down — `_place_for_build` here and again after each
        # clear, the startup rules once — rather than duplicating either.
        self._actors = [
            _Actor(0.0, 0.0, self._maze.spawn, Direction.WEST, "active")
            for _ in range(ENTITY_COUNT)
        ]
        # What each entity crossed in the latest movement step, in traversal
        # order: the centers pickups are resolved from, and the directed edges
        # that make a reciprocal swap detectable. Rewritten every time an
        # entity moves, and read only later in that same tick.
        self._crossings: list[list[Tile]] = [[] for _ in range(ENTITY_COUNT)]
        self._traversals: list[list[tuple[Tile, Tile]]] = [
            [] for _ in range(ENTITY_COUNT)
        ]
        self._state = MazeState(self)
        # The successor maze, drawn during the celebration and adopted when
        # the build starts (`_draw_successor`). None outside that beat.
        self._next_maze: Maze | None = None
        # Monotonic tick count, for readers that need "is this the same
        # world I looked at a moment ago" — see `MazeState.tick_seq`.
        self._tick_seq = 0
        if building:
            self._place_for_build()
        else:
            self._start_in_play(elapsed_s)

    @property
    def state(self) -> MazeState:
        return self._state

    def tick(
        self, inputs: Sequence[MazeInput], dt: float
    ) -> tuple[MazeMuncherEvent, ...]:
        """Advance the world one step, in the canonical order of spec §5.

        Build ticks validate their inputs and then discard them: the build
        is scripted, and an input that cannot move anything must still be
        rejected if it is illegal, or a wiring bug would only surface a
        second later.
        """
        _validate(inputs)
        self._tick_seq += 1
        self._elapsed_in_level += dt
        if self._phase == "clearing":
            # Nothing moves and nothing decays: the cast is frozen mid-stride
            # where the sixtieth dot left it, which is the beat — and the
            # renderer holds the pellet's blink still for the same reason.
            # Inputs are still validated above and then discarded, exactly
            # as the build discards them.
            self._draw_successor()  # off the boundary frame; see below
            self._clear_timer -= dt
            if self._clear_timer <= _TIMER_EPSILON:
                self._begin_build()
            return ()
        if self._phase == "building":
            self._build_timer -= dt
            if self._build_timer <= _TIMER_EPSILON:
                self._begin_play()
            return ()
        for entity, (actor, command) in enumerate(zip(self._actors, inputs)):
            if _accepts_input(entity, actor):
                _apply(actor, command)
        self._advance_timers(dt)
        for entity, actor in enumerate(self._actors):
            self._move(entity, actor, dt)
        events, cleared = self._pickups()
        if cleared:
            # Step 5. The old world's contacts die with it: a catch resolved
            # against a maze that no longer exists could only contradict the
            # reset that just happened. The payload names what was CLEARED,
            # because the state behind it already shows what follows.
            events += (MazeCleared(self._level_h, self._level_m),)
            self._begin_clearing()
            return events
        # AFTER the pickups, so the thinning answers what was just eaten,
        # and never on the clearing frame — the beat is a photograph.
        self._vanish_surplus()
        return events + self._contacts()

    def _load_maze(self, maze: Maze) -> None:
        """Adopt a maze and everything derived from it."""
        self._maze = maze
        self._ghost_graph = _exit_only(maze.ggraph)
        self._pen_dist = _pen_distance(maze.ggraph)
        self._dots_remaining = maze.dots
        self._dots_eaten = 0
        self._pellet_alive = True

    def _place_for_build(self) -> None:
        """Build placement (spec §5): the muncher waits on its spawn center
        while the walls reveal, the ghosts wait inside the pen. The muncher
        faces west — the genre's opening heading — so it rolls the moment
        play starts unless a wall or a `hold` says otherwise."""
        self._actors[0].place(self._maze.spawn, Direction.WEST, "active")
        for entity, tile in enumerate(_GHOST_BUILD, start=1):
            self._actors[entity].place(tile, Direction.NORTH, "normal")
        for actor in self._actors:
            actor.mode_timer = 0.0

    def _begin_play(self) -> None:
        """The build timeline's end: the ghosts take the field."""
        self._phase = "play"
        self._build_timer = 0.0
        for entity, (tile, heading) in enumerate(_GHOST_START, start=1):
            self._actors[entity].place(tile, heading, "normal")

    def _start_in_play(self, elapsed_s: float) -> None:
        """Startup past the build (spec §5): the state the minute WOULD be in
        at `elapsed_s`, constructed rather than played.

        Nothing here emits an event — the events of the seconds it stands in
        for never happened, so the first `tick` returns only what that tick
        itself causes.
        """
        if elapsed_s >= _RAMPAGE_START_S:
            self._start_mid_rampage(elapsed_s)
        else:
            self._start_on_trail(elapsed_s)

    def _start_on_trail(self, elapsed_s: float) -> None:
        """The ordinary start: the muncher stands where a walk from spawn
        that ate one dot a second would have left it, and the ghosts are
        seeded out of its reach. The pellet is untouched — it is the
        rampage's to spend."""
        walk, eaten = self._walk_prefix(elapsed_s)
        self._dots_remaining -= set(eaten)
        self._dots_eaten = len(eaten)
        self._actors[0].place(
            walk[-1], heading_to(walk[-2], walk[-1]), "active"
        )
        # A reconstruction has to arrive at a board a LIVE run could have
        # left: same eaten count, same thinning. It cannot reproduce which
        # dots a live muncher would have vanished — that depends on a path
        # this never walked — but it lands on the same COUNT by the same
        # farthest-first rule from where the muncher now stands, which is
        # what every consumer of the board actually reads.
        self._vanish_surplus()
        self._seed_ghosts(range(1, ENTITY_COUNT), "normal")

    def _walk_prefix(
        self, elapsed_s: float
    ) -> tuple[tuple[Tile, ...], tuple[Tile, ...]]:
        """The startup trail: a legal walk from spawn, and the dots it ate.

        Greedy and repeated: walk the shortest route to the NEAREST
        unvisited dot (ties by tile order), eating whatever else that route
        crosses, until `min(floor(elapsed_s), 59)` dots are gone. Two rules
        shape it, and that is now the whole of it:

        - The pellet is cut out of the graph, so the walk can never eat what
          the rampage is made of. §4's reserved-tile reachability validation
          is what keeps every other dot reachable without it.
        - The cap is 59: a startup that had eaten sixty would have delivered
          the minute already.

        MOST OF THIS FUNCTION IS GONE with the boundary (the surplus
        ruling). It used to defer every dot near `final_dot`, route AROUND
        the deferred ones rather than merely not aiming at them, spend its
        last leg on one of them, and lift the whole deferral whenever it
        disconnected a corridor — four interlocking rules whose only job was
        to leave the muncher within walking distance of a boundary fixed at
        generation time. There is no such boundary now: the board is thinned
        toward the muncher, so wherever the trail ends IS where the last dot
        will be. The rules and the bound they fed
        (`_assert_reaches_the_boundary`) are deleted rather than ported.

        The SUPPLY INVARIANT survives and is easier: the loop eats `count`
        dots out of `uneaten` and would spin for ever if it ran short, and
        `uneaten` now holds `DOT_COUNT + DOT_SURPLUS` of them against a
        `count` capped at 59.
        """
        maze = self._maze
        count = min(int(elapsed_s), DOT_COUNT - 1)
        open_graph = _without(maze.mgraph, {maze.pellet})
        uneaten = set(maze.dots) - {maze.pellet}
        walk = [maze.spawn]
        eaten: list[Tile] = []
        while len(eaten) < count:
            here = walk[-1]
            graph, target = _aim(open_graph, here, uneaten, set())
            for tile in _descend(graph, here, bfs_dist(graph, target)):
                walk.append(tile)
                if tile in uneaten:
                    uneaten.discard(tile)
                    eaten.append(tile)
                    if len(eaten) == count:
                        break
        return tuple(walk), tuple(eaten)

    def _start_mid_rampage(self, elapsed_s: float) -> None:
        """Spec §5's rampage point, reconstructed — and every minute has one
        now (as ruled from the visual check), so this is no longer the `:59`
        exception but the second half of every startup.

        The pellet was spent at `:40` and the muncher is
        `u = elapsed - _RAMPAGE_START_S` seconds down the seeded rampage
        route, STILL EATING: the count is `min(floor(elapsed), 59)`, one a
        second, because the whole point of the twenty-second rampage is that
        the counter does not stall while the ghosts are blue. WHICH dots are gone is the startup trail's answer —
        the same greedy walk an ordinary start uses, so a reconstruction
        leaves the same shape of maze behind it — while WHERE the muncher
        stands is the route's.

        The hunt targets are ghosts 1 and 2, caught where the muncher stood
        at `_HUNT_S` — u = 6.0 and 12.0; each is then wherever its eyes have
        got to since
        — still running home, waiting out `RESPAWN_S` in the pen, or back out
        `normal`. Those marks are a CONSTRUCTION of a plausible state, not a
        prediction of live play, which hunts whatever the latched plan finds
        catchable. Everything not yet hunted is frightened with what is left
        of the pellet's twenty seconds, floored at zero so a spent one flips
        `normal` on the next tick rather than lingering a fright it no longer
        has.
        """
        maze = self._maze
        route = maze.rampage_route
        u = elapsed_s - _RAMPAGE_START_S
        self._pellet_alive = False
        _, eaten_dots = self._walk_prefix(elapsed_s)
        eaten = set(eaten_dots)
        self._dots_remaining = maze.dots - eaten
        self._dots_eaten = len(eaten)
        # The whole route is walkable now. It used to be cut short of dot
        # 60's center, whose crossing was the boundary's at any `u` and
        # which the reconstruction was never allowed to stand on; with no
        # designated boundary there is no such center, and §4 validates
        # only that the route holds an edge for `_place_along` to face the
        # muncher down.
        walkable = route
        _place_along(
            self._actors[0], walkable, self._rampage_travel(walkable, u),
            "active", maze.mgraph,
        )
        # Same thinning a live run would have reached by now — see
        # `_start_on_trail` for why the COUNT is what has to agree.
        self._vanish_surplus()
        loose = []
        for entity in range(1, ENTITY_COUNT):
            hunted_at = _HUNT_S[entity - 1] if entity <= len(_HUNT_S) else None
            if hunted_at is not None and u >= hunted_at:
                # Caught where the muncher STOOD at `hunted_at` — the same
                # scheduled position, so a hold puts both catches on one
                # center rather than somewhere the muncher never was.
                stood = self._rampage_travel(walkable, hunted_at)
                caught = walkable[int(stood // TILE_PX)]
                self._place_returning(self._actors[entity], caught, hunted_at, u)
            else:
                loose.append(entity)
        self._seed_ghosts(loose, "frightened", max(FRIGHT_S - u, 0.0))

    def _rampage_travel(self, walkable: tuple[Tile, ...], u: float) -> float:
        """How far down the rampage route the muncher has got at `u` seconds.

        Its own speed, capped by the route's own length. Every clamp this
        used to carry is gone: first the reserved dot 59 (as ruled from the
        visual check), then the boundary itself (the surplus ruling), so
        there is no scheduled center to hold short of at all.
        """
        return min(MUNCHER_SPEED * u, (len(walkable) - 1) * TILE_PX)

    def _place_returning(
        self, actor: _Actor, caught: Tile, hunted_at: float, u: float
    ) -> None:
        """One hunt target, `u - hunted_at` seconds after it was eaten on
        `caught`: eyes on the pen route home, then the wait, then out
        `normal` — the three states the live sim would have walked it
        through, without walking them."""
        home = self._eyes_route(caught)
        since = u - hunted_at
        journey = (len(home) - 1) * TILE_PX / EYES_SPEED
        if since < journey:
            _place_along(actor, home, EYES_SPEED * since, "eyes", self._maze.ggraph)
            return
        waited = since - journey
        done = waited >= RESPAWN_S
        actor.place(home[-1], Direction.NORTH, "normal" if done else "respawning")
        actor.mode_timer = 0.0 if done else RESPAWN_S - waited

    def _eyes_route(self, tile: Tile) -> tuple[Tile, ...]:
        """The route home from `tile`, unrolled: the same greedy descent of
        the pen distance map that `_eyes_turn` walks one center at a time,
        so a reconstructed return lies exactly where a played one would."""
        route = [tile]
        while route[-1] not in PEN_INTERIOR:
            direction = self._eyes_turn(route[-1])
            # The pen map spans the whole ghost graph, so the descent is total.
            assert direction is not None
            step = _neighbor(route[-1], direction, self._maze.ggraph)
            assert step is not None
            route.append(step)
        return tuple(route)

    def _seed_ghosts(
        self, entities: Sequence[int], mode: str, mode_timer: float = 0.0
    ) -> None:
        """Seed ghosts onto the field for a mid-minute start (spec §5).

        Draw order — part of the replay contract: the ghosts named by
        `entities` are seeded in INDEX order, each taking its tile draws and
        then exactly one heading draw from the session rng (a ghost the
        rampage has already accounted for draws nothing). Tiles are
        rejection-sampled from the corridor — the ghost graph minus the pen,
        since a ghost seconds into a minute is out on the field — until one
        lies at least `_GHOST_SEED_EDGES` from the muncher, so the COUNT of
        tile draws is data-dependent (1 to `_SEED_ATTEMPTS`) and is not part
        of the contract. Determinism is untouched by that: the rejections are
        a function of the same layout and rng state, so a replay makes the
        same draws in the same order and lands on the same tile. The heading
        is drawn from the ones legal THERE, so a seeded ghost rolls rather
        than shuffling into a wall.
        """
        pool = [tile for tile in self._ghost_graph if tile not in PEN_TILES]
        # From the muncher's GEOMETRIC tile — the center it is nearest, which
        # is the honest reading when a rampage start leaves it mid-edge.
        reach = bfs_dist(self._maze.ggraph, self._state.tile(0))
        for entity in entities:
            tile = self._seed_tile(pool, reach)
            headings = [
                d for d in Direction
                if _neighbor(tile, d, self._ghost_graph) is not None
            ]
            actor = self._actors[entity]
            actor.place(tile, self._rng.choice(headings), mode)
            actor.mode_timer = mode_timer

    def _seed_tile(self, pool: list[Tile], reach: dict[Tile, int]) -> Tile:
        """One rejection-sampled ghost start, far enough out to be fair."""
        for _ in range(_SEED_ATTEMPTS):
            tile = self._rng.choice(pool)
            if reach[tile] >= _GHOST_SEED_EDGES:
                return tile
        # Every 16x14 layout has corridor this far from anywhere; the bound
        # is only here so a pathological one cannot spin.
        return max(pool, key=lambda tile: (reach[tile], tile))

    def _advance_timers(self, dt: float) -> None:
        """Step 2, in the spec's fixed order: build (above), caught-recovery,
        frightened by ghost index, then respawning by ghost index.

        A timer that ran out mid-`dt` flips its state HERE, on the FOLLOWING
        tick — the expiry check precedes the subtraction — so an entity
        always moves in the state its contacts were resolved against.

        The two ghost passes are kept apart because the spec orders by
        CLASS and then by index; a ghost is only ever in one of them, so
        the order is auditable rather than load-bearing.
        """
        muncher = self._actors[0]
        if muncher.mode == "caught_freeze" and _expired(muncher, dt):
            muncher.mode = "active"
        for actor in self._actors[1:]:
            if actor.mode == "frightened" and _expired(actor, dt):
                actor.mode = "normal"
        for actor in self._actors[1:]:
            if actor.mode == "respawning" and _expired(actor, dt):
                # Out through the door it came home by, facing north.
                actor.place(actor.tile, Direction.NORTH, "normal")

    def _pickups(self) -> tuple[tuple[MazeMuncherEvent, ...], bool]:
        """Step 4: what the muncher crossed, in traversal order.

        Effects land as the crossings are read, and that is what makes them
        CHRONOLOGICAL: a pellet crossed early in a long tick has already
        frightened the ghosts by the time step 6 reads their modes.
        """
        events: list[MazeMuncherEvent] = []
        for tile in self._crossings[0]:
            if tile == self._maze.pellet and self._pellet_alive:
                self._pellet_alive = False
                events.append(PelletEaten())
                self._frighten()
            elif tile in self._dots_remaining:
                self._dots_remaining -= {tile}
                self._dots_eaten += 1
                events.append(DotEaten(self._dots_eaten))
                if self._dots_eaten == DOT_COUNT:
                    # Whatever the sweep had left to cross belongs to a maze
                    # that ends here; the clear is immediate.
                    return tuple(events), True
        return tuple(events), False

    def _frighten(self) -> None:
        """A pellet's effect: it takes the normal ghosts and RESETS the
        frightened ones. Eyes and respawning ghosts are already out of the
        hunt, and a pellet does not put them back into it (spec §5)."""
        for actor in self._actors[1:]:
            if actor.mode in ("normal", "frightened"):
                actor.mode, actor.mode_timer = "frightened", FRIGHT_S

    def _contacts(self) -> tuple[MazeMuncherEvent, ...]:
        """Step 6: frightened ghosts by index, then at most one catch.

        Only a `normal` ghost catches. Eyes share the muncher's tile for the
        tick after they are eaten — counting them would turn every
        `GhostEaten` into a catch one tick later.
        """
        muncher = self._actors[0]
        if muncher.mode == "caught_freeze":
            return ()  # the immunity: no repeat catch while it sits on spawn
        events: list[MazeMuncherEvent] = []
        caught = False
        for entity in range(1, ENTITY_COUNT):
            ghost = self._actors[entity]
            if not self._touching(entity):
                continue
            if ghost.mode == "frightened":
                events.append(GhostEaten(entity))
                self._eat_ghost(ghost)
            elif ghost.mode == "normal":
                caught = True
        if caught:
            events.append(MuncherCaught())
            self._catch_muncher(muncher)
        return tuple(events)

    def _touching(self, entity: int) -> bool:
        """The spec's contact predicate: the same tile at tick end, or one
        edge walked in both directions — which is how two entities that
        passed through each other, tunnel seam included, are caught out."""
        if self._state.tile(0) == self._state.tile(entity):
            return True
        return any((b, a) in self._traversals[entity] for a, b in self._traversals[0])

    def _eat_ghost(self, ghost: _Actor) -> None:
        """Eyes: the sim drives it home from wherever it stands, so the
        latch and hold its controller left behind go with the ghost it
        just lost."""
        ghost.mode, ghost.mode_timer = "eyes", 0.0
        ghost.latch = None
        ghost.hold = False

    def _catch_muncher(self, muncher: _Actor) -> None:
        """Caught recovery (spec §5): back to the spawn center on the
        opening heading with its latch cleared, deaf and untouchable for
        `CAUGHT_FREEZE_S`. The ghosts carry on and the dots stay eaten —
        there are no lives here, only the interruption."""
        muncher.place(self._maze.spawn, Direction.WEST, "caught_freeze")
        muncher.mode_timer = CAUGHT_FREEZE_S

    def _begin_clearing(self) -> None:
        """The clear's first half: the next minute, and a beat to show it.

        The LEVEL is advanced here and the MAZE is not. That split IS the
        celebration: the clock reads the minute just delivered — the display
        predicate's `current`, from the boundary onward — while the screen
        still holds the maze that delivered it, cleared, its counter on 60
        and its walls strobing. The successor is drawn when the beat ends, so
        nothing of the new minute exists to be seen early.

        Midnight needs no calendar — the ordinal and the clock roll over
        together, which is all `23:59 -> 00:00` is.
        """
        total = (self._level_h * 60 + self._level_m + 1) % 1440
        self._level_h, self._level_m = divmod(total, 60)
        self._minute_ordinal += 1
        self._elapsed_in_level = 0.0
        self._phase = "clearing"
        self._clear_timer = CLEAR_S
        self._next_maze = None

    def _draw_successor(self) -> Maze:
        """Generate the next minute's maze — off the boundary frame.

        WHEN this runs is a performance decision and nothing else: the maze
        it returns is a pure function of `(session_seed, minute_ordinal)`
        drawing from its own `Random`, so no session draw order moves and
        the layout is the same one whenever it is asked for.

        The boundary frame was the worst frame in the game (measured 7.20 ms
        against a 400 us median): it resolved the clear, and then generated
        a maze, and then the renderer rebuilt its wall mask over it. The
        celebration is 21 idle ticks long, so the generation moves to the
        FIRST of them — where the frame has nothing else to do — and is
        held until the build begins. `_load_maze` stays exactly where it
        was, so nothing observable moves: the counter still reads 60 and the
        cleared maze is still the one on screen through the whole beat.
        """
        if self._next_maze is None:
            self._next_maze = generate_maze(self._session_seed, self._minute_ordinal)
        return self._next_maze

    def _begin_build(self) -> None:
        """The clear's second half: the successor maze, and its reveal.

        `_draw_successor` here is a lookup and not a generation: the
        clearing branch draws BEFORE it decrements the timer, so even a
        single `dt` spanning the whole celebration has already drawn one.
        The call stays as the belt to that braces — this method is the only
        thing that may adopt a maze, and it should not depend on some other
        branch having run first for its correctness, only for its speed.
        """
        self._clear_timer = 0.0
        self._load_maze(self._draw_successor())
        self._next_maze = None
        self._phase = "building"
        self._build_timer = BUILD_S
        self._place_for_build()

    def _vanish_surplus(self) -> None:
        """Thin the board back to `dots_on_board_target`, FARTHEST FIRST.

        A USER DESIGN CHANGE, in the user's words: "we could start vanishing
        the pellets at the end farthest away from the muncher, so it remains
        satisfying eating the last pellet at 59/00". Farthest-first is what
        makes it invisible — a dot is one pixel on a 64-pixel panel and the
        eye is on the muncher — and it is also what makes the finish work,
        because the dot left standing is always the one nearest to hand.

        Deterministic and replay-safe: graph distance from the muncher's
        tile, ties by tile order, no randomness at all.

        THE GUARD, and it is deliberately two-tiered — a hard exclusion and
        a soft one — because making all of it hard breaks the invariant
        above.

        HARD: the center the muncher is walking TO is never vanished. That
        is the committed move, and a dot evaporating from under it makes the
        muncher visibly abort, which is the one way this reads as broken
        rather than as thinning.

        SOFT: its own tile and the neighbours of where it stands go LAST,
        after every other dot, rather than being excluded. Excluding them
        outright was tried and is wrong: on some layouts two of those tiles
        hold dots at `:59`, nothing else is left to drop, and the board
        sticks at two — which loses the empty-maze finish the whole ruling
        is for (measured: seed 3 of 40). Sorting them last gets the same
        protection wherever there is anything else to spend, and yields
        where the invariant would otherwise break.

        This can never clear the maze and can never strand the minute:
        `dots_eaten` is untouched (only eating moves it, so `MazeCleared`
        cannot fire from here) and the target never returns fewer than the
        `60 - eaten` still owed, which the assertion below holds it to.
        """
        target = dots_on_board_target(self._dots_eaten)
        surplus = len(self._dots_remaining) - target
        if surplus <= 0:
            return
        actor = self._actors[0]
        graph = self._maze.mgraph
        near = {actor.tile} | set(graph.get(actor.tile, ()))
        reach = bfs_dist(graph, actor.tile) if actor.tile in graph else {}
        # Unreachable dots go first — they are the farthest by definition and
        # the muncher has no way to spend them.
        far = sorted(
            (tile for tile in self._dots_remaining if tile != actor.next_tile),
            key=lambda tile: (
                tile in near, -reach.get(tile, len(graph) + 1), tile
            ),
        )
        self._dots_remaining -= frozenset(far[:surplus])
        assert len(self._dots_remaining) >= DOT_COUNT - self._dots_eaten, (
            f"vanished past the minute: {len(self._dots_remaining)} left "
            f"with {self._dots_eaten} eaten"
        )

    def _muncher_speed(self) -> float:
        """Px/s for the muncher: the base, scaled up while it owes the clock.

        THE NEVER-EARLY ARGUMENT, which is why the first clause is a gate
        and not a tuning choice. Every delivery estimate in `planner.py`
        counts in `EDGE_S`, an edge at the BASE speed. A muncher that moved
        faster than the planner assumed would cross its release route in
        less time than `t_rel` said, land before the frame the release
        predicate chose, and clear the maze EARLY — the one failure this
        game is not allowed.

        It cannot happen, because the release route only exists when the
        boundary is the only dot left: `plan_final_approach` returns None
        unless `dots_remaining == {final_dot}` (spec §6), and this method
        returns the base speed in exactly that case. So the crossing whose
        timing the never-early proof rests on is always walked at 12 px/s,
        and the boost only ever applies to walking the planner has made no
        timing promise about.

        Everything else that reads the base speed under-estimates a boosted
        muncher rather than over-estimating it, which is the safe
        direction: `assess` calls a reachable minute unreachable rather
        than the reverse, and `plan_catch` prices a hunt as slower than it
        is. The one reader that is NOT conservative is
        `muncher_could_take`, which the ghosts use to decide whether a tile
        is theirs to cross; it is measured against the `MuncherCaught` gate
        rather than argued about.
        """
        actor = self._actors[0]
        if actor.dist_left > _DISTANCE_EPSILON:
            return actor.speed or MUNCHER_SPEED  # mid-edge: keep this edge's
        actor.speed = self._muncher_speed_at_center()
        return actor.speed

    def _muncher_speed_at_center(self) -> float:
        """The boost itself, chosen once per edge on the center it leaves."""
        if len(self._dots_remaining) <= 1:
            return MUNCHER_SPEED  # the never-early gate, argued above
        debt = int(self._elapsed_in_level) - self._dots_eaten
        if debt <= _SPEED_DEBT_FREE:
            return MUNCHER_SPEED
        over = min(debt, _SPEED_DEBT_FULL) - _SPEED_DEBT_FREE
        span = _SPEED_DEBT_FULL - _SPEED_DEBT_FREE
        # Interpolate in TICKS, not in px/s, and land on a whole one: the
        # grid is the constraint and speed is what falls out of it.
        ticks = _EDGE_TICKS_BASE - round(
            (over / span) * (_EDGE_TICKS_BASE - _EDGE_TICKS_MIN)
        )
        return TILE_PX / (ticks * _DT_NOMINAL)

    def _move(self, entity: int, actor: _Actor, dt: float) -> None:
        """The swept loop: every center crossed this tick, in order.

        Nothing here scales with `dt`, so a large tick is not a special
        case — it simply crosses more centers.
        """
        graph = self._graph_of(entity, actor)
        crossings, traversals = self._crossings[entity], self._traversals[entity]
        # Cleared here, before any reader of them exists: every play tick
        # moves every entity, so the record is always THIS tick's — which is
        # also why a maze change leaves nothing stale behind for the next.
        crossings.clear()
        traversals.clear()
        remaining = _speed_of(entity, actor, self._muncher_speed()) * dt
        while remaining > _DISTANCE_EPSILON:
            target = actor.next_tile
            if target is None:
                if actor.mode == "eyes":
                    actor.latch = self._eyes_turn(actor.tile)
                target = _depart(actor, graph)
                if target is None:
                    return  # held, or nothing legal ahead: stopped ON the center
            if actor.dist_left > remaining + _DISTANCE_EPSILON:
                actor.glide(remaining)
                return
            remaining -= actor.dist_left
            traversals.append(actor.arrive(target))
            crossings.append(target)
            if actor.mode == "eyes" and target in PEN_INTERIOR:
                # Home. Whatever the tick had left to run is dropped, which
                # is what parks it on the center rather than past it.
                actor.mode, actor.mode_timer = "respawning", RESPAWN_S
                return

    def _graph_of(
        self, entity: int, actor: _Actor
    ) -> dict[Tile, tuple[Tile, ...]]:
        """The graph this entity may walk. The muncher's excludes the pen
        entirely; eyes come home THROUGH the door, and every other ghost
        meets it one-way."""
        if entity == 0:
            return self._maze.mgraph
        return self._maze.ggraph if actor.mode == "eyes" else self._ghost_graph

    def _eyes_turn(self, tile: Tile) -> Direction | None:
        """The next step of the scripted return: greedy descent of the pen
        distance map, in `Direction` order so ties resolve the same way
        every replay."""
        best: tuple[int, Direction] | None = None
        for direction in Direction:
            step = _neighbor(tile, direction, self._maze.ggraph)
            if step is None or step not in self._pen_dist:
                continue
            if best is None or self._pen_dist[step] < best[0]:
                best = (self._pen_dist[step], direction)
        return None if best is None else best[1]


def _apply(actor: _Actor, command: MazeInput) -> None:
    """Step 1: update one actor's turn latch and hold.

    A reversal is the genre's one mid-segment turn — the entity flips where
    it stands and heads back down the edge it is on, which is why the latch
    it would otherwise have kept is dropped.
    """
    if command.turn is not None:
        actor.hold = False
        if actor.next_tile is not None and command.turn is _OPPOSITE[actor.heading]:
            actor.tile, actor.next_tile = actor.next_tile, actor.tile
            actor.dist_left = TILE_PX - actor.dist_left
            actor.heading = command.turn
            actor.latch = None
        else:
            actor.latch = command.turn
    elif command.hold:
        actor.hold = True


def _depart(actor: _Actor, graph: dict[Tile, tuple[Tile, ...]]) -> Tile | None:
    """Leave the center the actor sits on, returning the center it aims at.

    None means it stays put: held, or with neither the latched turn nor its
    current heading open. An unusable latch SURVIVES — a turn toward a wall
    is a standing desire until a newer turn supersedes it.
    """
    if actor.hold:
        return None
    target: Tile | None = None
    if actor.latch is not None:
        target = _neighbor(actor.tile, actor.latch, graph)
        if target is not None:
            actor.heading = actor.latch
            actor.latch = None
    if target is None:
        target = _neighbor(actor.tile, actor.heading, graph)
    if target is None:
        return None
    actor.next_tile = target
    actor.dist_left = TILE_PX
    return target
