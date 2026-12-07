"""Maze Muncher maze generation: this module exports DATA only.

The tile grid, the two adjacency graphs and their validation live here;
behaviour lives in the sim. Nothing in this module knows that walls
file out on a clear, or that the pen door is one-way — the ghost graph
carries the door as an ordinary undirected edge and the sim applies the
direction rule on top.

Geometry is the 16x14 tile grid of spec §3: tile (tx, ty) with tx
growing east and ty growing south.

THE STREETS ARE ONE BLOCK WIDE (a USER DESIGN RULING, in the user's own
words over a screenshot: "I noticed that the labyrinth sometimes has 2
block wide 'streets'. I think we should mostly aim for 1 block wide
streets"). The rule is the classic Pac-Man property — NO 2x2 SQUARE OF
OPEN TILES anywhere the muncher can stand — and `build_walls` searches
for it rather than hoping for it. It holds absolutely, not mostly: 300
generated layouts, zero exceptions, where the free scan it replaced left
a median of 33 such squares per maze and never once produced a clean one.

The pen's inside and door are the only exception, and only because they
are not corridor. The tunnel mouths need none: the frame walls above and
below `TUNNEL_ROW` close every square that reaches a mouth.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from collections.abc import Collection
from dataclasses import dataclass

log = logging.getLogger("clock.maze_muncher")

Tile = tuple[int, int]
# A (dx, dy) displacement — a motif cell or a step, never a grid position.
Offset = tuple[int, int]

TILE_COLS = 16
TILE_ROWS = 14

TUNNEL_ROW = 7
TUNNEL_WEST: Tile = (0, TUNNEL_ROW)
TUNNEL_EAST: Tile = (TILE_COLS - 1, TUNNEL_ROW)
# The wing tiles either side of a tunnel mouth: dot placement treats them
# as a soft exclusion (spec §4), so name them once here.
TUNNEL_WINGS: tuple[Tile, ...] = (
    (0, TUNNEL_ROW),
    (1, TUNNEL_ROW),
    (TILE_COLS - 2, TUNNEL_ROW),
    (TILE_COLS - 1, TUNNEL_ROW),
)

# Sixty dots are EATEN in a minute — one per second — and that has not
# changed. What changed is how many are on the BOARD (a USER DESIGN CHANGE,
# in the user's words: "if we place more then 60 pellets the muncher
# wouldn't have to travel as far near the end of the turn").
DOT_COUNT = 60
# ...and this many spares are placed beyond them, to be vanished again as
# the minute runs down. See `dots_on_board_target` for the decay and for
# the A/B that chose both numbers.
DOT_SURPLUS = 24
MAX_LAYOUT_ATTEMPTS = 64
# The pinned fallback seed: its single placement pass validates, so the
# exhausted attempt loop always has a maze to ship (spec §4). There is one
# kind of layout to validate now — every minute is a rampage minute.
#
# RE-PINNED for the dot surplus, 20260815 -> 20260816: eighty-four dots on
# a hundred-and-twelve-tile corridor is a much tighter fit than sixty, and
# the old seed no longer places. That tightness is measured rather than
# guessed — 36 of 120 layouts now fail `_place` where almost none did — and
# it costs nothing at the seam that matters, because `generate_maze` simply
# advances the sub-seed: over 300 minutes the worst took FIVE attempts of
# its 64 and none reached the fallback at all.
_FALLBACK_SEED = 20260816
# The dot trim may leave at most this many consecutive undotted corridor
# tiles along a straight run — a longer one reads as a dead stretch.
_MAX_EMPTY_RUN = 2
# THE PELLET'S OLD ANCHOR — 4 to 12 graph edges from `final_dot` — is
# DELETED with the boundary it was measured against; `_place` now draws it
# from the maze's most central quartile and says why there. The A/B that
# chose 4-12 over 4-8 is kept in spec §4 rather than here, because the
# numbers are still the record of a real measurement even though the rule
# they chose is gone.

# col0, row0, col1, row1 — all inclusive.
PEN_RECT = (6, 6, 9, 8)
PEN_INTERIOR: tuple[Tile, Tile] = ((7, 7), (8, 7))
PEN_DOOR: tuple[Tile, Tile] = ((7, 6), (8, 6))
# The tiles the muncher graph has no nodes for, as one set: the pen's inside
# and its door. Built once here, beside the rectangle it comes from, because
# four modules ask the same question of it.
PEN_TILES: frozenset[Tile] = frozenset(PEN_INTERIOR + PEN_DOOR)

_MASK64 = (1 << 64) - 1
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15

# 4-neighbour steps, in the order neighbours are listed in a graph: north,
# south, west, east. Fixed so graph output is reproducible.
_STEPS: tuple[Offset, ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))

# Motif candidates (spec §4): the left half, cols 2..7 x rows 2..11, minus
# the pen rect and its 8-neighbour halo. Ring-1 — the forced corridor ring
# at tx in {1, 14} or ty in {1, 12} — lies outside this box, so no
# placement can ever wall it. That ring is also where the user's 2-wide
# streets came from: it is corridor by construction, so the row inside it
# has to carry wall or the pair reads as one double-width street. The
# fill below is what now guarantees that, and rows 1 and 11 were the two
# worst offenders in the before-measurement (1595 and 1430 squares).
_MOTIF_COLS = range(2, 8)
_MOTIF_ROWS = range(2, 12)


# How fast the surplus decays. `spare = DOT_SURPLUS * (owed / 59) ** k`,
# so k < 1 stays generous late and k > 1 thins early. A/B'd over ten wired
# minutes each and then over a full corpus on the winner; the table is in
# spec §4.
_SURPLUS_DECAY = 1.0


def dots_on_board_target(dots_eaten: int) -> int:
    """How many dots the board should be holding, given how many are eaten.

    THE INVARIANT THIS EXISTS FOR: at 59 eaten it returns exactly 1, so the
    sixtieth dot the muncher eats is the last dot on the board and the maze
    finishes empty. The user asked for that by name — "it remains satisfying
    eating the last pellet at 59/00" — and it is arithmetic here rather than
    a timing hope.

    Keyed on EATEN and never on elapsed time, which is the other half of
    being safe: the muncher must always be able to reach sixty, so the board
    may never hold fewer than the `60 - eaten` it still owes. Keying on the
    clock would thin the board past that whenever the muncher fell behind —
    the exact state the surplus exists to rescue.
    """
    owed = DOT_COUNT - dots_eaten
    if owed <= 1:
        return max(owed, 0)
    spare = DOT_SURPLUS * ((owed - 1) / (DOT_COUNT - 1)) ** _SURPLUS_DECAY
    return owed + int(round(spare))


def mix(session_seed: int, minute_ordinal: int) -> int:
    """The SplitMix64 finalizer over ``seed * gamma + ordinal``.

    Stable across processes and platforms — the replay contract forbids
    Python's salted ``hash()``. This is the finalizer alone, with no
    pre-increment of the state, which is what pins ``mix(0, 0) == 0``.
    """
    z = (session_seed * _GOLDEN_GAMMA + minute_ordinal) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def _rect(width: int, height: int) -> tuple[Offset, ...]:
    return tuple((dx, dy) for dy in range(height) for dx in range(width))


# The motif vocabulary of spec §4, in the order the pair list draws it:
# the six rectangles (1x1, 1x2, 2x1, 1x3, 3x1, 2x2) then the four L-tromino
# orientations. Offsets are relative to the placement anchor.
#
# THE SINGLE TILE IS NEW, and it is what makes the user's no-2x2 rule
# affordable. Under the rule the halo's "at least one tile apart" and the
# rule's "at most one tile apart" meet, so island placement stops being a
# free packing and becomes a tight fit — and without the pillar it is TOO
# tight, since the other nine motifs are all two or three tiles and every
# square then costs at least a domino: exhaustive enumeration finds that
# EXACTLY 158 layouts satisfy the rule, so a maze redrawn every minute
# would visibly cycle. Adding the one-tile pillar — a shape the arcade
# original is full of — takes the same enumeration to 7223, and RAISES the
# corridor budget, because a pillar wastes less wall than a domino where
# one tile was needed: across the whole space the median goes 110 -> 114
# nodes, and across 600 generated mazes 110 -> 112. Measured, both times,
# by walking the whole space rather than sampling it.
MOTIFS: tuple[tuple[Offset, ...], ...] = (
    _rect(1, 1),
    _rect(1, 2),
    _rect(2, 1),
    _rect(1, 3),
    _rect(3, 1),
    _rect(2, 2),
    ((0, 0), (1, 0), (0, 1)),
    ((0, 0), (1, 0), (1, 1)),
    ((0, 0), (0, 1), (1, 1)),
    ((1, 0), (0, 1), (1, 1)),
)


def _pen_block() -> frozenset[Tile]:
    """Every tile of `PEN_RECT`, shell and inside alike."""
    c0, r0, c1, r1 = PEN_RECT
    return frozenset(
        (tx, ty) for tx in range(c0, c1 + 1) for ty in range(r0, r1 + 1)
    )


def _frame_walls() -> frozenset[Tile]:
    """The outer ring minus the two tunnel mouths, plus the pen shell."""
    walls = {
        (tx, ty)
        for tx in range(TILE_COLS)
        for ty in range(TILE_ROWS)
        if tx in (0, TILE_COLS - 1) or ty in (0, TILE_ROWS - 1)
    }
    walls -= {TUNNEL_WEST, TUNNEL_EAST}
    walls |= _pen_block() - PEN_TILES
    return frozenset(walls)


def _candidate_tiles() -> frozenset[Tile]:
    """The tiles a motif may occupy — the left half only, since every
    placement is mirrored into the right one."""
    c0, r0, c1, r1 = PEN_RECT
    return frozenset(
        (tx, ty)
        for tx in _MOTIF_COLS
        for ty in _MOTIF_ROWS
        if not (c0 - 1 <= tx <= c1 + 1 and r0 - 1 <= ty <= r1 + 1)
    )


_FRAME_WALLS = _frame_walls()
_CANDIDATES = _candidate_tiles()


def _mirror(tile: Tile) -> Tile:
    """The tile's reflection across the vertical seam between cols 7 and 8."""
    tx, ty = tile
    return (TILE_COLS - 1 - tx, ty)


def _neighbors(tile: Tile) -> tuple[Tile, ...]:
    tx, ty = tile
    return tuple((tx + dx, ty + dy) for dx, dy in _STEPS)


def _placement(
    anchor: Tile, motif: tuple[Offset, ...]
) -> frozenset[Tile] | None:
    """The motif at `anchor` UNION its mirror — one atomic placement.

    None when the motif does not fit inside the candidate region; the
    mirror needs no bounds check because the region mirrors with it.
    """
    ax, ay = anchor
    left = {(ax + dx, ay + dy) for dx, dy in motif}
    if not left <= _CANDIDATES:
        return None
    return frozenset(left | {_mirror(tile) for tile in left})


def _open_block(walls: set[Tile]) -> tuple[Tile, ...] | None:
    """The first 2x2 square of open walkable tiles, in row-major order.

    "Open" means the muncher can stand there: not a wall, and not the pen's
    inside or door — those are the rule's only exceptions (spec §4, as
    ruled). The tunnel mouths need none of their own: the frame walls above
    and below `TUNNEL_ROW` sit inside every window that reaches a mouth.

    None means the layout satisfies the user's rule everywhere.
    """
    for ty in range(TILE_ROWS - 1):
        for tx in range(TILE_COLS - 1):
            quad = ((tx, ty), (tx + 1, ty), (tx, ty + 1), (tx + 1, ty + 1))
            if all(t not in walls and t not in PEN_TILES for t in quad):
                return quad
    return None


def _halo_clear(placement: frozenset[Tile], walls: set[Tile]) -> bool:
    """True when no placement tile lies in the 8-neighbourhood of an
    existing wall — an existing island, the frame, or the pen shell.

    The placement is checked as a whole, so its two halves may touch each
    other across the seam: that join forms one island, which is legal.
    """
    for tx, ty in placement:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (tx + dx, ty + dy) in walls:
                    return False
    return True


def _valid(walls: frozenset[Tile]) -> bool:
    """Connectivity and bounded dead-end runs on the muncher graph.

    Spec §4 makes this validation the authority; the halo rule only makes
    a failure rare.
    """
    graph = muncher_graph(walls)
    if not graph:
        return False
    return connected(graph, next(iter(graph))) and dead_end_runs_ok(graph)


# Every placement the vocabulary can make, built once: the anchor list and
# `MOTIFS` are both fixed, so a pair either fits the candidate region or
# never will. Indexed by the tiles it covers, because the search below only
# ever asks "what could wall THIS tile".
_PLACEMENTS: tuple[frozenset[Tile], ...] = tuple(
    placement
    for placement in (
        _placement(anchor, motif)
        for anchor in sorted(_CANDIDATES, key=lambda tile: (tile[1], tile[0]))
        for motif in MOTIFS
    )
    if placement is not None
)
def _placements_by_tile() -> dict[Tile, tuple[int, ...]]:
    """`_PLACEMENTS` indexed by covered tile, in index order.

    A function rather than a module-level loop so its bookkeeping names do
    not survive as module globals.
    """
    index: dict[Tile, tuple[int, ...]] = {}
    for seat, placement in enumerate(_PLACEMENTS):
        for tile in placement:
            index[tile] = index.get(tile, ()) + (seat,)
    return index


_BY_TILE = _placements_by_tile()

# How many search nodes one attempt may spend before the caller advances the
# sub-seed. Measured over 2400 attempts: median 62, p99 272, worst 336 — so
# this is sixty times the worst layout drawn, and exists only so a future
# geometry change fails loudly instead of hanging.
_FILL_BUDGET = 20_000


def build_walls(rng: random.Random) -> frozenset[Tile] | None:
    """One layout ATTEMPT: the frame, then a mirrored fill DRIVEN BY THE
    USER'S RULE — no 2x2 square of open tiles anywhere.

    THE PLACEMENT RULE, whole: find the first open 2x2 square and wall one
    of its four tiles with a motif that clears the halo, over and over,
    backtracking when a choice leaves a square nothing legal can kill.

    That single sentence replaces the old free scan, which placed motifs
    wherever they happened to fit and left the double-width streets the
    user marked. It also makes the two spacing rules meet: the halo keeps
    islands at least one tile apart and the new rule keeps them at most one
    apart, so corridors are EXACTLY one tile wide and the maze comes out on
    a lattice without one being imposed on it.

    Draw order — part of the replay contract — is: shuffle the placement
    list once with `rng.shuffle` and take no further randomness. The search
    tries a square's candidate placements in that shuffled order, so the
    seed alone decides the layout; backtracking re-walks the same order.

    Returns None when the search exhausts its options or `_FILL_BUDGET` —
    the caller advances the sub-seed rather than retrying here.
    """
    order = list(range(len(_PLACEMENTS)))
    rng.shuffle(order)
    rank = {index: seat for seat, index in enumerate(order)}
    spent = 0

    def fill(walls: set[Tile]) -> frozenset[Tile] | None:
        nonlocal spent
        spent += 1
        if spent > _FILL_BUDGET:
            return None
        block = _open_block(walls)
        if block is None:
            # The rule holds everywhere. Connectivity and dead-end runs are
            # still the authority (spec §4), and failing them backtracks
            # into the next layout rather than discarding the whole attempt.
            frozen = frozenset(walls)
            return frozen if _valid(frozen) else None
        choices = {index for tile in block for index in _BY_TILE.get(tile, ())}
        for index in sorted(choices, key=lambda i: rank[i]):
            placement = _PLACEMENTS[index]
            if not _halo_clear(placement, walls):
                continue
            out = fill(walls | placement)
            if out is not None:
                return out
        return None

    return fill(set(_FRAME_WALLS))


def _adjacency(
    walls: frozenset[Tile], excluded: frozenset[Tile]
) -> dict[Tile, tuple[Tile, ...]]:
    nodes = {
        (tx, ty)
        for tx in range(TILE_COLS)
        for ty in range(TILE_ROWS)
        if (tx, ty) not in walls and (tx, ty) not in excluded
    }
    # Row-major key order: callers that start a search at "any corridor
    # tile" then pick the same one every run.
    graph = {
        tile: tuple(n for n in _neighbors(tile) if n in nodes)
        for tile in sorted(nodes, key=lambda tile: (tile[1], tile[0]))
    }
    # The tunnel wrap is one ordinary edge between the two mouths; the 4 px
    # of screen it crosses are the sim's problem, not the graph's.
    if TUNNEL_WEST in graph and TUNNEL_EAST in graph:
        graph[TUNNEL_WEST] += (TUNNEL_EAST,)
        graph[TUNNEL_EAST] += (TUNNEL_WEST,)
    return graph


def muncher_graph(walls: frozenset[Tile]) -> dict[Tile, tuple[Tile, ...]]:
    """Corridor adjacency for the muncher: 4-neighbour edges inside the
    grid plus the tunnel wrap, excluding the pen interior and door — the
    muncher may never enter the pen, so they are not nodes at all."""
    return _adjacency(walls, PEN_TILES)


def ghost_graph(walls: frozenset[Tile]) -> dict[Tile, tuple[Tile, ...]]:
    """The same adjacency including the pen interior and door.

    The door edges are undirected here: one-way (exit and eyes-return
    only) is a sim rule applied to this data, not a property of it.
    """
    return _adjacency(walls, frozenset())


def connected(graph: dict[Tile, tuple[Tile, ...]], start: Tile) -> bool:
    """True when every node of `graph` is reachable from `start`."""
    seen = {start}
    stack = [start]
    while stack:
        for neighbor in graph[stack.pop()]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    return len(seen) == len(graph)


def dead_end_runs_ok(graph: dict[Tile, tuple[Tile, ...]]) -> bool:
    """True when no dead-end corridor run exceeds two tiles.

    A run starts at a degree-1 tile and walks the corridor until a tile
    with degree > 2 — a junction, which is not part of the run. Longer
    runs are the shape that traps a muncher with no escape, so spec §4
    rejects the layout.
    """
    for tile, neighbors in graph.items():
        if len(neighbors) != 1:
            continue
        run = 1
        previous, current = tile, neighbors[0]
        while len(graph[current]) == 2:
            run += 1
            step = next(n for n in graph[current] if n != previous)
            previous, current = current, step
        if run > 2:
            return False
    return True


def bfs_dist(graph: dict[Tile, tuple[Tile, ...]], src: Tile) -> dict[Tile, int]:
    """Shortest-path distance in EDGES from `src` to every node it reaches.

    Every distance in the spec is one of these. A geometric distance would
    read the two tunnel mouths as 15 tiles apart when they are one edge.
    """
    dist = {src: 0}
    queue = deque([src])
    while queue:
        tile = queue.popleft()
        for neighbor in graph[tile]:
            if neighbor not in dist:
                dist[neighbor] = dist[tile] + 1
                queue.append(neighbor)
    return dist


def bfs_from(
    graph: dict[Tile, tuple[Tile, ...]], sources: Collection[Tile]
) -> dict[Tile, int]:
    """Distance in EDGES to the NEAREST of `sources`, for every node.

    `bfs_dist` seeded with a whole set at distance 0, which on an UNDIRECTED
    graph — both of this game's are — is exactly "how far is each tile from
    its nearest source", the same number a per-tile search would find. One
    search answers for the whole board, which is what a caller comparing
    several candidates against a fixed set of targets actually wants.

    Sources outside the graph are skipped rather than an error: a dot behind
    a center the caller has cut out is simply not reachable, and that is the
    answer.
    """
    dist = {tile: 0 for tile in sources if tile in graph}
    queue = deque(dist)
    while queue:
        tile = queue.popleft()
        for neighbor in graph[tile]:
            if neighbor not in dist:
                dist[neighbor] = dist[tile] + 1
                queue.append(neighbor)
    return dist


def _path(
    graph: dict[Tile, tuple[Tile, ...]], src: Tile, dst: Tile
) -> tuple[Tile, ...] | None:
    """One shortest walk from `src` to `dst`, or None when unreachable."""
    parents = {src: src}
    queue = deque([src])
    while queue:
        tile = queue.popleft()
        if tile == dst:
            break
        for neighbor in graph[tile]:
            if neighbor not in parents:
                parents[neighbor] = tile
                queue.append(neighbor)
    if dst not in parents:
        return None
    walk = [dst]
    while walk[-1] != src:
        walk.append(parents[walk[-1]])
    return tuple(reversed(walk))


def _walk_through(
    graph: dict[Tile, tuple[Tile, ...]], waypoints: tuple[Tile, ...]
) -> tuple[Tile, ...] | None:
    """The waypoints joined by shortest legs into ONE walk.

    Consecutive tiles of the result are adjacent in `graph`: each leg
    contributes everything but its first tile, so a zero-length leg adds
    nothing and no join tile is repeated.
    """
    walk = [waypoints[0]]
    for start, goal in zip(waypoints, waypoints[1:]):
        leg = _path(graph, start, goal)
        if leg is None:
            return None
        walk.extend(leg[1:])
    return tuple(walk)


def without(
    graph: dict[Tile, tuple[Tile, ...]], removed: Collection[Tile]
) -> dict[Tile, tuple[Tile, ...]]:
    """The graph with `removed` gone as nodes AND as edge endpoints — the
    shape of "a walk that never crosses these centers".

    Lives HERE, with `bfs_dist` and `connected`, because it is a fact about
    a graph and not about a game: `maze.py` builds the graphs, so every
    consumer can import it from the builder rather than keeping a copy.
    Order-preserving, which is what keeps a walk over it replayable.
    """
    return {
        tile: tuple(n for n in neighbors if n not in removed)
        for tile, neighbors in graph.items()
        if tile not in removed
    }


def _straight_runs(corridor: frozenset[Tile]) -> tuple[tuple[Tile, ...], ...]:
    """Every maximal straight line of corridor tiles, across and down.

    The tunnel wrap is deliberately absent: it is a graph edge, not a
    straight corridor, and dot gaps are read along the corridor a player
    sees.
    """
    lines = [[(tx, ty) for tx in range(TILE_COLS)] for ty in range(TILE_ROWS)]
    lines += [[(tx, ty) for ty in range(TILE_ROWS)] for tx in range(TILE_COLS)]
    runs: list[tuple[Tile, ...]] = []
    for line in lines:
        run: list[Tile] = []
        for tile in line:
            if tile in corridor:
                run.append(tile)
            elif run:
                runs.append(tuple(run))
                run = []
        if run:
            runs.append(tuple(run))
    return tuple(runs)


def _runs_through(
    runs: tuple[tuple[Tile, ...], ...],
) -> dict[Tile, tuple[tuple[Tile, ...], ...]]:
    """Each tile's two runs — the only ones a change at that tile alters."""
    index: dict[Tile, tuple[tuple[Tile, ...], ...]] = {}
    for run in runs:
        for tile in run:
            index[tile] = index.get(tile, ()) + (run,)
    return index


def _gaps_ok(
    runs: tuple[tuple[Tile, ...], ...], filled: frozenset[Tile] | set[Tile]
) -> bool:
    """True when no run holds more than `_MAX_EMPTY_RUN` empty tiles in a
    row. `filled` is the dots plus the pellet — the spawn tile is empty,
    which is why the trim can never open a gap beside it.
    """
    for run in runs:
        gap = 0
        for tile in run:
            gap = 0 if tile in filled else gap + 1
            if gap > _MAX_EMPTY_RUN:
                return False
    return True


def _pen_gate(
    graph: dict[Tile, tuple[Tile, ...]], source: Tile
) -> Tile | None:
    """The corridor tile beside the pen nearest `source`.

    The rampage route crosses the pen's doorstep because that is where the
    ghosts it hunts come from — routing past it is what makes the route
    constructive rather than merely short.
    """
    pen = _pen_block()
    gates = [tile for tile in graph if any(n in pen for n in _neighbors(tile))]
    if not gates:
        return None
    dist = bfs_dist(graph, source)
    return min(gates, key=lambda tile: (dist[tile], tile))


@dataclass(frozen=True)
class Maze:
    """One minute's playfield — data only, and immutable once built.

    Compared, never hashed: the two graphs are dicts, so equality is the
    structural comparison the replay tests want and `hash()` is not
    available.
    """

    maze_id: int
    walls: frozenset[Tile]
    dots: frozenset[Tile]
    pellet: Tile
    rampage_route: tuple[Tile, ...]
    spawn: Tile
    mgraph: dict[Tile, tuple[Tile, ...]]
    ggraph: dict[Tile, tuple[Tile, ...]]


def _place(
    rng: random.Random, walls: frozenset[Tile], maze_id: int
) -> Maze | None:
    """Selection, dot placement and every §4 validation for ONE layout.

    ONE RULE SET, every minute (spec §4, as ruled from the visual check).

    THERE IS NO `final_dot` ANY MORE (a USER DESIGN CHANGE — see
    `dots_on_board_target`). The board is placed with a SURPLUS and thinned
    from the far side as the minute runs down, so the last dot standing is
    whichever one the muncher happened to be nearest; it is not chosen here
    and cannot be. Deleted with it: the farthest-quartile draw that picked
    it, the force-include that kept it in `dots`, the `_TRAIL_RADIUS` rule
    that kept a dot beside it for startup trails, the route's third leg and
    its `_ROUTE_PREFIX_CENTERS` validation, and half the reserved-tile
    reachability check. What replaces all of that is one sentence: the
    board must hold `DOT_COUNT + DOT_SURPLUS` dots and every one of them
    must be reachable without crossing the pellet.

    Draw order — part of the replay contract — is: spawn, pellet, then a
    single shuffle that orders the dot trim. None means the layout failed a
    validation: the caller advances the sub-seed, since no safety exclusion
    is ever relaxed.
    """
    mgraph = muncher_graph(walls)
    corridor = frozenset(mgraph)

    # 1. Spawn: a ring-1 tile on the bottom edge.
    bottom_edge = sorted(t for t in corridor if t[1] == TILE_ROWS - 2)
    if not bottom_edge:
        return None
    spawn = rng.choice(bottom_edge)
    from_spawn = bfs_dist(mgraph, spawn)
    # `build_walls` already proved connectivity, but every rule below indexes
    # `from_spawn` — re-checking here keeps those lookups total.
    if len(from_spawn) != len(corridor):
        return None

    # 2/3. Candidates are the corridor minus spawn (the graph already drops
    # pen interior and door).
    candidates = sorted(corridor - {spawn})

    # 4. Pellet: the most CENTRAL quartile of the maze, by eccentricity —
    # the largest distance from a tile to any other corridor tile.
    #
    # THE OLD RULE WAS "4-12 edges from `final_dot`" and it died with the
    # boundary it was measured against. Its job survives it: the rampage
    # opens at `:40` by walking to the pellet, and that walk must not
    # strand the muncher away from the dots it still owes. With no fixed
    # boundary to aim the walk at, the defensible reading is that the
    # pellet should be near EVERYWHERE — so it is drawn from the tiles
    # whose worst-case walk is shortest, which is exactly the graph's
    # centre. A quartile rather than the single best tile, because one
    # tile per layout would make the pellet the same every minute.
    ecc = {t: max(bfs_dist(mgraph, t).values()) for t in candidates}
    central = sorted(candidates, key=lambda tile: (ecc[tile], tile))
    pellet = rng.choice(central[: max(1, len(central) // 4)])

    # Soft exclusion: the tunnel wings stay undotted unless the pool runs
    # short, and are re-included one at a time before any rejection.
    eligible = set(candidates) - {pellet}
    pool = eligible - set(TUNNEL_WINGS)

    # 5. The constructive rampage route: pellet → the pen's doorstep, where
    # the ghosts it hunts come from. It proves the hunt has somewhere to
    # happen, and `_start_mid_rampage` walks it. Its third leg used to run
    # on to `final_dot` and carried the `_ROUTE_PREFIX_CENTERS` validation
    # so the reconstruction always had an edge to face the muncher down;
    # both are gone with the boundary, and what is left is the plain
    # requirement that there BE an edge.
    gate = _pen_gate(mgraph, pellet)
    if gate is None:
        return None
    route = _walk_through(mgraph, (pellet, gate))
    if route is None or len(route) < 2:
        return None

    # 6. Dots: trim to the placed count — sixty to eat plus the surplus the
    # sim vanishes back down again.
    placed = DOT_COUNT + DOT_SURPLUS
    for wing in TUNNEL_WINGS:
        if len(pool) >= placed:
            break
        if wing in eligible:
            pool.add(wing)
    if len(pool) < placed:
        return None

    runs = _straight_runs(corridor)
    through = _runs_through(runs)
    trim = sorted(pool)
    rng.shuffle(trim)
    for tile in trim:
        if len(pool) == placed:
            break
        kept = pool - {tile}
        if not _gaps_ok(through[tile], kept | {pellet}):
            continue
        pool = kept
    # The trim invariant is re-asserted over the whole maze: the greedy loop
    # only ever inspects the runs it touches, and a pool that arrived here
    # already violating it is rejected rather than shipped.
    if len(pool) != placed:
        return None
    if not _gaps_ok(runs, pool | {pellet}):
        return None

    # 8. Reserved-tile reachability, now a one-liner: the pellet is the only
    # center the reservation filter refuses for the whole minute (the last
    # dot is refused too, but by then it is the only one left and there is
    # nothing behind it to strand), so every dot must be reachable without
    # crossing it.
    open_graph = without(mgraph, frozenset({pellet}))
    if not (pool - {pellet}) <= bfs_dist(open_graph, spawn).keys():
        return None

    return Maze(
        maze_id=maze_id,
        walls=walls,
        dots=frozenset(pool),
        pellet=pellet,
        rampage_route=route,
        spawn=spawn,
        mgraph=mgraph,
        ggraph=ghost_graph(walls),
    )


def _pinned_walls() -> frozenset[Tile]:
    """The fallback layout's walls, built once at import.

    Import time is deliberate: the fallback has to stand up even when what
    failed IS the wall builder, so it may not depend on it at call time.
    """
    walls = build_walls(random.Random(mix(_FALLBACK_SEED, 0)))
    if walls is None:  # unreachable for the pinned seed; loud if it changes
        raise RuntimeError("the pinned fallback seed builds no layout")
    return walls


_FALLBACK_WALLS = _pinned_walls()


def generate_maze(session_seed: int, minute_ordinal: int) -> Maze:
    """The one entry point to a playable maze.

    Draw order — part of the replay contract: `base = mix(session_seed,
    minute_ordinal)` seeds nothing directly; attempt *i* runs entirely on
    `random.Random(mix(base, i))`, so rejecting a layout advances the
    sub-seed instead of consuming draws from the next minute's stream.
    Construction is bounded by `MAX_LAYOUT_ATTEMPTS`; on exhaustion the
    pinned fallback ships. There is only one kind of layout to ship now —
    every minute is a rampage minute (spec §4, as ruled) — so the fallback
    needs no variant either.
    """
    base = mix(session_seed, minute_ordinal)
    for attempt in range(MAX_LAYOUT_ATTEMPTS):
        rng = random.Random(mix(base, attempt))
        walls = build_walls(rng)
        if walls is None:
            continue
        candidate = _place(rng, walls, minute_ordinal)
        if candidate is not None:
            return candidate
    log.warning(
        "layout_fallback",
        extra={"maze_id": minute_ordinal, "attempts": MAX_LAYOUT_ATTEMPTS},
    )
    # One placement pass over the pinned walls, on a fresh copy of the same
    # pinned sub-seed — the walls consumed the first copy at import.
    fallback = _place(
        random.Random(mix(_FALLBACK_SEED, 0)), _FALLBACK_WALLS, minute_ordinal
    )
    if fallback is None:  # unreachable for the pinned seed; loud if it changes
        raise RuntimeError("the pinned fallback layout no longer validates")
    return fallback
