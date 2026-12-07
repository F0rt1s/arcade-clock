"""Pure planning for Maze Muncher: frame grid, graph utilities, `assess`.

No RNG, no mutable state, no clock: every function here is a function of
(public state, deadline, now), so the muncher controller, the ghosts and
the choreographer all derive the same answer from the same tick's state
without any channel between them. That is what makes the rampage latch and
the spacing guard consistent — see spec §6.

All times are seconds on the loop's monotonic clock. Landing instants are
tick-quantized: an event becomes visible at the frame that SIMULATES it,
never at the instant it physically happens.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# `X as X` is the explicit re-export form. The landing window, its judging
# predicates and the reachability vocabulary are the platform's
# (contract.py), but every consumer of this module's arithmetic wants them in
# the same breath, and under mypy's strict `no_implicit_reexport` a plain
# import would make `from ...planner import LANDING_WINDOW_S` an error for
# any type-checked importer. Same reasoning as `pong/planner.py`.
from arcade_clock.games.contract import (
    EDGE_EPSILON as EDGE_EPSILON,
    LANDING_WINDOW_S as LANDING_WINDOW_S,
    Reachability as Reachability,
    in_landing_window as in_landing_window,
    past_landing_window as past_landing_window,
)
from arcade_clock.games.maze_muncher.maze import (
    PEN_DOOR,
    PEN_TILES,
    Maze,
    Tile,
    DOT_COUNT,
    bfs_dist,
    bfs_from,
    # "A walk that never crosses these centers", from the module that BUILDS
    # the graphs — one definition, three consumers (spec §1's allowlist is
    # happy: same game).
    without as _without,
)
from arcade_clock.games.maze_muncher.sim import (
    EDGE_S,
    ENTITY_COUNT,
    FRIGHT_SPEED,
    MUNCHER_SPEED,
    TILE_PX,
    MazeState,
    # The sim's own rules about walking ITS world, imported rather than
    # copied: `_exit_only` IS the one-way pen door (spec §3), `_neighbor` IS
    # the tunnel-aware step, and `offset_step` IS the reading that decides
    # which center a decision belongs to. `ai.py` imports the same names for
    # the same reason, which is what keeps the two controllers agreeing
    # about which half of an edge the muncher is on.
    _BY_STEP,
    _exit_only,
    _neighbor,
    offset_step,
    tile_center,
)

# DUPLICATED FROM `arcade_clock/games/pong/planner.py` — the frame grid below
# (`DT`, `ticks_ahead`, `landing_now`) is that module's, copied rather than
# imported: production source may not reach across games (spec §1's
# allowlist), so the two copies are kept identical by a parity table in
# `tests/test_maze_muncher_planner.py`, which may import Pong's because tests
# are outside the allowlist.
#
# COUPLED to the loop's frame rate, which config exposes as `loop.fps`. Every
# landing instant here is quantized to this tick — `ticks_ahead` and
# `landing_now` answer "which FRAME renders the event", not "which second" —
# so if the loop runs at some other rate this constant is simply wrong, and
# the failure is DIRECTIONAL:
#
#   fps < 30  ->  real frames are LONGER than DT. The event is visible from
#                 the START of the frame that simulates it, and a longer frame
#                 containing the crossing starts EARLIER than the DT-sized one
#                 the planner priced — so the maze can clear BEFORE the
#                 deadline, the one failure the clock cannot explain away.
#   fps > 30  ->  shorter frames start later within the same walk: the clear
#                 is late instead — a missed delivery, not a broken promise.
#
# The guard that refuses the mismatched pairing is declared on the game's
# registry entry (`games/registry.py` sets `required_fps=30`, this constant's
# reciprocal) and `__main__._build_scene` enforces it. Change one, change
# both — and change Pong's copy with them.
DT = 1 / 30

# Where the final approach may wait: far enough off the final center that the
# release is a real edge to walk, near enough that the walk is short enough to
# schedule inside one landing window's worth of ticks.
_STAGING_MIN_EDGES = 1
_STAGING_MAX_EDGES = 3

# How far ahead a release is searched for. A deadline further out than this is
# not unreachable, merely distant — the muncher paces, and `assess` says
# `unknown` until the boundary is close enough to schedule.
#
# BOUNDED BY `ai.ENDGAME_LEAD_S` — 15.0 s, as ruled — and NOT imported from it:
# `ai` imports this module, so reading that constant back would close an import
# cycle. The figure this must track is therefore restated, not referenced, and
# the coupling runs BOTH ways:
#
#   - Never LONGER than the lead. Both `plan_final_approach`'s callers read
#     this: ENDGAME, which only runs inside the lead, and `assess`, which runs
#     in every stance. A horizon past the lead would let `assess` answer
#     `reachable` while PACE is still free to walk away from the boundary —
#     a promise no stance has started keeping.
#   - Long enough that a staged muncher always finds a release. Staging sits
#     1-3 edges out at `EDGE_S = 1/3 s`, so a second of horizon would do for
#     the crossing itself; the slack above that is what lets the search open
#     BEFORE the muncher has finished staging.
#
# At 10.1 s against a 15 s lead both hold. AND THIS HORIZON IS WHAT BINDS
# EARLY IN THE LEAD, not the dot set: a release is schedulable only from
# about T-11 (measured 0.20-11.06 s of lead depending on how far the staging
# center sits from the boundary), so the first seconds of ENDGAME's window
# refuse even on a board with nothing but the boundary left. That is why
# raising the lead alone changes nothing — it was measured, and reverted.
# If the horizon moves, re-check it against the lead.
_RELEASE_HORIZON_S = LANDING_WINDOW_S + 10.0
_RELEASE_TICKS = math.ceil(_RELEASE_HORIZON_S / DT)


def ticks_ahead(t_rel: float) -> int:
    """How many ticks AFTER the current one an in-simulation instant becomes
    visible. The current tick advances the sim over (0, DT] and renders the
    result at the current sample, so t_rel in (0, DT] is visible THIS frame
    (0 ahead); (DT, 2*DT] is next frame (1 ahead); and so on."""
    return max(0, math.ceil(t_rel / DT) - 1)


def landing_now(now: float, t_rel: float) -> float:
    """The tick-timestamp at which an event t_rel sim-seconds away renders,
    where `now` is the CURRENT tick's sample (the one the planner runs in)."""
    return now + ticks_ahead(t_rel) * DT


def in_window_acting(land: float, deadline: float) -> bool:
    """Is this landing DELIVERABLE — may we ACT on it?

    The early edge is exact, because acting on it spends the only thing the
    muncher has left: the final dot is eaten once, and a crossing that
    computes even 4e-16 s early must be held for another tick instead. The
    contract's `in_landing_window` is the same question asked
    diagnostically — `assess` reporting whether an outcome can still land —
    where refusing the dust would throw away a delivery the sim would have
    made and swap the session over a landing that was on the deadline to
    within a nanosecond.
    """
    return deadline <= land <= deadline + LANDING_WINDOW_S + EDGE_EPSILON


def shortest_path(
    graph: dict[Tile, tuple[Tile, ...]], src: Tile, dst: Tile
) -> tuple[Tile, ...] | None:
    """One shortest walk from `src` to `dst` inclusive, or None when there is
    none. Neighbours are expanded in SORTED order, not graph order, so every
    controller reconstructing this route from the same state picks the same
    one out of the ties a symmetric maze is full of.
    """
    if src not in graph or dst not in graph:
        return None
    parents = {src: src}
    queue = deque([src])
    while queue:
        tile = queue.popleft()
        if tile == dst:
            break
        for neighbor in sorted(graph[tile]):
            if neighbor not in parents:
                parents[neighbor] = tile
                queue.append(neighbor)
    if dst not in parents:
        return None
    walk = [dst]
    while walk[-1] != src:
        walk.append(parents[walk[-1]])
    return tuple(reversed(walk))


def _edge_progress(
    state: MazeState, entity: int, graph: dict[Tile, tuple[Tile, ...]]
) -> tuple[Tile | None, float]:
    """(the neighbour this entity has walked toward, how far, in edges).

    WHICH neighbour is the sim's `offset_step` reading — the one rule about
    which center a decision belongs to, imported rather than restated — and
    the magnitude is the rest of it: progress is at most half an edge either
    way, and `mid_edge_distance` decides whether to credit it.
    """
    step = offset_step(state, entity)
    if step is None:
        return None, 0.0  # on the center: nothing to credit
    tile = state.tile(entity)
    cx, cy = tile_center(tile)
    return (
        _neighbor(tile, _BY_STEP[step], graph),
        math.hypot(state.x(entity) - cx, state.y(entity) - cy) / TILE_PX,
    )


def _mid_edge_dists(state: MazeState) -> dict[Tile, float]:
    """Optimistic edge-distance from the MUNCHER to every tile it can reach.

    The whole map rather than one target, because it costs the same two
    breadth-first searches and `assess` wants the nearest of sixty dots: the
    partial edge is credited per TARGET (only where the neighbour being
    walked toward actually shortens the way), so a single scalar could not
    answer for all of them.

    Measured in the muncher's graph, which has no pen tiles at all. There is
    no ghost reading of this — `assess` asks about the delivery and nothing
    else does — so the entity is not a parameter.
    """
    entity = 0
    graph = state.maze.mgraph
    here = bfs_dist(graph, state.tile(entity))
    toward, progress = _edge_progress(state, entity, graph)
    if toward is None or progress <= 0.0:
        return {tile: float(dist) for tile, dist in here.items()}
    ahead = bfs_dist(graph, toward)
    return {
        tile: dist - (progress if ahead.get(tile, dist) == dist - 1 else 0.0)
        for tile, dist in here.items()
    }


def mid_edge_distance(state: MazeState, target: Tile) -> float:
    """Edge-distance from where the muncher actually STANDS to `target`.

    `bfs_dist` measures center to center; an entity mid-edge is somewhere
    between two of them, and spec §7 wants the OPTIMISTIC reading of that:
    the fractional edge already walked is subtracted only when the neighbour
    it was walked toward is genuinely nearer the target. Walking away from
    the target credits nothing — the answer is then the tile distance, which
    understates the walk left by up to half an edge, and understating is the
    only safe direction for a bound that must never falsely prove a minute
    lost. `inf` when the target is not reachable at all.
    """
    return _mid_edge_dists(state).get(target, math.inf)


def muncher_could_take(state: MazeState) -> frozenset[tuple[Tile, Tile]]:
    """Every directed edge the muncher could be walking during THIS tick.

    The conservative projection the ghosts' spacing guard is built on (spec
    §6): controllers see only the shared pre-tick state, never each other's
    inputs, so a ghost has to price every edge the muncher's input could put
    it on. Three clauses, and the middle one is the subtle one:

    - every legal out-edge of `state.tile(0)` — where the muncher can depart
      to from the center it sits on, or is about to reach;
    - the edge it is PHYSICALLY on, in both directions. Mid-edge it is
      walking one of them and the genre's one mid-segment turn flips it to
      the other without ever visiting a center. `state.tile(0)` is the
      GEOMETRIC tile, so it flips to the far tile at the halfway mark: past
      that point the in-progress edge runs INTO the current tile, and
      `(toward, here)` is the only place it appears at all. Its other
      direction is always an out-edge, so one addition completes the pair;
    - the reversal of the edge the heading points down. In the first half of
      an edge that IS the in-progress edge; past halfway it names the NEXT
      one, which one tick cannot reach — deliberate slack, since
      over-reporting an edge can only make a ghost hold, while
      under-reporting one is how a catch happens.

    CONSUMER CONTRACT (Task 7's spacing guard): this set may be treated as
    complete. Every directed edge the muncher can be traversing during the
    coming tick is in it, at any point along the edge — so a ghost's own edge
    `(g, h)` is a possible reciprocal swap exactly when `(h, g)` is in this
    set. The set is a SUPERSET of what one tick can realize, never a subset.
    Proximity clauses — the muncher's tile itself, and graph distance <= 1 of
    these edges' far ends — belong to the guard, not to this function.

    One tick is enough of a horizon at `required_fps`: the muncher covers
    MUNCHER_SPEED / 30 = 0.4 px per tick against a 4 px edge, so from the
    first half of an edge it cannot reach the far center at all, and from the
    second half everything it could depart onto is already an out-edge.
    """
    graph = state.maze.mgraph
    here = state.tile(0)
    edges = {(here, neighbor) for neighbor in graph.get(here, ())}
    toward, _ = _edge_progress(state, 0, graph)
    if toward is not None:
        edges.add((toward, here))
    ahead = _neighbor(here, state.heading(0), graph)
    if ahead is not None:
        edges.add((ahead, here))
    return frozenset(edges)


def plan_tour(
    graph: dict[Tile, tuple[Tile, ...]], start: Tile, targets: frozenset[Tile]
) -> tuple[Tile, ...]:
    """A walk from `start` that collects every one of `targets`.

    Greedy nearest-neighbour, and the greed is not the interesting part —
    the TOUR is. ENDGAME opens with about thirty edges of lead and a
    straggler field measured at nine to seventeen dots, so the order they
    are taken in is most of the budget, and an order that only ever answers
    "which dot is nearest from here" cannot be priced or held to. This
    returns the whole tile-by-tile walk, `start` included, so a caller steps
    it one edge at a time and can still see where it ends.

    Deterministic throughout, because several consumers reconstruct it from
    the same public state: targets tie by tile order and the legs between
    them are `shortest_path`'s sorted-neighbour walks.

    Targets the graph cannot reach are DROPPED rather than raised on, and so
    is a `start` that is not a node of it at all (the answer is then the
    one-tile walk that goes nowhere). Both are ordinary: the graph a
    controller tours is the maze its filters leave walkable, and a ghost's
    projection seals corridors a tick at a time — a tour that refused to
    exist would leave the muncher with no plan instead of a shorter one.
    """
    walk = [start]
    if start not in graph:
        return tuple(walk)
    left = set(targets) - {start}
    while left:
        here = walk[-1]
        reach = bfs_dist(graph, here)
        pool = [tile for tile in left if tile in reach]
        if not pool:
            break  # everything still out there is sealed off this tick
        target = min(pool, key=lambda tile: (reach[tile], tile))
        leg = shortest_path(graph, here, target)
        assert leg is not None, "bfs_dist reached it, so a walk exists"
        walk.extend(leg[1:])
        left.discard(target)
    return tuple(walk)


class _MazeMemo:
    """A memo whose whole contents belong to ONE maze, dropped when another
    arrives — the shape every per-maze derivation in this module wants.

    KEYED BY OBJECT IDENTITY, and holding the maze itself, which is the only
    safe key there is: `maze_id` is the minute ORDINAL, so two sessions with
    different seeds draw different layouts under the same id, and these are
    module-level memos shared by every session in the process. Holding the
    reference is also what makes identity stable — a maze that could be
    collected could have its address reused by the next one.

    Bounded twice over: a level change empties it, and a per-maze cap keeps
    a pathological run of distinct keys from growing it without limit (the
    Pi has no memory to spare and this is a frame-path structure).

    EVICTION IS A FULL FLUSH, not an LRU, and that is a cliff rather than a
    slope: a working set LARGER than the cap degrades to flush-per-call,
    which is worse than no cache at all. It is sized against measured
    working sets (see each memo below — the largest is ~51 against a cap of
    64) and those are structural rather than incidental: one staging center
    per held tick, two graph roles, a handful of ghost targets. Anyone
    resizing one of these, or feeding it a new kind of key, should measure
    the working set first — the failure mode is silent.
    """

    __slots__ = ("_maze", "_entries", "_cap")

    def __init__(self, cap: int) -> None:
        self._maze: Maze | None = None
        self._entries: dict[object, object] = {}
        self._cap = cap

    def get(self, maze: Maze, key: object) -> object:
        if maze is not self._maze:
            return _MISSING
        return self._entries.get(key, _MISSING)

    def put(self, maze: Maze, key: object, value: object) -> None:
        if maze is not self._maze:
            self._maze, self._entries = maze, {}
        elif len(self._entries) >= self._cap:
            self._entries.clear()
        self._entries[key] = value


# The sentinel a memo returns for "not here": None is a real cached ANSWER
# for every one of these derivations.
_MISSING: Any = object()
# One entry per staging center the muncher stands on during a hold, plus
# slack for the walk in. Measured working set: 51 distinct keys over a whole
# corpus run, so the cap is never reached in practice.
_STAGING = _MazeMemo(cap=64)
# The per-maze GRAPH derivations: two roles, so two entries.
_GRAPHS = _MazeMemo(cap=4)
# The ghosts' distance maps. Three ghosts ask about a handful of tiles a
# tick — their target and the muncher's own — and the same handful again the
# tick after; the measured working set is ~6 keys, so the cap is a few
# ticks' worth of them.
_REACH = _MazeMemo(cap=32)
# ...and the rampage plan. Working set ONE: the four controllers of a tick,
# plus room for the tick that follows.
#
# THE ONE PRECONDITION IN THIS FILE THAT IS NOT A FUNCTION OF THE KEY: this
# memo assumes NO TWO SIMS EVER SHARE A `Maze` OBJECT. Its key carries
# `tick_seq`, which is per-sim, so two sessions running interleaved in one
# process would collide on it if they held the same maze — one session's
# plan handed to another. True today because `generate_maze` returns a fresh
# object per call, even for the same `(session_seed, minute_ordinal)`. THE
# CHANGE THAT WOULD BREAK IT is the obvious next optimisation: memoizing
# `generate_maze` on that pair, which is exactly what would let two
# same-seeded sessions share one object. Do that and this key needs the sim
# in it (the other three memos are safe: their values are functions of the
# maze and the key alone).
_PLANS = _MazeMemo(cap=2)


@dataclass(frozen=True)
class FinalApproach:
    """A reconstructed delivery of the last dot: where to wait, and what to
    walk when released.

    A fact about the MAZE and the muncher's position, with no `now` in it —
    which is what lets it be memoized per (maze, position) while the release
    instant stays live. The release is `_release_eta` below, re-derived
    every held tick by the controller rather than carried here: a new
    directive may move the deadline under a plan that is otherwise still
    perfectly good.
    """

    staging: Tile
    route: tuple[Tile, ...]


def _release_eta(t_cross: float, deadline: float, now: float) -> float | None:
    """The earliest tick from `now` whose crossing RENDERS in the window.

    Closed form, and exactly equivalent to the linear scan it replaces (see
    `test_the_release_solver_is_the_scan_it_replaced`, which checks 50k
    randomized draws across both window edges on every run, and agreed on
    200k when it landed). `landing_now` is affine in
    the tick index — the flight time is fixed, so only `now` moves — so the
    first admissible tick can be SOLVED for instead of searched for:

        land(k) = now + k*DT + ticks_ahead(t_cross)*DT >= deadline

    The three probes around the solution are not defensive padding, they are
    the float dust: `ceil` of a quotient that is mathematically an integer
    can land either side of it. The PREDICATE is untouched — the same
    `in_window_acting` with the same hard early edge decides each probe —
    and so is the horizon: a tick outside `[0, _RELEASE_TICKS]` is refused,
    which is what makes a distant deadline `unknown` rather than lost.

    Measured at 140 us for the scan against 1.3 us for this, on a call the
    director makes every tick through `assess`.
    """
    ahead = ticks_ahead(t_cross) * DT
    first = max(0, math.ceil((deadline - now - ahead) / DT))
    for tick in (first - 1, first, first + 1):
        if 0 <= tick <= _RELEASE_TICKS:
            release = now + tick * DT
            if in_window_acting(release + ahead, deadline):
                return release
    return None


def _staging_plan(maze: Maze, here: Tile, final: Tile) -> FinalApproach | None:
    """Where to wait and what to walk, from `here` — the `now`-independent
    half of `plan_final_approach`, memoized per maze and position.

    Two callers ask for this every tick during the staging hold — `assess`,
    which the director runs on EVERY tick, and ENDGAME's own `_deliver` —
    and the answer only changes when the muncher reaches a new center: 51
    distinct keys over 1731 measured endgame ticks, 90.6% of them repeats of
    the tick before. The two breadth-first searches under it were ~900 us of
    every such tick, computed twice.
    """
    cached: Any = _STAGING.get(maze, (here, final))
    if cached is not _MISSING:
        assert cached is None or isinstance(cached, FinalApproach)
        return cached
    plan = _build_staging_plan(maze, here, final)
    _STAGING.put(maze, (here, final), plan)
    return plan


def _build_staging_plan(maze: Maze, here: Tile, final: Tile) -> FinalApproach | None:
    graph = maze.mgraph
    # Staging must be reachable WITHOUT crossing the final center, because
    # that crossing IS the delivery: the reservation filter refuses it until
    # the release. `final` is now an ARGUMENT rather than a property of the
    # maze — with the dot surplus (spec §4, as ruled) the boundary is
    # whichever dot the thinning left standing, so it is read off the board.
    open_graph = _without(graph, {final})
    if here not in open_graph:
        return None  # already inside the final tile: nothing left to stage
    from_final = bfs_dist(graph, final)
    from_here = bfs_dist(open_graph, here)
    # `from_final` covers every corridor tile — §4 validates the muncher
    # graph connected — so only `from_here`, which the missing final center
    # can genuinely cut, decides what is a candidate.
    candidates = [
        tile
        for tile in from_here
        if _STAGING_MIN_EDGES <= from_final[tile] <= _STAGING_MAX_EDGES
    ]
    if not candidates:
        return None
    # The nearest one to the muncher — it has to walk there before it can
    # wait — with the tile order breaking ties, so every controller stages on
    # the same center.
    staging = min(candidates, key=lambda tile: (from_here[tile], tile))
    route = shortest_path(graph, staging, final)
    if route is None:  # unreachable in the full graph: not a maze §4 ships
        return None
    return FinalApproach(staging=staging, route=route)


def plan_final_approach(
    state: MazeState, deadline: float, now: float
) -> FinalApproach | None:
    """The hold-and-release schedule that lands `final_dot` in the window.

    Valid only once ONE dot is left, which under the dot surplus (spec §4,
    as ruled) is the definition of the boundary: with stragglers still out
    there the route is not yet a straight line to it, and the reservation
    filter (spec §6) only owns a center once it is the last one. Every input is
    public state, so `assess` and the controller reconstruct the identical
    plan — which is what lets `assess` answer "reachable" without observing
    the controller's private latch.

    Correctness rests on hold + release, not on the walk: the muncher waits
    on `staging` and releases on the tick whose crossing RENDERS in the
    window.

    None means the boundary is not the only dot left, there is no staging
    center to wait on, or no release tick inside the next
    `LANDING_WINDOW_S + 10 s` delivers — a distant deadline, which is
    `unknown` rather than lost.
    """
    if len(state.dots_remaining) != 1:
        return None
    plan = _staging_plan(
        state.maze, state.tile(0), next(iter(state.dots_remaining))
    )
    if plan is None:
        return None
    t_cross = (len(plan.route) - 1) * EDGE_S
    if _release_eta(t_cross, deadline, now) is None:
        return None
    return plan


# --- the rampage: spec §5's timeline, every minute, latched live (§6) ----

# The second the rampage leaves for its handoff: hunts stop here, so ENDGAME
# has a whole second to stage the boundary and release it on the frame grid.
# The dots do NOT stop — the sweep runs to the last of them, which is what
# puts the final dot inside the fright window (as ruled from the visual
# check: "the last dot being eaten while frenzied").
HANDOFF_LEAD_S = 1.0
# Spec §6's "up to 2, best-effort".
MAX_HUNTS = 2
# One edge at frightened speed: 0.8 s against the muncher's 1/3, which is the
# whole reason a hunt is affordable inside the twenty-second fright at all.
_FRIGHT_EDGE_S = TILE_PX / FRIGHT_SPEED
# ...and the rate a chase from BEHIND closes at, which is the pessimistic
# reading: the quarry running flat out down the same corridor. Used only
# where the escape route has run out and the plan can no longer say where
# the ghost will be — never where an intercept can be computed instead.
_TAIL_CHASE_S = TILE_PX / (MUNCHER_SPEED - FRIGHT_SPEED)


@dataclass(frozen=True)
class Catch:
    """Where a hunt lands and when — the arithmetic a hunt is admitted on."""

    when: float
    where: Tile


@dataclass(frozen=True)
class RampagePlan:
    """The twenty seconds, decided in one tick and read by four controllers.

    `hunt` names the ghosts to run down, in the order they are run down;
    `escape_routes` is the walk each of those ghosts flees along,
    which is what makes them catchable at all; `hunt_until` is the instant
    the hunts must be over by, so the handoff has its second. The handoff
    itself is NOT here: ENDGAME plans it from where the sweep actually left
    the muncher, which this plan cannot know.

    Compared, never hashed — `escape_routes` is a dict, and equality is what
    the live-latch test wants (four controllers, one answer).
    """

    hunt: tuple[int, ...]
    escape_routes: dict[int, tuple[Tile, ...]]
    hunt_until: float


def plan_catch(
    graph: dict[Tile, tuple[Tile, ...]],
    src: Tile,
    route: tuple[Tile, ...],
    *,
    muncher_at: float,
    ghost_at: float,
) -> Catch | None:
    """When a muncher leaving `src` runs down a ghost walking `route`.

    An INTERCEPT rather than a stern chase, because that is what the speeds
    afford: the muncher covers an edge in 1/3 s and a frightened ghost in
    4/5, so the first tile of the ghost's own route that the muncher can
    reach no later than the ghost does IS the catch — it arrives and waits
    the difference out. Walking the route in order, the first such tile is
    also the earliest catch, since the ghost passes them in order.
    `muncher_at` and `ghost_at` are the two clocks' origins: the muncher
    leaves `src` at one, the ghost stands on `route[0]` at the other, which
    is how the SECOND hunt prices the head start the first one gave away.

    The route's last tile is the exception: the ghost does not stop there
    (it flees on, spec §6's non-target behaviour), so the plan has nothing
    left to say about where it will be and prices the tail as the stern
    chase it becomes — one edge per `_TAIL_CHASE_S`, the quarry running
    flat out away. Pessimistic on purpose: a hunt admitted on an optimistic
    number is a hunt that spends the sweep's own walking time.

    None when no tile of the route is reachable at all — a ghost inside the
    pen, or one the muncher's graph cannot get to.
    """
    if src not in graph or not route:
        return None
    reach = bfs_dist(graph, src)
    for index, tile in enumerate(route):
        if tile not in reach:
            continue
        passes = ghost_at + index * _FRIGHT_EDGE_S
        if muncher_at + reach[tile] * EDGE_S <= passes:
            return Catch(passes, tile)
    tail = route[-1]
    if tail not in reach:
        return None
    return Catch(muncher_at + reach[tail] * _TAIL_CHASE_S, tail)


def _prey(state: MazeState, ghost: int) -> bool:
    """Is this ghost something the rampage could eat?

    Frightened already, or normal with the pellet still to come — those are
    the two the sim's own catch rule will hand over (spec §5). Eyes and a
    respawning ghost are out of the hunt entirely and a pellet does not put
    them back into it, so a plan that named one would be planning a catch
    that cannot happen.
    """
    mode = state.mode(ghost)
    return mode == "frightened" or (state.pellet_alive and mode == "normal")


def _escape_route(
    ggraph: dict[Tile, tuple[Tile, ...]],
    exit_only: dict[Tile, tuple[Tile, ...]],
    src: Tile,
) -> tuple[Tile, ...]:
    """The walk a hunted ghost flees along: toward the pen, by the door it
    can actually use.

    Toward the pen for two reasons, and both are spec §6's. It keeps the
    quarry CATCHABLE — the pen's doorstep is where §4 draws the rampage
    route through, so the muncher is coming that way anyway — and it is
    where the eyes have the shortest way home once it is eaten, which is
    what puts the ghost back on the field before the minute turns over.

    Walked on the sim's own one-way graph, so the route never asks a
    frightened ghost to re-enter the pen (a step the sim would refuse and
    the ghost would stall on). The doorstep nearest the ghost, ties by tile
    order; `(src,)` when there is no way to the pen at all, which reads as
    "stand and be caught" rather than as a missing plan.
    """
    doorsteps = sorted(
        {
            step
            for door in PEN_DOOR
            for step in ggraph.get(door, ())
            if step not in PEN_TILES
        }
    )
    if not doorsteps or src not in exit_only:
        return (src,)
    reach = bfs_dist(exit_only, src)
    target = min(doorsteps, key=lambda tile: (reach.get(tile, math.inf), tile))
    return shortest_path(exit_only, src, target) or (src,)


def dotted_path(
    graph: dict[Tile, tuple[Tile, ...]],
    src: Tile,
    dst: Tile,
    dots: frozenset[Tile] | set[Tile],
) -> tuple[Tile, ...] | None:
    """A SHORTEST walk from `src` to `dst`, preferring the dotted centers
    among the steps that are equally short.

    This is the whole trick the twenty-second rampage is built on (spec §5, as
    ruled): the muncher spends those seconds hunting, and the clock still
    wants a dot a second out of them, so the walk to whatever it is hunting
    goes THROUGH the dots rather than past them. It never spends an edge on a
    dot: shortest first and dots only as a tie-break, because a route that
    ate one more dot for one more edge would be spending the boundary's own
    time.

    Read as a descent of `dst`'s own distance map: every step must shorten
    the walk left, and among the steps that do, a dotted center wins. Ties
    below that go by tile order, so four controllers reconstructing this
    route from one state get one answer. None when there is no walk at all.
    """
    if src not in graph or dst not in graph:
        return None
    left = bfs_dist(graph, dst)
    if src not in left:
        return None
    walk = [src]
    while walk[-1] != dst:
        here = walk[-1]
        walk.append(
            min(
                (n for n in graph[here] if left.get(n, math.inf) == left[here] - 1),
                key=lambda n: (n not in dots, n),
            )
        )
    return tuple(walk)


def hunting_maze(maze: Maze) -> dict[Tile, tuple[Tile, ...]]:
    """The maze a HUNT leg may actually walk.

    A hunt lifts nothing — the pellet is spent by the time one starts, and
    the boundary is never crossed before its release — so an intercept
    measured THROUGH `final_dot` is measured on a walk the muncher is
    forbidden to make: shorter than the real one, and paid for out of the
    seconds `hunt_until` is protecting.

    One function because there are two readers — the plan that admits a hunt
    and the live check that abandons it — and a graph that differed between
    them would be an optimism the second could not catch. It is also a fact
    about the LAYOUT, so it is derived once per maze rather than once per
    decision: `_quarry` was rebuilding it (92 us) on every rampage tick.
    """
    return maze.mgraph


def ghost_reach(maze: Maze, src: Tile) -> dict[Tile, int]:
    """Edge-distance from `src` over the ghosts' UNDIRECTED graph, memoized.

    The single hottest call in the whole game — measured at 80% of every
    `bfs_dist` call and 43% of all profiled time — and almost every one of
    them repeats: the ghosts chase targets that change every few seconds
    (measured 93.8/94.7/99.6% consecutive repeats per ghost, 97.9% memo hit
    rate), while the graph is frozen for the whole level.

    Shared by all three ghosts on purpose: they frequently ask about the
    same tile, the muncher's, on the same tick.

    THE RETURNED MAP IS SHARED, so no caller may mutate it. Both readers
    only `.get` from it, which is what makes this safe to hand out.
    """
    key = ("ggraph", src)
    cached: Any = _REACH.get(maze, key)
    if cached is _MISSING:
        cached = bfs_dist(maze.ggraph, src)
        _REACH.put(maze, key, cached)
    assert isinstance(cached, dict)
    return cached


def fleeing_maze(maze: Maze) -> dict[Tile, tuple[Tile, ...]]:
    """The ghosts' own graph with the sim's one-way pen door applied — the
    maze a FRIGHTENED ghost is actually going to walk.

    `sim._exit_only` is the rule; this is the per-maze memo of it, for the
    same reason `hunting_maze` has one, and it is now the only derivation of
    it outside the sim: the ghost controllers used to keep one each, and
    `GhostController._walkable` defers to this instead. The sim keeps its
    own because it adopts the graph in `_load_maze` and reads it every tick
    of every entity.
    """
    return _derived(maze, "fleeing", lambda: _exit_only(maze.ggraph))


def _derived(
    maze: Maze, role: str, build: Callable[[], dict[Tile, tuple[Tile, ...]]]
) -> dict[Tile, tuple[Tile, ...]]:
    """One per-maze graph derivation, memoized by `role`."""
    cached: Any = _GRAPHS.get(maze, role)
    if cached is _MISSING:
        cached = build()
        _GRAPHS.put(maze, role, cached)
    assert isinstance(cached, dict)
    return cached


def escape_ahead(
    graph: dict[Tile, tuple[Tile, ...]], route: tuple[Tile, ...], here: Tile
) -> tuple[Tile, ...]:
    """The walk a hunted ghost standing on `here` has LEFT of its escape.

    The route's own tail while it is on the route, and the way back to the
    end of it when it is not — which is a routine state, not an error: the
    plan is latched a whole pellet leg before the fright starts, and a ghost
    that spent those seconds chasing the muncher is somewhere else by the
    time it becomes prey.

    ONE rule, read by both sides, which is the point of it being here: the
    ghost walks this and the muncher prices its intercept against it, so
    neither has to be told what the other is doing. `(here,)` — a quarry
    going nowhere — only when the pen cannot be reached at all.
    """
    if here in route:
        return route[route.index(here) :]
    return shortest_path(graph, here, route[-1]) or (here,)


def hunt_affordable(
    catch: Catch, to_final: dict[Tile, int], hunt_until: float
) -> bool:
    """Does this catch still leave the boundary its walk?

    The whole admission rule for a hunt, and it is ONE function because both
    readers must be the same arithmetic rather than the same claim: the plan
    admits a hunt with it at latch time, and `ai._quarry` re-runs it every
    tick against where the ghost has actually got to. Two transcriptions
    could drift, and the drift would be a muncher chasing a ghost the plan
    never budgeted for.

    `to_final` is edge-distance from the BOUNDARY (it is the BFS source), so
    the walk home from the catch is `to_final[where]` edges; a catch on a
    tile no walk reaches prices at infinity and is refused.
    """
    return catch.when + to_final.get(catch.where, math.inf) * EDGE_S <= hunt_until


def pellet_leg(state: MazeState) -> tuple[Tile, ...]:
    """The walk that OPENS a rampage: where the muncher stands, to the
    pellet. Empty when the pellet is already spent — a cold start past `:40`
    reconstructs exactly that state.

    Routed with the boundary cut out (`hunting_maze`, the same graph a hunt
    is priced on and for the same reason — crossing the boundary before its
    release is the one thing no stance may do) and on the whole maze only if
    that leaves no way at all.

    A FUNCTION rather than a field on the plan: `_rampage_leg` re-derives
    the walk every fresh decision from where the muncher has actually got
    to, so a route fixed at latch time has no reader. The plan's own use of
    it is the length — how long the opening takes, which is when the hunts
    may start.
    """
    if not state.pellet_alive:
        return ()
    maze, here = state.maze, state.tile(0)
    route = shortest_path(hunting_maze(maze), here, maze.pellet)
    return route or shortest_path(maze.mgraph, here, maze.pellet) or ()


def rampage_plan(state: MazeState, deadline: float, now: float) -> RampagePlan:
    """Spec §5's twenty seconds, priced from public state alone.

    THE POINT OF THIS FUNCTION IS THAT IT HAS FOUR CALLERS. The muncher and
    all three ghosts run it on the first tick the RAMPAGE stance activates,
    off the same pre-tick state and the same `now`, and latch the answer
    under `directive.id` — so the hunt targets and their escape routes are
    agreed without any channel between the controllers (spec §6).

    It plans its own legs and never walks `maze.rampage_route`. That route
    is §4's CONSTRUCTIVE artefact — proof that a hunt path through the pen
    gate exists, and the reconstruction's script — while the live plan is
    derived from where the muncher and the ghosts actually are: the pellet
    leg from where it stands, then up to two intercepts, and the sweep of
    whatever dots are left in between. The legs are WALKED through
    `dotted_path`, so the twenty seconds the hunt spends are also the dots
    the clock is owed.

    `hunt_until` is spec §5's T-1.0: hunts stop there so the handoff has its
    second. The mark is a DEADLINE for the hunts to fit inside rather than an
    instant to wait for: the second it nominally leaves is the boundary's own
    walking time. Arriving early costs nothing — ENDGAME's staging hold
    spends the slack, and its release is what keeps the delivery off the
    early edge. The DOTS do not stop at the mark: the sweep runs to the last
    of them, which is what puts the final ordinary dot inside the fright.

    Every leg is BEST-EFFORT below the boundary itself: a rampage that
    catches nothing still sweeps its dots and hands off, which is spec §6's
    "0 or 1 catches still delivers the minute".
    """
    maze = state.maze
    # ONE COMPUTATION PER LATCH TICK, not four. All four controllers ask for
    # this on the SAME tick, off the same pre-tick state and the same `now`
    # (that is what makes the latch consistent without a channel between
    # them, spec §6), and the answer is a pure function of exactly that — so
    # the second, third and fourth asks want the answer the first just
    # found. Measured at 0.89 ms a call on a 7.28 ms frame.
    #
    # The key is `(tick_seq, deadline, now)` under the maze's own identity,
    # and every part of it earns its place: `tick_seq` is what makes a
    # STATE change a miss — `MazeState` is a live view over a mutating sim,
    # so nothing else in the key would notice the world moving — while
    # `deadline` and `now` are the two arguments the plan is also a function
    # of. Nothing here is a shortcut around the pure-function property; it
    # is the same answer, computed once.
    key = (state.tick_seq, deadline, now)
    cached: Any = _PLANS.get(maze, key)
    if cached is not _MISSING:
        assert isinstance(cached, RampagePlan)
        return cached
    plan = _build_rampage_plan(state, deadline, now)
    _PLANS.put(maze, key, plan)
    return plan


def _build_rampage_plan(
    state: MazeState, deadline: float, now: float
) -> RampagePlan:
    maze = state.maze
    graph = maze.mgraph
    here = state.tile(0)

    # THE HANDOFF'S MARK FIRST, because it is what the rest is budgeted
    # against: the hunts stop a second short of the boundary so ENDGAME can
    # stage it and release it on the frame grid, while the SWEEP runs on to
    # the last dot — which is how the final dot comes to be eaten inside the
    # fright. The approach ITSELF is ENDGAME's to plan when it takes the
    # tick back: planning it here would price it from a position the sweep
    # has not reached yet, and nothing ever read the answer.
    hunt_until = deadline - HANDOFF_LEAD_S

    # LEG 1: the pellet, which is what makes the other legs possible at all.
    pellet_route = pellet_leg(state)
    # Both clocks start here: the muncher leaves the pellet at this instant
    # and the ghosts start fleeing at it, because the pellet is what
    # frightens them. A spent pellet means both are already running, `now`.
    opens = now + max(len(pellet_route) - 1, 0) * EDGE_S
    where = pellet_route[-1] if pellet_route else here

    # LEGS 2 AND 3: the hunts, greedily by catch ETA and admitted only while
    # the boundary is still reachable by the handoff's mark afterwards. Deterministic
    # throughout — ties by ghost index — because four controllers reconstruct
    # this list and a draw would give them four different answers.
    # Priced on `hunting_maze` and never on `graph` — see that function for
    # why, and `_quarry` re-runs the live check on the same one.
    hunting_graph = hunting_maze(maze)
    to_final = bfs_from(graph, state.dots_remaining)
    exit_only = fleeing_maze(maze)
    loose = {
        ghost: _escape_route(maze.ggraph, exit_only, state.tile(ghost))
        for ghost in range(1, ENTITY_COUNT)
        if _prey(state, ghost)
    }
    hunt: list[int] = []
    escape_routes: dict[int, tuple[Tile, ...]] = {}
    when = opens
    for _ in range(MAX_HUNTS):
        best: tuple[Catch, int] | None = None
        for ghost in sorted(loose):
            catch = plan_catch(
                hunting_graph, where, loose[ghost], muncher_at=when, ghost_at=opens
            )
            if catch is None:
                continue
            if not hunt_affordable(catch, to_final, hunt_until):
                continue  # it would be bought with the boundary's seconds
            if best is None or (catch.when, ghost) < (best[0].when, best[1]):
                best = (catch, ghost)
        if best is None:
            break
        catch, ghost = best
        hunt.append(ghost)
        escape_routes[ghost] = loose.pop(ghost)
        when, where = catch.when, catch.where
    return RampagePlan(tuple(hunt), escape_routes, hunt_until)


def assess(state: MazeState, deadline: float, now: float) -> Reachability:
    """Can the maze still clear inside the window? Spec §7's tri-state.

    `unreachable` is a STRUCTURAL impossibility proof and nothing weaker: R
    dots remain, the nearest is `d` optimistic edges away and every further
    one costs at least one more edge, so `(d + R - 1) * EDGE_S` is a floor on
    the walk no input can beat. The floor is converted to the FRAME it would
    render on before it is judged — raw arrival is never compared against the
    window, because an arrival milliseconds past the late edge is routinely
    rendered by a frame inside it, and calling that lost would arm the
    fallback over a delivery the sim was about to make.

    `reachable` is the opposite discipline: only a fully reconstructed final
    approach earns it. Everything between the two is `unknown` — "not yet
    disproven" is never reported as reachable, and the director reads unknown
    optimistically with the missed-window fallback behind it.
    """
    remaining = state.dots_remaining
    if not remaining:
        # The level-complete beat: the clear is atomic but its celebration is
        # not, so for `CLEAR_S` the readable state IS a dotless maze. There is
        # nothing to prove about it — the minute it belonged to was delivered
        # on the tick that emptied it, and its successor has not been drawn.
        return "unknown"
    dists = _mid_edge_dists(state)
    nearest = min(dists.get(dot, math.inf) for dot in remaining)
    if not math.isfinite(nearest):
        return "unreachable"  # a dot no walk reaches is proof enough
    # THE STRUCTURAL FLOOR, re-derived for the dot surplus (spec §4, as
    # ruled). It used to count every dot on the board, because every dot on
    # the board had to be eaten. That is no longer true: the minute is over
    # when SIXTY are eaten, and the board carries spares the sim will vanish
    # rather than the muncher walk to. Counting them would invent work the
    # muncher never has to do and call reachable minutes unreachable.
    #
    # What it owes is `DOT_COUNT - dots_eaten`, and the cheapest conceivable
    # walk reaches the nearest dot and then spends one edge per dot after
    # it. The bound therefore got LOOSER in the only direction that matters:
    # it disproves fewer minutes, and every one it still disproves is
    # disproved for the same reason as before.
    owed = DOT_COUNT - state.dots_eaten
    earliest_rel = (nearest + max(owed - 1, 0)) * EDGE_S
    if past_landing_window(landing_now(now, earliest_rel), deadline):
        return "unreachable"
    if plan_final_approach(state, deadline, now) is not None:
        return "reachable"
    return "unknown"
