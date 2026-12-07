"""Breakout simulation: a pure state machine, `tick` is the only mutator.

The level counter IS the clock, so no level-write API exists: the level is
constructor input — that constructor is the session-lifecycle seam — and
the sim advances it only on the tick that clears the wall. The injected rng
feeds content choices only, in a fixed draw order (the replay contract):
the wall layout, then the mid-minute pre-depletion, then one serve bucket
per entry into the serving phase.

Flight is swept, and `trace` is the ONE collision authority: the live tick
and the planner's rigging ghosts resolve impacts through the same code, so
a prediction is not an approximation of the physics — it is the physics.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from arcade_clock.games.breakout.effects import Fragment, advance, burst, palette

BALL_SIZE = 2.0
BALL_SPEED = 45.0  # constant magnitude: bricks never speed the ball up
PADDLE_WIDTH = 8.0
PADDLE_HEIGHT = 2.0
PADDLE_SPEED = 60.0
# Top edge of the paddle; it occupies screen rows 60-61.
PADDLE_Y = 60.0
# The playfield ceiling, below the status row (y 0-7). Side walls are the
# screen edges: the 8-column grid needs the full 64 px width.
TOP_WALL_Y = 8.0

# The panel is 64x64 and this game's geometry is ABSOLUTE, not relative:
# PADDLE_Y, TOP_WALL_Y and GRID_TOP are screen rows, so every plane the ball
# collides with must be a screen row too. A loss plane computed from a
# parameterized height would drift away from the paddle that defines the
# game — the two would disagree about where "below the paddle" is. So there
# is no width/height anywhere: the sim, the planner, the controller and the
# renderer all read these two constants (the renderer sizes off the canvas it
# is handed), and a differently sized panel is not a supported configuration.
PLAYFIELD_W = 64.0
PLAYFIELD_H = 64.0

DROP_DURATION_S = 1.0
SERVE_PAUSE_S = 0.6

# Brick grid: 8 columns x up to 6 rows on an 8x4 px pitch, each brick 7x3
# with the spare pixel as the gap right and below.
GRID_COLS = 8
MAX_ROWS = 6
GRID_TOP = 10.0
CELL_W = 8.0
CELL_H = 4.0
BRICK_W = 7.0
BRICK_H = 3.0

# Most bricks one tick may break before the residual substep is discarded.
CHAIN_CAP = 8
# Impacts landing within this many seconds of each other are one event:
# their reflection axes aggregate instead of resolving in arbitrary order.
IMPACT_EPSILON = 1e-9

# Counting a pause down by dt accumulates rounding dust: 30 subtractions of
# 1/30 leave ~2e-16 rather than 0.0. Treat anything under this as expired, so
# a pause of N*dt always ends on tick N instead of one tick late.
_TIMER_EPSILON = 1e-9

Phase = Literal["dropping", "serving", "play"]

# Paddle exits, measured from vertical. All seven are >=34 degrees off the
# horizontal, which bounds descent time so the controller's speed budget
# provably covers the worst lateral demand.
BUCKET_ANGLES: tuple[float, ...] = tuple(
    math.radians(degrees) for degrees in (-56.0, -38.0, -20.0, 0.0, 20.0, 38.0, 56.0)
)
N_BUCKETS = len(BUCKET_ANGLES)

# How far a paddle center may be from the ball center and still make
# contact. The single source of this geometry fact: the collision test, the
# bucket quantization, and the controller's aim math all read it from here.
REACH = PADDLE_WIDTH / 2 + BALL_SIZE / 2

# Where an attached ball rides: bottom edge flush with the paddle's top.
ATTACHED_BALL_Y = PADDLE_Y - BALL_SIZE / 2

# The planes a ball CENTRE travels between, all absolute (see PLAYFIELD_W).
# The ceiling sits one pixel below the top wall's row; the loss plane is
# where the ball's top edge finally clears the panel, so a ball is lost only
# once it is fully off screen. The paddle plane needs no constant of its
# own: ATTACHED_BALL_Y is it, because the height an attached ball rides at
# IS the height a returning ball meets the paddle at.
LEFT_WALL_X = BALL_SIZE / 2
RIGHT_WALL_X = PLAYFIELD_W - BALL_SIZE / 2
CEILING_Y = TOP_WALL_Y + 1.0 + BALL_SIZE / 2
LOSS_Y = PLAYFIELD_H + BALL_SIZE / 2

# The bottom edge of the lowest row a wall can hold. The ball spends most of
# its life below this, so the sweep tests it before touching any brick.
GRID_BOTTOM = GRID_TOP + (MAX_ROWS - 1) * CELL_H + BRICK_H
# The plane below which no brick can be touched: the same edge plus the
# ball's half-size, which is where the inflated rect the tracer sweeps
# against ends. Everything under it is brick-free flight, and this module
# owns that fact so the controller cannot re-derive a second version of it.
BRICK_FIELD_BOTTOM = GRID_BOTTOM + BALL_SIZE / 2

OUTCOME_WALL_CLEAR = "wall_clear"

_PYRAMID_ROW_WIDTHS = (8, 8, 8, 6, 4, 2)
_GAPS_COUNT = 8

# Cell-grid coordinates of the wall's middle, for the edges-in removal order.
_CENTER_ROW = (MAX_ROWS - 1) / 2
_CENTER_COL = (GRID_COLS - 1) / 2


@dataclass(frozen=True)
class WallCleared:
    """The wall emptied — carries the NEW level, already incremented."""

    level_h: int
    level_m: int


@dataclass(frozen=True)
class BrickBroken:
    row: int
    col: int


@dataclass(frozen=True)
class BallLost:
    """Neutral to the director: no lives, the ball just re-serves."""


BreakoutEvent = WallCleared | BrickBroken | BallLost


@dataclass(frozen=True)
class BreakoutInput:
    """The one controller's legal input for a tick.

    `release` and `serve_override` are meaningful only in the serving phase
    and are ignored elsewhere; an illegal bucket index is still rejected
    everywhere, because a wired-wrong controller is a bug in any phase.
    """

    throttle: float  # [-1, 1] of PADDLE_SPEED
    release: bool = False
    serve_override: int | None = None


def brick_rect(row: int, col: int) -> tuple[float, float, float, float]:
    """The brick's AABB as (x0, y0, x1, y1), inclusive of its last pixel.

    The single source of brick geometry: the collision sweep, the ghost
    tracer, and the renderer all read cells through here, so a grid that
    draws and a grid that collides can never drift apart.
    """
    x0 = col * CELL_W
    y0 = GRID_TOP + row * CELL_H
    return x0, y0, x0 + BRICK_W, y0 + BRICK_H


def _inflate(cell: tuple[int, int]) -> tuple[float, float, float, float]:
    """`brick_rect` grown by the ball's half-size — the surface a ball CENTRE
    meets, which is what turns the 2x2 sprite into a point and the overlap
    test into a slab intersection."""
    x0, y0, x1, y1 = brick_rect(*cell)
    half = BALL_SIZE / 2
    return x0 - half, y0 - half, x1 + half, y1 + half


class _InflatedRects(dict[tuple[int, int], tuple[float, float, float, float]]):
    """The inflation table, primed for the grid and filled in beyond it.

    `brick_rect` stays the authority for brick geometry — this is its answer
    memoized, not a second derivation. The sweep rebuilt these four floats
    three calls deep per brick per substep before, which was most of a
    ghost's cost; a hand-built board may still name a cell outside the grid,
    and `__missing__` prices that one exactly the same way.
    """

    def __missing__(self, cell: tuple[int, int]) -> tuple[float, float, float, float]:
        rect = self[cell] = _inflate(cell)
        return rect


_INFLATED = _InflatedRects(
    ((row, col), _inflate((row, col)))
    for row in range(MAX_ROWS)
    for col in range(GRID_COLS)
)


def brick_gap(cell: tuple[int, int], x: float, y: float) -> float:
    """Straight-line distance from (x, y) to a brick's inflated SURFACE.

    Zero on any axis the point is already inside. The one place this
    geometry lives: the planner's unreachability bound and the controller's
    hide-from-the-wall drift both measure to the surface the ball's centre
    actually has to reach, which is the same surface `_brick_contacts`
    sweeps against.
    """
    x0, y0, x1, y1 = _INFLATED[cell]
    return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))


def build_wall(rng: random.Random, *, style: int = 0) -> set[tuple[int, int]]:
    """Interleave seeded classics with four minute-selected channel layouts.

    The themed walls leave a passage above the bricks for breakthrough
    rallies. Consume the classic draw first to keep serve RNG independent
    of which visual style this minute selects.
    """
    classic = _classic_wall(rng)
    if style == 0:
        return classic
    cells = {(r, c) for r in range(1, MAX_ROWS) for c in range(GRID_COLS)}
    if style == 1:  # TUNNEL: a shaft leads into the upper passage.
        return {(r, c) for r, c in cells if not (c == 3 and r > 1)}
    if style == 2:  # ISLANDS: two feet joined by an overhead bridge.
        return {(r, c) for r, c in cells if not (c in (3, 4) and r >= 3)}
    if style == 3:  # CHEVRON: sloping channels cut through the wall.
        return {(r, c) for r, c in cells if r == 5 or c not in (r - 1, 8 - r)}
    # STEPS: alternating terraces, with space to ricochet above them.
    widths = (8, 8, 6, 6, 4)
    return {(r, c) for r, c in cells if c < widths[r - 1]}


def _classic_wall(rng: random.Random) -> set[tuple[int, int]]:
    """A fresh wall of 32-48 bricks from one of four seeded families.

    Draw order (part of the replay contract): the family first, via a single
    `rng.randrange(4)`; then that family's variation draws, of which only
    GAPS has any. FULL (48), PYRAMID (36) and CHECKER (32) are fixed shapes,
    so a wall's size names its family.
    """
    family = rng.randrange(4)
    if family == 0:  # FULL
        return {(row, col) for row in range(MAX_ROWS) for col in range(GRID_COLS)}
    if family == 1:  # PYRAMID — centered rows narrowing top-down
        wall: set[tuple[int, int]] = set()
        for row, width in enumerate(_PYRAMID_ROW_WIDTHS):
            first = (GRID_COLS - width) // 2
            wall.update((row, first + i) for i in range(width))
        return wall
    if family == 2:  # CHECKER — two solid rows over a checkerboard
        return {
            (row, col)
            for row in range(MAX_ROWS)
            for col in range(GRID_COLS)
            if row < 2 or (row + col) % 2 == 0
        }
    # GAPS — full rows minus eight distinct seeded cells
    cells = [(row, col) for row in range(MAX_ROWS) for col in range(GRID_COLS)]
    return set(cells) - set(rng.sample(cells, _GAPS_COUNT))


def deplete(
    wall: set[tuple[int, int]], rng: random.Random, elapsed_s: float
) -> set[tuple[int, int]]:
    """The wall as it would look `elapsed_s` into its minute — edges-in.

    A session that opens mid-minute must open on a plausible board, not a
    fresh one, so it removes `round(len(wall) * elapsed_s / 60)` bricks in
    a seeded outside-in order. The count is clamped to `len(wall) - 1`:
    rounding may ask for the whole wall (elapsed 60 s), and an empty wall at
    construction would be an unearned clear the moment play starts.

    Order: distance from the grid's middle, outermost first, plus one
    `rng.random()` per cell as the tiebreak. Distance is measured in CELLS,
    not pixels, so one column of separation is one unit and a [0, 1) jitter
    shuffles neighbours without erasing the edges-in gradient. Cells are
    walked sorted, so the draws — and therefore the result — depend on the
    wall's contents and the seed alone, never on set iteration order.
    """
    count = min(len(wall) - 1, round(len(wall) * elapsed_s / 60.0))
    if count <= 0:
        return set(wall)
    ranked = [
        (math.hypot(row - _CENTER_ROW, col - _CENTER_COL) + rng.random(), row, col)
        for row, col in sorted(wall)
    ]
    ranked.sort(key=lambda cell: (-cell[0], cell[1], cell[2]))
    return {(row, col) for _, row, col in ranked[count:]}


def bucket_of(offset: float) -> int:
    """Which exit bucket a paddle hit `offset` REACHes from centre takes.

    Seven equal bands over [-1, 1]. The offset is clamped rather than
    rejected: contact is decided at REACH exactly, so a legal graze at the
    paddle's very tip can round a hair past 1 and must still be an exit.
    """
    clamped = min(max(offset, -1.0), 1.0)
    return min(N_BUCKETS - 1, int((clamped + 1.0) / 2.0 * N_BUCKETS))


def exit_velocity(bucket: int) -> tuple[float, float]:
    """The velocity a ball leaves the paddle with — always upward, always
    BALL_SPEED. The serve and the in-flight paddle return read the same
    function, so a serve is nothing but a paddle exit the controller chose.
    """
    angle = BUCKET_ANGLES[bucket]
    return math.sin(angle) * BALL_SPEED, -math.cos(angle) * BALL_SPEED


ImpactKind = Literal["wall_x", "wall_top", "paddle", "brick", "lost"]

# Impacts resolved at one instant are reported in this order — bricks first
# (row-major among themselves), the terminal kinds last.
_KIND_ORDER: dict[ImpactKind, int] = {
    "brick": 0,
    "wall_x": 1,
    "wall_top": 2,
    "paddle": 3,
    "lost": 4,
}


@dataclass(frozen=True)
class Impact:
    """One resolved contact: when it happened, what with, and what came out.

    `t` is seconds since the trace began and `x`/`y` are the ball CENTRE at
    contact; `vx`/`vy` are the OUTGOING velocity, so `x + vx * (u - t)` is
    the ball's position at any later `u` up to the next impact — the
    resolution nudge costs IMPACT_EPSILON of trace TIME, not of geometry, so
    that identity is exact. Contacts sharing an instant (the epsilon group)
    report one contact point and one outgoing velocity between them; they
    differ only in `kind` and `cell`, and only bricks carry a `cell`.
    """

    t: float
    kind: ImpactKind
    cell: tuple[int, int] | None
    x: float
    y: float
    vx: float
    vy: float


@dataclass(frozen=True)
class _Contact:
    """A candidate impact, before a group decides what the ball does.

    `flip_x`/`flip_y` name the face the ball entered through — a corner
    entry is both, and a paddle or loss plane is neither, because those
    replace the velocity rather than reflect it.
    """

    t: float
    kind: ImpactKind
    cell: tuple[int, int] | None
    flip_x: bool
    flip_y: bool


class _Step(NamedTuple):
    """The flight after one resolved group: the impacts it reported and the
    ball state to carry forward (already nudged clear of the contact)."""

    impacts: tuple[Impact, ...]
    x: float
    y: float
    vx: float
    vy: float


def _brick_contacts(
    x: float,
    y: float,
    vx: float,
    vy: float,
    bricks: set[tuple[int, int]],
    remaining: float,
) -> list[_Contact]:
    """Every brick the ball ENTERS within `remaining` seconds.

    Each brick's rect is inflated by the ball's half-size (`_INFLATED`, off
    `brick_rect`), which turns the 2x2 sprite into a point and the overlap
    test into the standard slab intersection. Only entry counts: a ball
    already inside a rect has a negative entry time and is skipped, which is
    what stops a contact from firing twice on consecutive substeps without a
    Pong-style repeat guard.

    Each axis' slab test — when the ball enters and leaves that band, with a
    ball standing still on the axis inside it for all time or for none, which
    is what the infinities say — is spelled out inline rather than factored
    into a helper. This is the sweep's hot loop, up to 48 bricks per substep
    and every ghost the planner traces runs it, so two calls and the tuple
    each would return cost more than the arithmetic they wrap.
    """
    half = BALL_SIZE / 2
    y_lo = min(y, y + vy * remaining)
    y_hi = max(y, y + vy * remaining)
    if y_hi < GRID_TOP - half or y_lo > GRID_BOTTOM + half:
        return []  # the ball never reaches the grid band this substep
    found: list[_Contact] = []
    for cell in bricks:
        x0, y0, x1, y1 = _INFLATED[cell]
        if vx > 0.0:
            in_x, out_x = (x0 - x) / vx, (x1 - x) / vx
        elif vx < 0.0:
            in_x, out_x = (x1 - x) / vx, (x0 - x) / vx
        elif x0 <= x <= x1:
            in_x, out_x = -math.inf, math.inf
        else:
            continue  # no speed on this axis and never inside the slab
        if vy > 0.0:
            in_y, out_y = (y0 - y) / vy, (y1 - y) / vy
        elif vy < 0.0:
            in_y, out_y = (y1 - y) / vy, (y0 - y) / vy
        elif y0 <= y <= y1:
            in_y, out_y = -math.inf, math.inf
        else:
            continue
        enter = max(in_x, in_y)
        if enter < 0.0 or enter > remaining or enter > min(out_x, out_y):
            continue
        found.append(
            _Contact(
                enter,
                "brick",
                cell,
                in_x >= enter - IMPACT_EPSILON,
                in_y >= enter - IMPACT_EPSILON,
            )
        )
    return found


def _earliest_group(
    x: float,
    y: float,
    vx: float,
    vy: float,
    bricks: set[tuple[int, int]],
    paddle_x: float,
    remaining: float,
) -> tuple[float, tuple[_Contact, ...]]:
    """The next instant's worth of contacts, or `(0.0, ())` if the ball
    flies free for the whole substep. Everything within IMPACT_EPSILON of
    the earliest contact belongs to it: resolving two simultaneous faces one
    after the other would make the outcome depend on float dust."""
    found = _brick_contacts(x, y, vx, vy, bricks, remaining)
    if vx != 0.0:
        t = ((LEFT_WALL_X if vx < 0.0 else RIGHT_WALL_X) - x) / vx
        if 0.0 <= t <= remaining:
            found.append(_Contact(t, "wall_x", None, True, False))
    if vy < 0.0:
        t = (CEILING_Y - y) / vy
        if 0.0 <= t <= remaining:
            found.append(_Contact(t, "wall_top", None, False, True))
    elif vy > 0.0:
        t = (ATTACHED_BALL_Y - y) / vy
        if 0.0 <= t <= remaining and abs(x + vx * t - paddle_x) <= REACH:
            found.append(_Contact(t, "paddle", None, False, False))
        t = (LOSS_Y - y) / vy
        if 0.0 <= t <= remaining:
            found.append(_Contact(t, "lost", None, False, False))
    if not found:
        return 0.0, ()
    if len(found) == 1:
        # Most substeps that touch anything touch exactly one thing, and a
        # lone contact is trivially its own earliest group: nothing to
        # compare it against, and nothing to order it among.
        return found[0].t, (found[0],)
    first = min(contact.t for contact in found)
    group = [contact for contact in found if contact.t <= first + IMPACT_EPSILON]
    group.sort(key=lambda c: (_KIND_ORDER[c.kind], c.cell or (0, 0)))
    return first, tuple(group)


def _fly(
    x: float,
    y: float,
    vx: float,
    vy: float,
    bricks: set[tuple[int, int]],
    paddle_x: float,
    max_s: float,
) -> Iterator[_Step]:
    """The collision authority: one substep per yield, ball state included.

    `bricks` is CONSUMED — the caller hands over a set it owns (`trace`
    copies, the live tick keeps its own book), because a hit is only real
    once the brick is gone from the map the next substep sweeps.

    The flight ends at `max_s`, at a loss, or at the removal that empties
    the wall, since the sim's next act there is to rebuild rather than to
    fly. It cannot run away: each group either deletes one of at most 48
    bricks or reverses an axis, and a reversal cannot repeat until the ball
    has crossed the field, so the substep count is bounded by the geometry
    rather than by a fudge counter.
    """
    elapsed = 0.0
    while True:
        remaining = max_s - elapsed
        if remaining <= 0.0:
            return
        at, group = _earliest_group(x, y, vx, vy, bricks, paddle_x, remaining)
        if not group:
            yield _Step((), x + vx * remaining, y + vy * remaining, vx, vy)
            return
        hit_t = elapsed + at
        hit_x, hit_y = x + vx * at, y + vy * at
        if any(contact.flip_x for contact in group):
            vx = -vx
        if any(contact.flip_y for contact in group):
            vy = -vy
        if any(contact.kind == "paddle" for contact in group):
            vx, vy = exit_velocity(bucket_of((hit_x - paddle_x) / REACH))
        broke = False
        for contact in group:
            if contact.cell is not None:
                bricks.discard(contact.cell)
                broke = True
        # Step clear of the contact so the same faces cannot fire again, and
        # charge the nudge to the clock so the reported contact point and
        # outgoing velocity keep describing the ball exactly.
        x, y = hit_x + vx * IMPACT_EPSILON, hit_y + vy * IMPACT_EPSILON
        elapsed = hit_t + IMPACT_EPSILON
        yield _Step(
            tuple(Impact(hit_t, c.kind, c.cell, hit_x, hit_y, vx, vy) for c in group),
            x,
            y,
            vx,
            vy,
        )
        if (broke and not bricks) or any(c.kind == "lost" for c in group):
            return


def trace(
    ball_x: float,
    ball_y: float,
    vx: float,
    vy: float,
    bricks: frozenset[tuple[int, int]],
    paddle_x: float,
    max_s: float,
) -> tuple[Impact, ...]:
    """Every impact the next `max_s` seconds of flight would produce.

    THE collision tracer (spec 5, "ghosts match reality exactly"): the live
    tick resolves its substeps through the same `_fly`, so a rigging ghost
    is not a model of the sim's physics, it IS the sim's physics run over a
    copied brick map. Pure — no rng, no sim, nothing mutated, and the same
    arguments always give the same tuple.

    The paddle is assumed parked at `paddle_x` for the whole span, which is
    what makes a prediction actionable: the controller is the thing that
    decides whether that assumption comes true.

    The chain cap is deliberately NOT applied here. It is the live tick's
    bounded-work guard; capping a ghost would let it under-report a harvest
    and so hide an early wall clear from the never-early guard — the one
    direction of error the spec's absolute gates cannot tolerate.
    """
    impacts: list[Impact] = []
    for step in _fly(ball_x, ball_y, vx, vy, set(bricks), paddle_x, max_s):
        impacts.extend(step.impacts)
    return tuple(impacts)


def _validated(inputs: Sequence[BreakoutInput]) -> BreakoutInput:
    """The tick's one legal input, or ValueError — the loud-wiring rule.

    A miswired controller must fail at the seam rather than degrade into
    plausible-looking play: bool is not a half-speed nudge, and NaN would
    poison the paddle position and every prediction made from it while
    raising nothing on its own (the range test rejects it because every
    comparison against NaN is False).
    """
    if len(inputs) != 1:
        raise ValueError(f"expected 1 input, got {len(inputs)}")
    command = inputs[0]
    if not isinstance(command, BreakoutInput):
        raise ValueError(f"illegal input: {command!r}")
    throttle = command.throttle
    if (
        isinstance(throttle, bool)
        or not isinstance(throttle, (int, float))
        or not -1.0 <= throttle <= 1.0  # also rejects NaN
    ):
        raise ValueError(f"illegal throttle: {throttle!r}")
    bucket = command.serve_override
    if bucket is not None and (
        isinstance(bucket, bool)
        or not isinstance(bucket, int)
        or not 0 <= bucket < N_BUCKETS
    ):
        raise ValueError(f"illegal serve bucket: {bucket!r}")
    return command


class BreakoutState:
    """Read-only view over a BreakoutSim — properties, no setters."""

    __slots__ = ("_sim",)

    def __init__(self, sim: BreakoutSim) -> None:
        self._sim = sim

    @property
    def ball_x(self) -> float:
        return self._sim._ball_x

    @property
    def ball_y(self) -> float:
        return self._sim._ball_y

    @property
    def ball_vx(self) -> float:
        return self._sim._ball_vx

    @property
    def ball_vy(self) -> float:
        return self._sim._ball_vy

    @property
    def paddle_x(self) -> float:
        return self._sim._paddle_x

    @property
    def level_h(self) -> int:
        return self._sim._level_h

    @property
    def level_m(self) -> int:
        return self._sim._level_m

    @property
    def phase(self) -> Phase:
        return self._sim._phase

    @property
    def serve_bucket(self) -> int | None:
        """The seeded exit for the pending serve, None before one is drawn."""
        return self._sim._serve_bucket

    @property
    def serve_seconds_remaining(self) -> float:
        return max(0.0, self._sim._serve_timer)

    @property
    def drop_seconds_remaining(self) -> float:
        return max(0.0, self._sim._drop_timer)

    @property
    def bricks_remaining(self) -> int:
        return len(self._sim._bricks)

    @property
    def debris(self) -> tuple[Fragment, ...]:
        return self._sim._debris

    def brick_cells(self) -> frozenset[tuple[int, int]]:
        """A snapshot the ghost tracer can copy without touching the sim."""
        return frozenset(self._sim._bricks)


class BreakoutSim:
    def __init__(
        self,
        rng: random.Random,
        *,
        level_h: int,
        level_m: int,
        elapsed_s: float = 0.0,
    ) -> None:
        """A session already showing `level_h:level_m`, `elapsed_s` into it.

        The level pair and the elapsed seconds are the clock-derived state
        seam: a session opens displaying the correct time on its first frame,
        on a wall depleted to match how much of the minute is gone. The two
        rng draws happen here in order — layout, then depletion — and the
        first serve bucket follows when the drop animation ends.
        """
        self._rng = rng
        self._level_h = level_h
        self._level_m = level_m
        self._bricks = deplete(build_wall(rng, style=level_m % 5), rng, elapsed_s)
        self._debris: tuple[Fragment, ...] = ()
        self._phase: Phase = "dropping"
        self._drop_timer = DROP_DURATION_S
        self._serve_timer = 0.0
        self._serve_bucket: int | None = None
        self._paddle_x = PLAYFIELD_W / 2
        self._ball_x = self._paddle_x
        self._ball_y = ATTACHED_BALL_Y
        self._ball_vx = 0.0
        self._ball_vy = 0.0
        self._state = BreakoutState(self)

    @property
    def state(self) -> BreakoutState:
        return self._state

    def tick(
        self, inputs: Sequence[BreakoutInput], dt: float
    ) -> tuple[BreakoutEvent, ...]:
        """Advance the world one frame; the sole mutator.

        The paddle moves in every phase — a throttle is always live, so the
        controller can walk the attached ball to where it wants to serve
        from. Phases then run their own clock: `dropping` plays the new
        wall's descent, `serving` holds the ball on the paddle through the
        serve pause and for as long afterwards as the controller withholds
        `release` (an attached ball is the game's inherently safe state), and
        `play` flies the ball.

        The releasing tick sets the launch velocity but does not yet advance
        the ball: the launch is visible on the frame that simulates it, and
        flight starts on the next.
        """
        command = _validated(inputs)
        self._debris = advance(self._debris, dt)
        self._move_paddle(command.throttle, dt)
        if self._phase == "dropping":
            self._attach_ball()
            self._drop_timer -= dt
            if self._drop_timer <= _TIMER_EPSILON:
                self._enter_serving()
            return ()
        if self._phase == "serving":
            self._attach_ball()
            if self._serve_timer > 0.0:
                self._serve_timer -= dt
                if self._serve_timer <= _TIMER_EPSILON:
                    self._serve_timer = 0.0
                # The tick that expires the pause consumes the pause's last
                # slice, so it does not honour `release`; the next one does.
                return ()
            if command.release:
                self._launch(command.serve_override)
            return ()
        return self._advance_ball(dt)

    def _move_paddle(self, throttle: float, dt: float) -> None:
        half = PADDLE_WIDTH / 2
        x = self._paddle_x + throttle * PADDLE_SPEED * dt
        self._paddle_x = min(max(x, half), PLAYFIELD_W - half)

    def _attach_ball(self) -> None:
        self._ball_x = self._paddle_x
        self._ball_y = ATTACHED_BALL_Y

    def _enter_serving(self) -> None:
        self._drop_timer = 0.0
        self._phase = "serving"
        self._serve_timer = SERVE_PAUSE_S
        self._serve_bucket = self._rng.randrange(N_BUCKETS)

    def _launch(self, override: int | None) -> None:
        """Serve into the controller's bucket if it named one, else the
        seeded one. The seeded bucket always exists here: `serving` is only
        ever entered through `_enter_serving`, which draws it."""
        bucket = self._serve_bucket if override is None else override
        if bucket is None:
            raise AssertionError("serving phase without a seeded bucket")
        self._ball_vx, self._ball_vy = exit_velocity(bucket)
        self._phase = "play"

    def _rest_ball(self) -> None:
        """Park the ball back on the paddle, dead. The attached phases
        re-attach it every tick, but the velocity has to be cleared once —
        here — so the state view never reports a stale flight under a ball
        that is sitting still."""
        self._ball_vx = 0.0
        self._ball_vy = 0.0
        self._attach_ball()

    def _clear_wall(self) -> WallCleared:
        """The atomic half of the clearing tick (spec 4): the level ticks up
        (23:59 -> 00:00 included), the next wall is drawn from the session
        rng — continuing the replay draw order — and the drop animation
        starts, all before the frame that shows the event is rendered."""
        total = (self._level_h * 60 + self._level_m + 1) % 1440
        self._level_h, self._level_m = divmod(total, 60)
        self._bricks = build_wall(self._rng, style=self._level_m % 5)
        self._phase = "dropping"
        self._drop_timer = DROP_DURATION_S
        self._rest_ball()
        return WallCleared(self._level_h, self._level_m)

    def _advance_ball(self, dt: float) -> tuple[BreakoutEvent, ...]:
        """Swept flight: the tick applies exactly what the tracer predicts.

        This and the planner's ghosts run the same `_fly`, so the sim adds
        nothing to the physics — only the three things a pure tracer cannot
        know: the real wall to remove bricks from, the chain cap (a
        bounded-work guard on the tick, and only on the tick), and the world
        transitions the terminal impacts stand for.

        The cap is checked between groups, never inside one: simultaneous
        contacts are one event, so a group that crosses the cap still lands
        whole and the residual substep — the rest of `dt` — is dropped.
        """
        events: list[BreakoutEvent] = []
        broken = 0
        lost = False
        x, y = self._ball_x, self._ball_y
        vx, vy = self._ball_vx, self._ball_vy
        for step in _fly(x, y, vx, vy, set(self._bricks), self._paddle_x, dt):
            x, y, vx, vy = step.x, step.y, step.vx, step.vy
            for impact in step.impacts:
                cell = impact.cell
                if cell is not None:  # a cell is what makes it a brick
                    self._bricks.discard(cell)
                    bx, by, _, _ = brick_rect(*cell)
                    self._debris = (self._debris + burst(
                        bx + BRICK_W / 2, by + BRICK_H / 2,
                        palette(self._level_m)[cell[0]],
                    ))[-64:]
                    events.append(BrickBroken(*cell))
                    broken += 1
                elif impact.kind == "lost":
                    lost = True
            if lost or broken >= CHAIN_CAP:
                break
        self._ball_x, self._ball_y = x, y
        self._ball_vx, self._ball_vy = vx, vy
        if lost:
            events.append(BallLost())
            self._enter_serving()
            self._rest_ball()
        elif broken and not self._bricks:
            events.append(self._clear_wall())
        return tuple(events)
