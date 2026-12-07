"""Asteroids simulation: a pure state machine, inputs are the only mutator.

No kill-write API exists. The initial state — wave counter, kill count, the
live field and the pending spawn schedule — is constructor input, and that
constructor is the session-lifecycle seam a mid-minute session is built
through.

ALL randomness is drawn at CONSTRUCTION. The injected rng is read exactly
once, for `wave_seed_base`; wave `i` of the session is then built from
`random.Random(wave_seed_base + i)`, so even the next wave — created inside
the very tick that clears the current one — costs no session-stream draw,
and splits are deterministic functions of their parent. That is both the
replay contract and what makes the planner's ghost rollout exact: it can
reproduce the whole future of the CURRENT wave from the read-only state
view alone.

One clause of the next wave is not the seed's alone: its OPENING roots are
placed clear of wherever the ship finished the minute (`entry_clear_of`,
spec §4), so they depend on the ship's pose at the clear. Nothing rolls
forward across that boundary — a rollout stops at its predicted 60th kill —
so no ghost is affected, and the dependence is on a pose as deterministic
as everything else, which leaves replay exact.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

Size = Literal["big", "medium", "small"]
ShipState = Literal["alive", "respawning"]
Phase = Literal["spawn_in", "play"]

# Geometry. The status row owns y 0..7, so the playfield is the 64x56 torus
# below it: x wraps mod 64, y wraps within [FIELD_TOP, FIELD_BOTTOM).
FIELD_TOP = 8.0
FIELD_WIDTH = 64.0
FIELD_BOTTOM = 64.0
FIELD_HEIGHT = FIELD_BOTTOM - FIELD_TOP
CENTER_X = FIELD_WIDTH / 2
CENTER_Y = (FIELD_TOP + FIELD_BOTTOM) / 2  # the ship's spawn and respawn spot

SHIP_RADIUS = 2.5
TURN_RATE = math.tau  # rad/s at full rotate
THRUST_ACCEL = 40.0
SHIP_MAX_SPEED = 30.0
SHIP_DRAG = 0.5

BULLET_SPEED = 60.0
BULLET_LIFETIME_S = 1.0
FIRE_COOLDOWN_S = 0.25
MAX_BULLETS = 4

ROCK_RADIUS: dict[Size, float] = {"big": 5.5, "medium": 3.0, "small": 1.5}
# Root-draw speed ranges. Together with SHIP_MAX_SPEED these are what makes
# the non-swept ship<->rock test safe: 30 + 28 = 58 px/s is 1.93 px per 1/30 s
# tick against a 2.5 + 1.5 = 4.0 px smallest combined radius, so a ship can
# never tunnel through a rock. Raising either speed breaks that argument.
ROCK_SPEED: dict[Size, tuple[float, float]] = {
    "big": (8.0, 14.0),
    "medium": (12.0, 20.0),
    "small": (18.0, 28.0),
}
# Pre-baked blob variants per size. Which one a rock wears is RENDERER
# FLAVOR ONLY — gameplay never reads it; the sim carries the index around.
SHAPE_VARIANTS = 3

# The split tree: 1 big -> 2 medium -> 4 small is 7 kills; a wave is exactly
# KILLS_PER_WAVE kill units, so the kill count reads as the seconds register.
KILL_VALUE: dict[Size, int] = {"big": 7, "medium": 3, "small": 1}
KILLS_PER_WAVE = 60
# (bigs, mediums, smalls), each 7b + 3m + s == KILLS_PER_WAVE. 7 does not
# divide 60, so every wave is a mixed composition.
BUDGET_VARIANTS = ((8, 1, 1), (8, 0, 4), (7, 3, 2), (7, 2, 5))
# What a variant's three slots count, in order.
_VARIANT_SIZES: tuple[Size, Size, Size] = ("big", "medium", "small")

SPLIT_ANGLE = 0.6  # rad, each child off the parent's heading
SPLIT_SPEED_FACTOR = 1.3

# How far the cumulative spawnable-kill curve leads the second index. Pacing
# may only ever be BEHIND the clock, so the schedule must never run the field
# dry — this margin is what guarantees a target exists at every second.
SPAWN_LEAD_KILLS = 3
# How long a kill site keeps burning. Renderer-only, and bounded by
# construction: at most MAX_BULLETS kills land in one tick, so the list
# never holds more than a few ticks' worth of fireballs.
EXPLOSION_LIFETIME_S = 0.45
SPAWN_IN_S = 1.0
RESPAWN_PAUSE_S = 1.0
RESPAWN_CLEAR_RADIUS = 10.0
# How near the ship a root may ENTER (spec §4's "away from the ship"): the
# ship's hull, the biggest rock's, and two pixels of daylight. Inside it the
# two overlap before anything can be steered, so `entry_clear_of` slides the
# entry along its edge instead.
ENTRY_CLEAR_RADIUS = SHIP_RADIUS + ROCK_RADIUS["big"] + 2.0

OUTCOME_WAVE_CLEAR = "wave_clear"
N_SHIP_ANGLES = 16
ROLLOUT_HORIZON_S = 1.2
PARKED_HORIZON_S = 300.0

# Counting a pause down by dt accumulates rounding dust: 30 subtractions of
# 1/30 leave ~2e-16 rather than 0.0. Treat anything under this as expired, so
# a pause of N*dt always ends on tick N instead of one tick late.
_TIMER_EPSILON = 1e-9

# Screen coordinates put +y downward, so "up" is -tau/4 — stored in the
# [0, tau) form every heading is normalized into.
_HEADING_UP = math.tau * 3 / 4

# Which size a rock breaks into. None ends the tree.
_CHILD_SIZE: dict[Size, Size | None] = {
    "big": "medium",
    "medium": "small",
    "small": None,
}


def wrap_x(x: float) -> float:
    """`x` on the torus, in [0, FIELD_WIDTH)."""
    wrapped = x % FIELD_WIDTH
    # A hair below zero has a true remainder a hair below the modulus, which
    # rounds TO the modulus — the one input that could leave the field.
    return 0.0 if wrapped >= FIELD_WIDTH else wrapped


def wrap_y(y: float) -> float:
    """`y` on the torus, in [FIELD_TOP, FIELD_BOTTOM) — the status row is not
    playfield, so y wraps within the band, not the screen."""
    wrapped = (y - FIELD_TOP) % FIELD_HEIGHT
    return FIELD_TOP if wrapped >= FIELD_HEIGHT else FIELD_TOP + wrapped


def shortest_delta(dx: float, dy: float) -> tuple[float, float]:
    """The shortest offset between two field points, the long way around the
    torus folded out. Every distance in the game is measured through here —
    the controller's included, which is why this is public: a second copy of
    two lines of modular arithmetic is a silent disagreement about what
    "near" means, and the whole threat model is built on it."""
    dx = (dx + FIELD_WIDTH / 2) % FIELD_WIDTH - FIELD_WIDTH / 2
    dy = (dy + FIELD_HEIGHT / 2) % FIELD_HEIGHT - FIELD_HEIGHT / 2
    return dx, dy


@dataclass(frozen=True)
class AsteroidsInput:
    """The ship's whole control surface for one tick.

    `rotate` is an analog throttle in [-1, 1] of TURN_RATE; the sim owns the
    rate, so an input scales a step and nothing can teleport. `fire` during
    the cooldown or at MAX_BULLETS is a held trigger: legal and ignored.
    """

    rotate: float
    thrust: bool = False
    fire: bool = False


@dataclass(frozen=True)
class Rock:
    id: int
    size: Size
    x: float
    y: float
    vx: float
    vy: float
    shape: int


@dataclass(frozen=True)
class Bullet:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    ttl: float


@dataclass(frozen=True)
class Explosion:
    """A kill site, kept alive for the renderer's fireball.

    RENDERER FLAVOR ONLY — gameplay never reads it, like `thrusting` and
    `phase`. A killed rock leaves the field in the tick it dies, so nothing
    downstream could draw a burst where it was without the sim remembering
    the spot; it is a pure function of the kill stream, so a replay
    reproduces it exactly, and the planner's ghost rollout ignores it.
    """

    x: float
    y: float
    size: Size  # what died there, and so how big the fireball is
    age_s: float


@dataclass(frozen=True)
class RootSpawn:
    """A scheduled wave entry: every field drawn at wave-build time, so the
    planner can spawn it in a rollout without drawing anything."""

    t: float
    size: Size
    x: float
    y: float
    vx: float
    vy: float
    shape: int


@dataclass(frozen=True)
class AsteroidDestroyed:
    rock_id: int
    size: Size
    kills: int  # the counter AFTER this kill — the seconds register


@dataclass(frozen=True)
class WaveCleared:
    wave_h: int  # the NEW wave, i.e. the minute now displayed
    wave_m: int


@dataclass(frozen=True)
class ShipDestroyed:
    pass


@dataclass(frozen=True)
class ShipRespawned:
    pass


AsteroidsEvent = AsteroidDestroyed | WaveCleared | ShipDestroyed | ShipRespawned


def build_wave(rng: random.Random) -> tuple[RootSpawn, ...]:
    """A whole wave, drawn in one shot: composition, order, and every root.

    Exactly KILLS_PER_WAVE kill units: a seeded BUDGET_VARIANTS composition
    shuffled into schedule order. A root's spawn time is its own place on the
    kill curve, pulled forward by the spawn-lead margin —
    `t_i = max(0, cum_kills_before_i - SPAWN_LEAD_KILLS)` — so the cumulative
    spawnable kills lead the second index by SPAWN_LEAD_KILLS at every spawn
    instant and never-ahead pacing can never starve for a target.

    Draw order (part of the replay contract — a planner rebuilding a future
    wave replays it, so changing it changes every seeded session):

      1. composition `rng.choice(BUDGET_VARIANTS)`
      2. `rng.shuffle(sizes)` into schedule order
      3. per root, in that order: edge `randrange(4)`, edge offset
         `random()`, speed `uniform(*ROCK_SPEED[size])`, heading
         `uniform(-pi/4, pi/4)` off that edge's inward normal, shape
         `randrange(SHAPE_VARIANTS)`.
    """
    sizes: list[Size] = []
    for size, count in zip(_VARIANT_SIZES, rng.choice(BUDGET_VARIANTS)):
        sizes.extend([size] * count)
    rng.shuffle(sizes)
    roots: list[RootSpawn] = []
    cum = 0
    for size in sizes:
        x, y, vx, vy = _edge_entry(rng, size)
        shape = rng.randrange(SHAPE_VARIANTS)
        roots.append(
            RootSpawn(
                t=max(0.0, float(cum - SPAWN_LEAD_KILLS)),
                size=size,
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                shape=shape,
            )
        )
        cum += KILL_VALUE[size]
    return tuple(roots)


def _edge_entry(rng: random.Random, size: Size) -> tuple[float, float, float, float]:
    """Position and velocity of a root drifting in from a field edge, aimed
    within 45 degrees of that edge's inward normal."""
    edge = rng.randrange(4)
    offset = rng.random()
    speed = rng.uniform(*ROCK_SPEED[size])
    skew = rng.uniform(-math.pi / 4, math.pi / 4)
    if edge == 0:  # top, drifting down
        x, y, inward = offset * FIELD_WIDTH, FIELD_TOP, math.pi / 2
    elif edge == 1:  # right, drifting left
        x, y, inward = FIELD_WIDTH, FIELD_TOP + offset * FIELD_HEIGHT, math.pi
    elif edge == 2:  # bottom, drifting up
        x, y, inward = offset * FIELD_WIDTH, FIELD_BOTTOM, -math.pi / 2
    else:  # left, drifting right
        x, y, inward = 0.0, FIELD_TOP + offset * FIELD_HEIGHT, 0.0
    heading = inward + skew
    return (
        wrap_x(x),
        wrap_y(y),
        speed * math.cos(heading),
        speed * math.sin(heading),
    )


def entry_clear_of(root: RootSpawn, ship_x: float, ship_y: float) -> RootSpawn:
    """The same root, moved half an edge along if it would enter ON the ship.

    Spec §4's own clause — "roots enter at field edges away from the ship" —
    and the one place in the game where it is not a nicety. A root is queued
    on the tick it enters and solid from the next one, so a root drawn onto
    the ship's square gives the controller two frames of warning: at
    THRUST_ACCEL that is a tenth of a pixel, which is no dodge at all. The
    only tick that can answer it is the one that PLACES it. Measured before
    this rule: 38% of minutes landed with the ship inside a root's entry
    band, and a fifth of those cost the ship.

    Only the roots that enter IMMEDIATELY need it (`t == 0`, i.e. a fresh
    wave's opening) — anything later is a pass the ship sees coming a whole
    second out through `pending_spawns`, which is what that surface is for.

    The move is deterministic and draws nothing: half an edge, which on a
    64x56 field always lands at least 20 px clear, keeping the root's edge,
    its speed and its heading. So the wave's composition, order and timing
    are still the seed's alone, and a replay of the same session still
    reproduces it exactly — the ship's position at the clear is as
    deterministic as everything else.
    """
    dx, dy = shortest_delta(root.x - ship_x, root.y - ship_y)
    if math.hypot(dx, dy) >= ENTRY_CLEAR_RADIUS:
        return root
    if root.y == FIELD_TOP:  # a horizontal edge: slide along it
        return replace(root, x=wrap_x(root.x + FIELD_WIDTH / 2))
    return replace(root, y=wrap_y(root.y + FIELD_HEIGHT / 2))


def rock_from_root(root: RootSpawn, rock_id: int) -> Rock:
    """The rock a scheduled entry becomes, at the id the counter is on.

    Six fields copied across, in one place: the sim spawns roots through
    here, the planner's rollout spawns them mid-horizon through here, and
    the controller's threat model builds the pass of a root that has not
    entered yet through here (back-propagating the position afterwards). A
    second copy of the same six lines is a field that gets forgotten in one
    of them — and the ids in particular have to match the sim's, or a dodge
    latched on a coming root loses its grip when the rock appears.
    """
    return Rock(
        id=rock_id,
        size=root.size,
        x=root.x,
        y=root.y,
        vx=root.vx,
        vy=root.vy,
        shape=root.shape,
    )


def _kill_frontier(size: Size, consumed: int) -> list[Size]:
    """What is left of one split tree after its first `consumed` kills.

    "Always shoot the frontmost rock" IS the canonical depth-first kill order
    — big `[B, M1, S11, S12, M2, S21, S22]`, medium `[M, S1, S2]`, small
    `[S]` — so replaying it is just killing the head and pushing its children
    back onto the front. Each kill removes exactly one kill unit (a big is 7,
    its two mediums are 3 + 3).
    """
    alive: list[Size] = [size]
    for _ in range(consumed):
        child = _CHILD_SIZE[alive.pop(0)]
        if child is not None:
            alive[0:0] = [child, child]
    return alive


def consume_prefix(
    roots: tuple[RootSpawn, ...], s: int, rng: random.Random
) -> tuple[tuple[Rock, ...], tuple[RootSpawn, ...]]:
    """Fast-forward a wave to its `s`-th kill: what is alive, what is pending.

    Mid-minute construction. Kills are consumed in schedule order and, within
    a root's tree, in `_kill_frontier`'s order, so at most one tree is partly
    consumed; its frontier plus every already-spawned (`t <= s`) untouched
    root is alive, and roots with `t > s` stay pending.

    At least one rock is always alive, structurally: `s <= KILLS_PER_WAVE - 1`
    leaves a kill unit, and the tree holding the next unit has
    `cum_kills_before <= s`, hence `t = max(0, cum - SPAWN_LEAD_KILLS) <= s`
    — it has already spawned. The same margin is why consumption never
    reaches an unspawned tree.

    Live rocks are placed mid-field rather than at their tree's entry edge: a
    wave 45 seconds old has been fought all over the field. Draw order, per
    live rock in schedule order (the partial tree's frontier first, in
    depth-first order): x `uniform(0, FIELD_WIDTH)` and y
    `uniform(FIELD_TOP, FIELD_BOTTOM)`, redrawn while inside
    RESPAWN_CLEAR_RADIUS of the ship's center spot, then speed
    `uniform(*ROCK_SPEED[size])` and a free heading `uniform(-pi, pi)` — a
    mid-field rock has no edge normal to lean on. Ids run 0..n-1 in that same
    order and the sim continues the counter from there.
    """
    live: list[Rock] = []
    pending: list[RootSpawn] = []
    remaining = s
    for root in roots:
        value = KILL_VALUE[root.size]
        if remaining >= value:
            remaining -= value  # tree fully consumed
            continue
        if remaining > 0:
            frontier = _kill_frontier(root.size, remaining)
            remaining = 0
        elif root.t <= s:
            frontier = [root.size]
        else:
            pending.append(root)
            continue
        for index, size in enumerate(frontier):
            # Siblings vary their blob without costing a draw; which variant a
            # rock wears is cosmetic.
            shape = (root.shape + index) % SHAPE_VARIANTS
            live.append(_mid_field_rock(rng, len(live), size, shape))
    return tuple(live), tuple(pending)


def _mid_field_rock(rng: random.Random, rock_id: int, size: Size, shape: int) -> Rock:
    while True:
        x = wrap_x(rng.uniform(0.0, FIELD_WIDTH))
        y = wrap_y(rng.uniform(FIELD_TOP, FIELD_BOTTOM))
        dx, dy = shortest_delta(x - CENTER_X, y - CENTER_Y)
        if math.hypot(dx, dy) >= RESPAWN_CLEAR_RADIUS:
            break
    speed = rng.uniform(*ROCK_SPEED[size])
    heading = rng.uniform(-math.pi, math.pi)
    return Rock(
        id=rock_id,
        size=size,
        x=x,
        y=y,
        vx=speed * math.cos(heading),
        vy=speed * math.sin(heading),
        shape=shape,
    )


def _first_touch(
    dx: float, dy: float, dvx: float, dvy: float, radius: float, window: float
) -> float | None:
    """The earliest time in [0, `window`] two things closing at (dvx, dvy)
    from offset (dx, dy) come within `radius` of each other, or None.

    THE collision core, in the one form the whole game measures contact in:
    a point against a rock's disc is `sweep_hit` below, and the ship's hull
    against a rock's is the controller's `_contact_time`. Both are the same
    quadratic asked of a different radius, and a second copy of it would be
    free to disagree with the tick that actually decides who died.

    The offset is expected FOLDED to the nearest toroidal image already —
    over one tick nothing travels far enough for a different image to become
    the near one, so the caller folds once and this treats the result as
    flat.
    """
    if window <= 0.0:
        return None
    gap = dx * dx + dy * dy - radius * radius
    if gap <= 0.0:
        return 0.0  # already overlapping: it is a hit already
    closing = dvx * dvx + dvy * dvy
    if closing == 0.0:
        return None  # matched velocities: the gap never changes
    approach = 2.0 * (dx * dvx + dy * dvy)
    disc = approach * approach - 4.0 * closing * gap
    if disc < 0.0:
        return None
    t = (-approach - math.sqrt(disc)) / (2.0 * closing)
    # Starting outside puts both roots on the same side of zero, so a
    # negative near root means the pass already happened.
    if t < 0.0 or t > window:
        return None
    return t


def sweep_hit(
    bx: float, by: float, bvx: float, bvy: float, rock: Rock, window: float
) -> float | None:
    """The earliest time in [0, `window`] a bullet point comes within a
    rock's radius, both moving linearly from START-OF-TICK positions.

    THE collision authority for kills: the live tick and the planner's ghost
    rollout both go through this one function, which is what makes ghosts
    match reality rather than approximate it. Sweeping rather than sampling
    endpoints is not optional either — a bullet crosses two thirds of a
    small rock's diameter per tick, and at the first constant tweak that
    becomes a tunnel.

    `window` is the caller's `min(dt, bullet.ttl)` — a bullet that burns out
    mid-tick swept only up to its expiry.
    """
    dx, dy = shortest_delta(bx - rock.x, by - rock.y)
    return _first_touch(
        dx, dy, bvx - rock.vx, bvy - rock.vy, ROCK_RADIUS[rock.size], window
    )


def split_children(rock: Rock, next_ids: tuple[int, int]) -> tuple[Rock, Rock]:
    """The two rocks a kill leaves behind — a pure function of the parent.

    No rng: the whole future of a wave is fixed at construction, so a
    planner rolling forward can reproduce a split it has never seen. Both
    children leave from the parent's center (the caller passes the parent
    moved to its impact position) at +/- SPLIT_ANGLE off its heading,
    SPLIT_SPEED_FACTOR faster but never above their OWN size's root-draw
    ceiling — that cap is what keeps the ship<->rock speed budget true for
    split rocks. Siblings step through the shape variants so they do not
    look like twins.
    """
    child_size = _CHILD_SIZE[rock.size]
    if child_size is None:
        raise ValueError(f"{rock.size} rocks do not split")
    speed = min(
        math.hypot(rock.vx, rock.vy) * SPLIT_SPEED_FACTOR, ROCK_SPEED[child_size][1]
    )
    heading = math.atan2(rock.vy, rock.vx)
    children: list[Rock] = []
    for index, (child_id, turn) in enumerate(
        zip(next_ids, (-SPLIT_ANGLE, SPLIT_ANGLE)), start=1
    ):
        angle = heading + turn
        children.append(
            Rock(
                id=child_id,
                size=child_size,
                x=rock.x,
                y=rock.y,
                vx=speed * math.cos(angle),
                vy=speed * math.sin(angle),
                shape=(rock.shape + index) % SHAPE_VARIANTS,
            )
        )
    return children[0], children[1]


class AsteroidsState:
    """Read-only view over an AsteroidsSim — properties, no setters."""

    __slots__ = ("_sim",)

    def __init__(self, sim: AsteroidsSim) -> None:
        self._sim = sim

    @property
    def wave_h(self) -> int:
        return self._sim._wave_h

    @property
    def wave_m(self) -> int:
        return self._sim._wave_m

    @property
    def kills(self) -> int:
        """Kills in the CURRENT wave — the seconds register."""
        return self._sim._kills

    @property
    def wave_elapsed_s(self) -> float:
        return self._sim._wave_elapsed_s

    @property
    def phase(self) -> Phase:
        """Renderer flavor only — gameplay never reads it: a wave opens with
        its roots drifting in."""
        return "spawn_in" if self._sim._wave_elapsed_s < SPAWN_IN_S else "play"

    @property
    def ship_x(self) -> float:
        return self._sim._ship_x

    @property
    def ship_y(self) -> float:
        return self._sim._ship_y

    @property
    def ship_vx(self) -> float:
        return self._sim._ship_vx

    @property
    def ship_vy(self) -> float:
        return self._sim._ship_vy

    @property
    def heading(self) -> float:
        return self._sim._heading

    @property
    def ship_state(self) -> ShipState:
        return self._sim._ship_state

    @property
    def thrusting(self) -> bool:
        """Whether the last tick's input burned the engine.

        The one thing an input leaves behind that is not a position, and it
        is renderer flavor only — gameplay never reads it (spec §3's 1 px
        flame), so it can only ever describe the tick that just ran. False
        whenever the ship is not alive — a wreck has no engine.
        """
        return self._sim._thrusting

    @property
    def respawn_remaining(self) -> float:
        return self._sim._respawn_remaining

    @property
    def fire_cooldown_remaining(self) -> float:
        return self._sim._fire_cooldown

    @property
    def remaining_budget(self) -> int:
        """Kill units left in this wave — live rocks plus the whole pending
        schedule, which is exactly what the kill count has not consumed."""
        return KILLS_PER_WAVE - self._sim._kills

    @property
    def next_rock_id(self) -> int:
        """Monotonic id counters, exposed because the planner replicates the
        sim's tie-breaking and child identity from them."""
        return self._sim._next_rock_id

    @property
    def next_bullet_id(self) -> int:
        return self._sim._next_bullet_id

    def rocks(self) -> tuple[Rock, ...]:
        return tuple(self._sim._rocks)

    def bullets(self) -> tuple[Bullet, ...]:
        return tuple(self._sim._bullets)

    def pending_spawns(self) -> tuple[RootSpawn, ...]:
        return tuple(self._sim._pending)

    def explosions(self) -> tuple[Explosion, ...]:
        """The kill sites still burning — renderer flavor only (spec §3's
        break-up), and the only thing here the planner does not read."""
        return tuple(self._sim._explosions)


class AsteroidsSim:
    def __init__(
        self,
        rng: random.Random,
        *,
        wave_h: int,
        wave_m: int,
        elapsed_s: float = 0.0,
    ) -> None:
        """A session opening `elapsed_s` seconds into the wave displaying
        `wave_h:wave_m` — the mid-minute construction seam.

        `elapsed_s` is loud rather than clamped (the contract's wiring rule):
        a wave is 60 seconds and its kill count is the seconds register, so
        anything outside [0, 60) is a caller bug, NaN included.
        """
        if not 0.0 <= elapsed_s < float(KILLS_PER_WAVE):  # also rejects NaN
            raise ValueError(f"illegal elapsed_s: {elapsed_s!r}")
        # The one and only draw from the injected session stream.
        self._wave_seed_base = rng.getrandbits(64)
        self._wave_index = 0
        self._wave_h = wave_h
        self._wave_m = wave_m
        self._kills = int(elapsed_s)
        self._wave_elapsed_s = float(elapsed_s)
        wave_rng = random.Random(self._wave_seed_base + self._wave_index)
        rocks, pending = consume_prefix(build_wave(wave_rng), self._kills, wave_rng)
        self._rocks = list(rocks)
        self._pending = list(pending)
        self._bullets: list[Bullet] = []
        self._explosions: list[Explosion] = []  # renderer state, no rule reads it
        self._next_rock_id = len(rocks)
        self._next_bullet_id = 0
        self._ship_x = CENTER_X
        self._ship_y = CENTER_Y
        self._ship_vx = 0.0
        self._ship_vy = 0.0
        self._heading = _HEADING_UP
        self._ship_state: ShipState = "alive"
        self._respawn_remaining = 0.0
        self._thrusting = False  # renderer state: a session opens coasting
        self._fire_cooldown = 0.0
        self._state = AsteroidsState(self)

    @property
    def state(self) -> AsteroidsState:
        return self._state

    def tick(
        self, inputs: Sequence[AsteroidsInput], dt: float
    ) -> tuple[AsteroidsEvent, ...]:
        """Advance the world by `dt` and return this tick's events.

        The tick order is pinned here because the planner's ghost tracer
        mirrors it step for step:

          1. validate the input (loud on a wiring bug)
          2. advance the wave clock by dt, and age the burning kill sites,
             dropping the spent ones. Every later step, the due-spawn test
             included, reads the END-of-tick wave time. Ageing happens
             BEFORE step 6 records this tick's kills, so a fresh fireball
             renders from frame zero on the very frame its kill lands
          3. ship kinematics, or respawn bookkeeping while it is dead — the
             live branch also records this tick's THRUST flag, which is
             renderer state (the flame) and the only input the sim
             remembers. It is the only writer; step 9's death clears the
             flag, so a wreck never burns — the death tick included, whose
             own input may well have held thrust
          4. decay the fire cooldown, BEFORE the fire check of step 11: a
             cooldown of exactly N*dt permits a shot on tick N, not N+1
          5. due root spawns are QUEUED — a root is collision-eligible from
             the NEXT tick, never the one it enters on
          6. phase 1: swept bullet<->rock resolution FROM START-OF-TICK
             positions over the tick window — impacts consume bullets and
             rocks at their impact instants, queue children AT the impact
             position, and leave a burning kill site there for the renderer
             (step 2 ages it out again)
          7. the phase-1 survivors commit their endpoint positions
          8. bullet TTL retirement: a bullet whose lifetime ran out inside
             this tick is dropped instead of committed — step 6 already
             bounded its sweep at the expiry instant
          9. phase 2: ship<->rock overlap at endpoint positions, against the
             rocks that survived phase 1
         10. atomic wave clear once kills == KILLS_PER_WAVE — the counter,
             the register, the MAGAZINE (a bullet must never outlive the wave
             it was fired into) and the next schedule, all in this tick
         11. fire: the new bullet is queued, so its first collision is next
             tick — and a trigger held through a clearing tick is refused
             outright, because the clear tick's magazine must stay empty
         12. append everything queued — roots, children, the new bullet
        """
        inp = self._validated(inputs)
        events: list[AsteroidsEvent] = []
        self._wave_elapsed_s += dt
        self._age_explosions(dt)
        if self._ship_state == "alive":
            self._move_ship(inp, dt)
        else:
            self._tick_respawn(dt, events)
        self._fire_cooldown = max(0.0, self._fire_cooldown - dt)
        spawning = self._due_roots()
        children = self._resolve_impacts(dt, events)
        self._advance_rocks(dt)
        self._advance_bullets(dt)
        self._check_ship_hit(events)
        cleared = self._kills == KILLS_PER_WAVE
        if cleared:
            # Budget arithmetic: kills + live + scheduled is always
            # KILLS_PER_WAVE, so a cleared wave has nothing left to carry —
            # the 60th kill is necessarily a small, which owes no children.
            assert not (self._rocks or self._pending or spawning or children)
            self._clear_wave(events)
        bullet = self._fire(inp, cleared)
        self._spawn_roots(spawning)
        self._rocks.extend(children)
        if bullet is not None:
            self._bullets.append(bullet)
        return tuple(events)

    def _validated(self, inputs: Sequence[AsteroidsInput]) -> AsteroidsInput:
        """One input, of the one legal type, with a throttle in range.

        Bad input is a wiring bug, so it is loud rather than clamped. The
        range test is written `not -1.0 <= rotate <= 1.0` because that also
        rejects NaN, which every comparison is False against — the obvious
        `rotate < -1.0 or rotate > 1.0` would let NaN through, where it
        poisons the heading and then every position derived from it,
        silently.
        """
        if len(inputs) != 1:
            raise ValueError(f"expected 1 input, got {len(inputs)}")
        inp = inputs[0]
        if not isinstance(inp, AsteroidsInput):
            raise ValueError(f"illegal input: {inp!r}")
        rotate = inp.rotate
        if (
            isinstance(rotate, bool)  # True is not a hard-right turn
            or not isinstance(rotate, (int, float))
            or not -1.0 <= rotate <= 1.0
        ):
            raise ValueError(f"illegal rotate: {rotate!r}")
        return inp

    def _age_explosions(self, dt: float) -> None:
        """Burn the kill sites down by one tick and drop the spent ones.

        The same timer epsilon the rest of the sim uses: a lifetime of
        exactly N*dt ends on tick N rather than one tick late.
        """
        if not self._explosions:
            return
        self._explosions = [
            replace(burst, age_s=burst.age_s + dt)
            for burst in self._explosions
            if burst.age_s + dt < EXPLOSION_LIFETIME_S - _TIMER_EPSILON
        ]

    def _move_ship(self, inp: AsteroidsInput, dt: float) -> None:
        self._thrusting = inp.thrust
        self._heading = (self._heading + inp.rotate * TURN_RATE * dt) % math.tau
        if inp.thrust:
            self._ship_vx += math.cos(self._heading) * THRUST_ACCEL * dt
            self._ship_vy += math.sin(self._heading) * THRUST_ACCEL * dt
        decay = max(0.0, 1.0 - SHIP_DRAG * dt)
        self._ship_vx *= decay
        self._ship_vy *= decay
        speed = math.hypot(self._ship_vx, self._ship_vy)
        if speed > SHIP_MAX_SPEED:
            scale = SHIP_MAX_SPEED / speed
            self._ship_vx *= scale
            self._ship_vy *= scale
        self._ship_x = wrap_x(self._ship_x + self._ship_vx * dt)
        self._ship_y = wrap_y(self._ship_y + self._ship_vy * dt)

    def _tick_respawn(self, dt: float, events: list[AsteroidsEvent]) -> None:
        """Count the pause down, then wait — deterministically, no rng — for
        the first tick the center is clear of rocks.

        No thrust bookkeeping here on purpose: this branch is the only one a
        dead ship takes, it never sets the flag, and step 9's death already
        cleared it — so `thrusting` stays false for the whole pause without
        a redundant write nothing could observe.
        """
        self._respawn_remaining = max(0.0, self._respawn_remaining - dt)
        if self._respawn_remaining > _TIMER_EPSILON or not self._center_is_clear():
            return
        self._ship_x = CENTER_X
        self._ship_y = CENTER_Y
        self._ship_vx = 0.0
        self._ship_vy = 0.0
        self._heading = _HEADING_UP
        self._ship_state = "alive"
        events.append(ShipRespawned())

    def _center_is_clear(self) -> bool:
        for rock in self._rocks:
            dx, dy = shortest_delta(rock.x - CENTER_X, rock.y - CENTER_Y)
            if math.hypot(dx, dy) < RESPAWN_CLEAR_RADIUS:
                return False
        return True

    def _due_roots(self) -> list[RootSpawn]:
        """Pop every root the wave clock has reached. The schedule is in
        spawn-time order, so this is a prefix."""
        due = 0
        while (
            due < len(self._pending)
            and self._pending[due].t <= self._wave_elapsed_s + _TIMER_EPSILON
        ):
            due += 1
        popped = self._pending[:due]
        del self._pending[:due]
        return popped

    def _advance_rocks(self, dt: float) -> None:
        self._rocks = [
            replace(r, x=wrap_x(r.x + r.vx * dt), y=wrap_y(r.y + r.vy * dt))
            for r in self._rocks
        ]

    def _advance_bullets(self, dt: float) -> None:
        alive: list[Bullet] = []
        for bullet in self._bullets:
            ttl = bullet.ttl - dt
            if ttl <= _TIMER_EPSILON:
                continue  # burned out mid-tick
            alive.append(
                replace(
                    bullet,
                    x=wrap_x(bullet.x + bullet.vx * dt),
                    y=wrap_y(bullet.y + bullet.vy * dt),
                    ttl=ttl,
                )
            )
        self._bullets = alive

    def _resolve_impacts(self, dt: float, events: list[AsteroidsEvent]) -> list[Rock]:
        """Phase 1: every eligible bullet x rock pair, swept from
        START-OF-TICK positions and applied in impact order.

        Eligible means "existed when the tick began" — this tick's roots and
        the children queued below are not in the pair set, which is what
        makes "no intra-tick chains" true for the sim and for the ghost
        tracer alike. Impacts run ascending in time, ties broken on the
        spawn-ordered ids; a bullet is spent by its first one and a rock
        awards exactly one kill, so both drop out of every later pair.

        Returns the children, for the caller to append once the tick is
        otherwise done.
        """
        impacts: list[tuple[float, int, int]] = []
        for bullet in self._bullets:
            window = min(dt, bullet.ttl)
            for rock in self._rocks:
                t = sweep_hit(bullet.x, bullet.y, bullet.vx, bullet.vy, rock, window)
                if t is not None:
                    impacts.append((t, bullet.id, rock.id))
        if not impacts:
            return []
        impacts.sort()
        by_id = {rock.id: rock for rock in self._rocks}
        children: list[Rock] = []
        spent: set[int] = set()
        killed: set[int] = set()
        for t, bullet_id, rock_id in impacts:
            if bullet_id in spent or rock_id in killed:
                continue
            spent.add(bullet_id)
            killed.add(rock_id)
            rock = by_id[rock_id]
            self._kills += 1
            events.append(AsteroidDestroyed(rock.id, rock.size, self._kills))
            # The impact position, computed once: the fireball burns where
            # the rock actually died, and its children leave from the same
            # spot. A small owes no children but still owes a burst, so this
            # is above the childless early-out, not inside the split.
            hit = replace(
                rock, x=wrap_x(rock.x + rock.vx * t), y=wrap_y(rock.y + rock.vy * t)
            )
            self._explosions.append(Explosion(hit.x, hit.y, hit.size, 0.0))
            if _CHILD_SIZE[rock.size] is None:
                continue
            children.extend(
                split_children(hit, (self._next_rock_id, self._next_rock_id + 1))
            )
            self._next_rock_id += 2
        self._bullets = [b for b in self._bullets if b.id not in spent]
        self._rocks = [r for r in self._rocks if r.id not in killed]
        return children

    def _check_ship_hit(self, events: list[AsteroidsEvent]) -> None:
        """Phase 2: the ship against the rocks that survived phase 1, at
        endpoint positions.

        Non-swept on purpose (spec §4): max ship speed plus max rock speed
        is under 2 px per tick against a 4 px smallest combined radius, so
        nothing can tunnel — the ROCK_SPEED comment pins that argument.
        Death clears the ship's whole magazine, which is what keeps the
        controller's bullet-custody invariant true across deaths.
        """
        if self._ship_state != "alive":
            return
        for rock in self._rocks:
            dx, dy = shortest_delta(self._ship_x - rock.x, self._ship_y - rock.y)
            if math.hypot(dx, dy) < SHIP_RADIUS + ROCK_RADIUS[rock.size]:
                self._ship_state = "respawning"
                self._respawn_remaining = RESPAWN_PAUSE_S
                self._bullets = []
                self._thrusting = False  # the flame dies with the ship
                events.append(ShipDestroyed())
                return

    def _clear_wave(self, events: list[AsteroidsEvent]) -> None:
        """The atomic clear: the counter rolls, the seconds register resets,
        the magazine empties and the next wave's schedule is built — all
        inside the tick that landed the 60th kill, so the renderer and
        `decode` only ever see the post-tick state.

        The magazine goes with the wave it was fired into. A bullet that
        outlived its wave could post kill 1 of the NEXT one within a frame or
        two of the clear, showing :01 almost a second before that second
        exists — the seconds register running EARLY, the one direction this
        project forbids. Nothing downstream loses by it: a planner rollout
        terminates at its predicted 60th kill and never models past it.

        The schedule comes from the DERIVED generator, never the session
        stream: wave `i` is `build_wave(random.Random(wave_seed_base + i))`,
        so creating a wave mid-tick costs no draw and the whole future stays
        fixed at construction.
        """
        total = (self._wave_h * 60 + self._wave_m + 1) % (24 * 60)
        self._wave_h, self._wave_m = divmod(total, 60)
        self._kills = 0
        self._bullets = []
        events.append(WaveCleared(self._wave_h, self._wave_m))
        self._wave_index += 1
        wave_rng = random.Random(self._wave_seed_base + self._wave_index)
        # The opening roots are placed clear of wherever the ship finished
        # the minute (spec §4): they are solid one tick from now, which is
        # not enough warning to dodge. Everything later enters as drawn.
        self._pending = [
            entry_clear_of(root, self._ship_x, self._ship_y)
            if root.t <= _TIMER_EPSILON
            else root
            for root in build_wave(wave_rng)
        ]
        self._wave_elapsed_s = 0.0

    def _fire(self, inp: AsteroidsInput, wave_cleared: bool) -> Bullet | None:
        """This tick's shot, if the trigger is down and the sim allows it.

        A dead ship, a live cooldown, a full magazine or a wave clearing THIS
        tick all make `fire` a held trigger: legal input, no bullet, and the
        cooldown untouched, so a refused shot costs the caller nothing. The
        clear case is structural rather than polite — the clear empties the
        magazine precisely so nothing can post a kill into the new wave's
        first frames, and a shot queued after it would walk straight back
        through that door.

        The shot leaves from the nose at a FIXED speed — the ship's own
        velocity is deliberately not added, which is what keeps the planner's
        straight-line ghost exact.
        """
        if (
            not inp.fire
            or wave_cleared
            or self._ship_state != "alive"
            or self._fire_cooldown > _TIMER_EPSILON
            or len(self._bullets) >= MAX_BULLETS
        ):
            return None
        self._fire_cooldown = FIRE_COOLDOWN_S
        cos_h, sin_h = math.cos(self._heading), math.sin(self._heading)
        nose = SHIP_RADIUS + 0.5
        bullet = Bullet(
            id=self._next_bullet_id,
            x=wrap_x(self._ship_x + cos_h * nose),
            y=wrap_y(self._ship_y + sin_h * nose),
            vx=cos_h * BULLET_SPEED,
            vy=sin_h * BULLET_SPEED,
            ttl=BULLET_LIFETIME_S,
        )
        self._next_bullet_id += 1
        return bullet

    def _spawn_roots(self, roots: list[RootSpawn]) -> None:
        for root in roots:
            self._rocks.append(rock_from_root(root, self._next_rock_id))
            self._next_rock_id += 1
