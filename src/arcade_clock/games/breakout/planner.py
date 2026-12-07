"""Pure planning primitives: frame-grid ETAs, one-trip ghosts, the guard,
and the decision layer that reads them.

No RNG, no mutable state, nothing simulated twice. A ghost is `sim.trace`
run over a COPY of the live brick map, so a prediction here is not a model
of the physics — it is the physics (spec §5, "ghosts match reality
exactly"). What this module adds is the two things the tracer deliberately
does not know: which FRAME an in-simulation instant becomes visible on, and
whether that frame is allowed to happen yet. On top of those sit the three
answers the controller and the choreographer ask for — the schedule curve,
the bucket choice, and `assess` — none of which may ever claim more than
the ghosts and the geometry underneath them justify.

The never-early rule is the whole point. A wall clear that renders before
its minute boundary is a lie about the time and the one failure the clock
cannot dress up, so every judgment here converts a collision time to its
presentation frame first and compares that. Raw collision time is never
window-compared: quantization moves a landing EARLIER (the frame that shows
an event is stamped at the START of the tick that simulates it), so a raw
comparison errs in exactly the forbidden direction.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

# `X as X` is the explicit re-export form, for the reason pong/planner.py
# gives at greater length: the landing window and its dust tolerance are the
# platform's (contract.py), but every consumer of this module's arithmetic
# wants them in the same breath, and under mypy strict's
# `no_implicit_reexport` a plain import would make
# `from ...breakout.planner import LANDING_WINDOW_S` an error.
from arcade_clock.games.contract import (
    EDGE_EPSILON as EDGE_EPSILON,
    LANDING_WINDOW_S as LANDING_WINDOW_S,
    Reachability,
    in_landing_window,
    past_landing_window,
)

# ATTACHED_BALL_Y IS the paddle plane: the height an attached ball rides at
# is by construction the height a returning ball meets the paddle at, and
# sim.py deliberately keeps no second constant for it.
from arcade_clock.games.breakout.sim import (
    ATTACHED_BALL_Y,
    BALL_SPEED,
    N_BUCKETS,
    PADDLE_SPEED,
    PADDLE_WIDTH,
    PLAYFIELD_W,
    REACH,
    brick_gap,
    bucket_of,
    exit_velocity,
    trace,
)

# COUPLED to the loop's frame rate, which config exposes as `loop.fps`. This
# is a DUPLICATE of `pong/planner.py`'s `DT`/`ticks_ahead`/`landing_now` —
# that module is the original, and the copy exists because spec §1's
# content-only allowlist forbids a shared platform home for it (Breakout may
# touch only `games/breakout/**` plus its registry entry, and importing
# pong's planner would make Breakout depend on another game). Two facts
# follow: the four lines below must stay behaviourally identical to pong's,
# and the failure of a mismatched frame rate is DIRECTIONAL, exactly as it
# is there —
#
#   fps < 30  ->  real frames are LONGER than DT. An event is visible from
#                 the START of the frame that simulates it, and a longer
#                 frame containing the clear starts EARLIER than the DT-sized
#                 one the guard priced — so the wall can clear BEFORE the
#                 boundary, the one failure the clock cannot explain away.
#   fps > 30  ->  shorter frames start later within the same flight: the
#                 clear is late instead — a missed delivery, not a broken
#                 promise.
#
# The guard against the mismatched pairing is declared on the registry
# entry (`games/registry.py` sets `required_fps=30`, this constant's
# reciprocal, and `__main__._build_scene` enforces it). Change one, change
# both — and change pong's copy too, or the two games disagree about which
# frame renders an event.
DT = 1 / 30

# When the schedule's wall is meant to be down to its last brick: the target
# curve reaches the 1-brick reserve this long BEFORE the deadline and holds
# there (spec §5, amended 2026-08-14). It is a budget in bounces rather than
# a tuning knob — a trip is about two seconds, so twelve seconds is roughly
# six approaches, each offering seven final-brick ETAs, which is the menu
# breadth the delivery argument has always rested on. Shorter and the last
# brick has too few timing options to land inside a 100 ms window; longer and
# the wall sits finished for no reason, which reads as a paddle stalling.
ENDGAME_S = 12.0

# How far ahead a ghost looks. One trip — paddle to wall and back — is well
# under two seconds at 45 px/s, so this is a bounded-work cap rather than a
# planning horizon: it bounds the cost of ghosting seven buckets a tick, and
# a trip that has not come back by then is one the controller cannot plan
# against anyway. It bounds the WHOLE ghost, approach leg included.
MAX_GHOST_S = 6.0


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


def serve_landing(now: float, t_clear: float) -> float:
    """The frame a serve released THIS tick would show the wall clear on.

    One frame later than `landing_now` reads the same ghost, and that frame
    is the whole mechanism: the releasing tick sets the launch velocity
    without advancing the ball (sim.tick), so the flight begins on the next
    tick and a serve ghost — timed from the launch — is measured from there.
    Everything else about the landing is fixed once the ball is attached,
    which is what makes the release instant a continuous handle on WHEN the
    minute is shown: each frame of waiting slides this exactly one frame
    later.

    Note the deliberate contrast with `ghost_trip`'s own note on the same
    frame. A ghost read straight through `landing_now` UNDER-estimates a
    serve's landing by this frame, which can only refuse a trip the guard
    would have allowed; this function is the same fact spent the other way,
    by a caller that is choosing the release frame and therefore has to be
    exact about it.
    """
    return landing_now(now + DT, t_clear)


def in_window_acting(land: float, deadline: float) -> bool:
    """Is this landing DELIVERABLE — may we act on it?

    The early edge is exact and the late edge absorbs float dust, which is
    the contract's acting-vs-judging policy (see contract.EDGE_EPSILON): a
    clear that computes even a femtosecond before the deadline is refused,
    because taking it renders the next minute too soon and nothing can take
    it back, while refusing a landing that is a femtosecond past the late
    edge would throw away a delivery the sim would have made.
    """
    return deadline <= land <= deadline + LANDING_WINDOW_S + EDGE_EPSILON


class TripView(Protocol):
    """The read-set a ghost needs: the ball, the paddle, the wall.

    Structural, so `BreakoutState` satisfies it without being named here and
    a hand-built board is a legal thing to ghost. It is also the honest
    statement of what planning depends on — nothing else in the state can
    change a prediction.
    """

    @property
    def ball_x(self) -> float: ...

    @property
    def ball_y(self) -> float: ...

    @property
    def ball_vx(self) -> float: ...

    @property
    def ball_vy(self) -> float: ...

    @property
    def paddle_x(self) -> float: ...

    def brick_cells(self) -> frozenset[tuple[int, int]]: ...


@dataclass(frozen=True)
class TripGhost:
    """One bucket's one-trip forward simulation, timed from NOW.

    Every time here is seconds from the instant the ghosted state describes,
    never from the paddle exit, because that is what the guard compares:
    `landing_now(now, t)` needs a `t` measured from the same `now` the
    controller was handed. A ghost taken while the ball is in flight
    therefore includes the approach leg it is planned across.

    `bricks` is (row, col, t) in impact order — the trip's whole harvest.
    `t_clear` is what the never-early guard reads, and `clears_wall` is
    derived from it rather than stored beside it: a clear is a time or it is
    nothing, and there is no way to build a ghost that says otherwise.
    `t_return`/`return_x` are where and when the ball next reaches the PADDLE
    PLANE, reported whether or not a parked paddle would be there to meet it;
    `lost` says it would not.
    """

    bricks: tuple[tuple[int, int, float], ...]
    t_clear: float | None
    t_return: float | None
    return_x: float | None
    lost: bool

    @property
    def clears_wall(self) -> bool:
        return self.t_clear is not None


def clear_landing(ghost: TripGhost, now: float) -> float | None:
    """The FRAME this trip's wall clear becomes visible on, or None when it
    clears nothing.

    This module's central derived quantity, and the reason it has a name:
    every judgment about whether a minute is shown too soon compares this and
    never `t_clear` itself, so the rule that raw collision time is never
    window-compared holds structurally rather than by three careful call
    sites remembering to quantize.
    """
    return None if ghost.t_clear is None else landing_now(now, ghost.t_clear)


def clears_early(ghost: TripGhost, deadline: float, now: float) -> bool:
    """Would this trip make the wall clear VISIBLE before its deadline?

    The never-early guard's core, and the one rule behind three behaviours
    (spec §5): the early refusal itself, the armed hold, and the park — a
    parked directive is an hour out, so every clearing trip reads as early
    and the wall simply stays alive.

    The early edge is `deadline` itself, dust refused: this decides an
    ACTION whose early side is a promise, and there is no way back from a
    minute shown too soon.
    """
    land = clear_landing(ghost, now)
    return land is not None and land < deadline


def delivers(ghost: TripGhost, deadline: float, now: float) -> bool:
    """Would this trip land the wall clear INSIDE the landing window?

    The other half of the menu test: `clears_early` says which trips are
    forbidden, this says which one is the delivery. Neither is the negation
    of the other — a trip that clears too LATE is neither early nor a
    delivery, and one that clears nothing is neither either.
    """
    land = clear_landing(ghost, now)
    return land is not None and in_window_acting(land, deadline)


@dataclass(frozen=True)
class _Leg:
    """One straight-through stretch of flight: what it broke, whether it
    emptied the wall, and where it met the paddle plane."""

    bricks: tuple[tuple[int, int, float], ...]
    t_clear: float | None
    cross: tuple[float, float] | None  # (t, x) where it met the paddle plane
    lost: bool


def _crossing(
    t: float, x: float, y: float, vx: float, vy: float, y_end: float
) -> tuple[float, float] | None:
    """Where a straight segment meets the paddle plane on its way down.

    The segment is described by its START (an impact's contact point and
    OUTGOING velocity, which sim.py guarantees describes the ball exactly
    until the next impact) and the y it ends at. Only a downward crossing
    counts: the plane is also passed on the way up out of a paddle exit.
    """
    if vy <= 0.0 or not y < ATTACHED_BALL_Y <= y_end:
        return None
    step = (ATTACHED_BALL_Y - y) / vy
    return t + step, x + vx * step


def _leg(
    x: float,
    y: float,
    vx: float,
    vy: float,
    cells: frozenset[tuple[int, int]],
    paddle_x: float,
    span: float,
    t0: float,
) -> _Leg:
    """Trace one leg and read the trip facts off it, offsetting times by t0.

    The leg ENDS at the paddle plane — a paddle impact, or the loss that
    follows a plane the paddle was not under — because that is where one
    trip ends and the next bucket choice begins. Impacts past it belong to a
    later trip and are dropped rather than credited to this one.

    The crossing is found by walking segments rather than by extrapolating
    back from the loss: between the paddle plane and the loss plane there
    are six pixels in which a steep ball can still catch a side wall, and
    a backward extrapolation through that bounce would report the wrong x.
    """
    impacts = trace(x, y, vx, vy, cells, paddle_x, span)
    bricks: list[tuple[int, int, float]] = []
    remaining = set(cells)
    t_clear: float | None = None
    cross: tuple[float, float] | None = None
    lost = False
    # The segment currently in flight, as (start time, contact point,
    # outgoing velocity) — the leg's own start, then every impact in turn.
    seg = (0.0, x, y, vx, vy)
    for hit in impacts:
        if cross is None:
            cross = _crossing(*seg, hit.y)
        if hit.kind == "paddle":
            break  # the trip ends where the paddle takes the ball back
        if hit.kind == "lost":
            lost = True
            break
        if hit.cell is not None:
            bricks.append((hit.cell[0], hit.cell[1], t0 + hit.t))
            remaining.discard(hit.cell)
            if not remaining:
                # The tracer stops at the removal that empties the wall, so
                # this hit is both the last one and the clearing one. Stop
                # here rather than falling through to the tail check: the
                # sim's next act is to rebuild and park the ball, so a
                # return computed past this point is fiction.
                t_clear = t0 + hit.t
                break
        seg = (hit.t, hit.x, hit.y, hit.vx, hit.vy)
    else:
        # No terminal impact inside the span: the ball may still have passed
        # the plane during the free-flight tail.
        if cross is None:
            t_seg, _, y_seg, _, vy_seg = seg
            cross = _crossing(*seg, y_seg + vy_seg * (span - t_seg))
    return _Leg(
        tuple(bricks),
        t_clear,
        None if cross is None else (t0 + cross[0], cross[1]),
        lost,
    )


def _ghost(leg: _Leg, prior: tuple[tuple[int, int, float], ...]) -> TripGhost:
    """One leg's facts in the shape the guard reads, prefixed by the bricks
    `prior` already took."""
    return TripGhost(
        prior + leg.bricks,
        leg.t_clear,
        None if leg.cross is None else leg.cross[0],
        None if leg.cross is None else leg.cross[1],
        leg.lost,
    )


def next_paddle_crossing(state: TripView) -> tuple[float, float] | None:
    """(seconds from now, x) where the live ball next reaches the paddle
    plane, or None while it is attached or climbing away.

    The intercept baseline's predicted impact point (spec §5, layer 1) and
    the seam a mid-flight `ghost_trip` launches from — one derivation, so
    the paddle chases exactly the point the ghosts were priced at. Reported
    whether or not the paddle is currently under it: it is the answer to
    "where must I be", not "will I be there".
    """
    return _approach(state, state.brick_cells()).cross


def ghost_trip(state: TripView, bucket: int, *, from_serve: bool) -> TripGhost:
    """One bucket's trip, forward-simulated through the sim's own tracer.

    `from_serve=True` launches from the attached ball — (paddle_x,
    ATTACHED_BALL_Y), exactly where the sim parks it — and is the only
    meaningful question while the ball rides the paddle. Note that the
    releasing tick sets the velocity without advancing, so the flight really
    begins one frame after the tick that reads this ghost; the resulting
    error is a frame of UNDER-estimate on every landing, which can only
    refuse a trip the guard would have allowed, never allow an early one.

    `from_serve=False` plans across a live ball: the approach is traced to
    the paddle plane first, and the trip launches from where the ball
    actually crosses it — the point the intercept baseline is steering the
    paddle to. The approach's own brick harvest is part of the ghost,
    because it is part of what the wall will look like when the trip ends,
    and an approach that empties the wall on its own IS a clear the guard
    must see (no bucket can prevent it; only declining the intercept can).
    The trip assumes the striking paddle then stays put, which is the same
    assumption `trace` makes and the same one the controller is responsible
    for making true.
    """
    return _trips(state, (bucket,), from_serve=from_serve)[0]


def _trips(
    state: TripView,
    buckets: Sequence[int],
    *,
    from_serve: bool,
    cells: frozenset[tuple[int, int]] | None = None,
) -> tuple[TripGhost, ...]:
    """`ghost_trip` for several buckets at once, over ONE shared approach.

    The whole menu asks the same question seven times and the answers only
    diverge at the paddle exit: everything before it — the flight up to the
    plane, its brick harvest, the crossing point — is one trace the buckets
    share. Tracing it per bucket would be seven times the work for one
    answer, so the one caller that wants the menu (`choose_bucket`) gets it
    for the price of a single trip plus seven exits.

    `cells` lets a caller that already holds the wall snapshot hand it over
    instead of having a second identical one built from the same state.
    """
    if cells is None:
        cells = state.brick_cells()
    if from_serve:
        return tuple(
            _from_plane(state.paddle_x, state.paddle_x, cells, bucket, 0.0, ())
            for bucket in buckets
        )
    approach = _approach(state, cells)
    if approach.t_clear is not None or approach.cross is None:
        # The approach settles it: the wall empties before the strike, or
        # the ball never reaches the plane inside the horizon. Either way
        # there is no trip to price — the same answer for every bucket, and
        # the approach's own `lost` is not this ghost's news, since the
        # approach is what the paddle is being steered to meet. It reports
        # unlost and lets `return_x` speak.
        return (_ghost(replace(approach, lost=False), ()),) * len(buckets)
    t_cross, x_cross = approach.cross
    left = cells - {(row, col) for row, col, _ in approach.bricks}
    return tuple(
        _from_plane(x_cross, state.paddle_x, left, bucket, t_cross, approach.bricks)
        for bucket in buckets
    )


def _approach(state: TripView, cells: frozenset[tuple[int, int]]) -> _Leg:
    """The live ball's flight up to the paddle plane — the leg every
    mid-flight ghost is planned across, and on its own the intercept
    baseline's answer."""
    return _leg(
        state.ball_x,
        state.ball_y,
        state.ball_vx,
        state.ball_vy,
        cells,
        state.paddle_x,
        MAX_GHOST_S,
        0.0,
    )


def _from_plane(
    x: float,
    paddle_x: float,
    cells: frozenset[tuple[int, int]],
    bucket: int,
    t0: float,
    prior: tuple[tuple[int, int, float], ...],
    span: float | None = None,
) -> TripGhost:
    """The trip a paddle exit at `x` and time `t0` flies, prefixed by the
    bricks `prior` already took.

    The return is tested against the paddle where it is NOW, not against
    where the strike will have put it — the paddle's position at the return
    is a free variable the controller owns, so the only honest reading of
    `lost` is "a paddle that does not move misses this return", which is
    also the one a parked-paddle replay can check. It costs nothing else:
    the paddle can only touch a trip at its final plane crossing, so
    `paddle_x` changes the terminal's KIND and never the flight, the
    harvest, or `t_return`/`return_x` — which are the fields telling the
    controller where it has to be.

    `span` is how far past `t0` to look, defaulting to whatever is left of
    the one-trip horizon. The endgame lookahead overrides it: its second leg
    starts where the first one ended, so measuring its span from `now` would
    leave a long first trip with almost no second one to look at.
    """
    vx, vy = exit_velocity(bucket)
    return _ghost(
        _leg(
            x,
            ATTACHED_BALL_Y,
            vx,
            vy,
            cells,
            paddle_x,
            MAX_GHOST_S - t0 if span is None else span,
            t0,
        ),
        prior,
    )


# --------------------------------------------------------------------------
# Where the paddle has to stand — the geometry that turns an exit bucket into
# a position, and the fact that some positions are off the panel.


def band_center(bucket: int) -> float:
    """The middle of the hit-offset band that quantizes to `bucket`.

    Aim at band CENTRES, never at band edges. Ghost and reality agree here to
    the last bit — they are the same code over the same numbers — but the
    edge between two buckets is decided on that last bit, and a strike that
    lands one ulp across it flies a trip the guard priced for its neighbour.
    A centre is three quantization steps of paddle position clear of both
    edges, and the widest of them (|offset| = 6/7) still leaves a pixel of
    paddle before the REACH edge where contact itself is decided.
    """
    return 2.0 * (bucket + 0.5) / N_BUCKETS - 1.0


def aim_x(impact_x: float, bucket: int) -> float:
    """Where the paddle must stand for a ball crossing at `impact_x` to leave
    in `bucket`, clamped exactly as the sim clamps a paddle.

    The clamp never costs contact: the aim is at most REACH from the impact
    point, and an impact point far enough out for the clamp to bite is by
    then within REACH of the end of the paddle's travel. What it can cost is
    the BUCKET — which is why every caller re-quantizes the clamped position
    before trusting it, and why `realizable_buckets` exists.

    The travel is the panel's own (`PLAYFIELD_W`, absolute per sim.py), not a
    caller's: this game has one panel size, and a paddle clamped to anything
    else would be a paddle the sim never produces.
    """
    half = PADDLE_WIDTH / 2
    return min(max(impact_x - band_center(bucket) * REACH, half), PLAYFIELD_W - half)


def realizable_buckets(impact_x: float) -> tuple[int, ...]:
    """The exits a paddle can actually produce at this impact point.

    An exit is a paddle POSITION — the offset the ball strikes at is what
    quantizes into a bucket — and the paddle may not stand outside the panel,
    so within REACH of a wall the outermost buckets on that side have no
    legal stance at all: their aim point clamps back onto the panel and the
    ball leaves in a different bucket entirely. A bucket is on this list when
    the clamped aim still quantizes to it, which is exactly the test "the
    paddle can stand where this exit requires".

    Never empty: whatever the clamp lands on quantizes to something, and that
    something is by construction its own aim point.
    """
    return tuple(
        bucket
        for bucket in range(N_BUCKETS)
        if bucket_of((impact_x - aim_x(impact_x, bucket)) / REACH) == bucket
    )


# --------------------------------------------------------------------------
# The decision layer: what to do with the menu, and what to admit about it.


def endgame_start(deadline: float) -> float:
    """When a minute's endgame hold begins — `T_endgame` of spec §5.

    One name for the instant three decisions turn on: the schedule reaches
    its 1-brick reserve here and holds, the chooser's return-time steering
    only runs from here, and the controller's timed-serve machinery is
    staged only from here. They are the same window by design, so they read
    the same function rather than three copies of one subtraction.
    """
    return deadline - ENDGAME_S


def target_remaining(total: int, level_start: float, deadline: float, t: float) -> int:
    """How many bricks the schedule wants still standing at `t` (spec §5).

    Piecewise: the level's wall is spent linearly from `total` down to the
    1-brick reserve at `T_endgame = deadline - ENDGAME_S`, and from there the
    curve HOLDS at 1 until the deadline. The floor of 1 is the point of the
    curve rather than a guard on it — the last brick is the one whose removal
    SHOWS the minute, so the schedule reserves it for the window instead of
    letting a fat harvest spend it early — and the hold is what leaves time
    to place it.

    The hold is the amendment of 2026-08-14 and it was measured, not
    designed: the original curve declined to the deadline itself, so it only
    demanded the reserve in the final ~1.5 s while endgame harvest runs about
    one brick per two-second trip. Walls arrived at the deadline two to five
    bricks thick, no single trip could empty one, and delivery measured ~1%.
    Reaching the reserve ENDGAME_S early is what buys the ETA menu the
    bounces it was always argued from; during the hold the ahead branch flies
    unlucky trips and the guard forbids the early final hit, which is the
    behaviour §5 describes.

    Both terms are the LEVEL's own, never a nominal minute. `total` is what
    the board held when the level started — the depleted count for a session
    that opened mid-minute — and the pre-endgame span is what that level
    actually has before the hold begins. That span is clamped to a second, so
    a level that opens inside its own endgame degenerates to hold-at-1
    immediately (sprint to the reserve, then time it) instead of dividing by
    zero or inverting.
    """
    endgame = endgame_start(deadline)
    if t >= endgame:
        return 1
    return max(1, round(total * (endgame - t) / max(1.0, endgame - level_start)))


def choose_bucket(
    state: TripView,
    deadline: float,
    now: float,
    *,
    total: int,
    level_start: float,
    from_serve: bool,
    buckets: Sequence[int] | None = None,
) -> int | None:
    """Which exit bucket to take — or None when every one of them is barred.

    The greedy rule of spec §5, in the order that keeps the guard absolute:

    1. Drop every bucket whose ghost would make the wall clear VISIBLE
       before the deadline. A barred bucket is never chosen, whatever the
       schedule would gain by it; this is the never-early rule, and it is
       also the park behaviour and the armed hold, since a deadline an hour
       out bars every clearing trip there is.
    2. Take a DELIVERY if the survivors hold one — a ghost whose clear lands
       inside the window is the thing this whole layer exists to find, so it
       outranks the schedule, which by then is down to its reserved brick
       and would be arguing for a flub. Ties go to the lowest bucket, the
       fixed order every tie here breaks by.
    3. Otherwise fall back on the schedule. Each candidate is classified at
       ITS OWN horizon — BEHIND when the wall STANDING NOW is over what the
       curve wants at that trip's return — because trips here differ in
       length by a factor of four and the curve moves between the short
       one's return and the long one's, so classifying them at one shared
       instant would compare them unfairly. If ANY candidate comes back
       behind, the wall is running late and the BIGGEST harvest among the
       behind ones is taken; if none does, the wall is at or under target
       everywhere it could be judged and the SMALLEST harvest is taken
       instead — the zero-brick "unlucky" trip whenever one is on the menu.
       Ties go to the lowest bucket, here as everywhere.

       The classification is on STANDING and not on what a trip would leave
       (amended 2026-08-14, measured): scoring the leftover made the one
       trip that reaches the reserve classify itself as ahead — succeeding
       is what put it at target — so at reserve-plus-one the behind branch
       could only ever choose among the trips that changed nothing, and the
       wall parked there for the whole endgame in 37 of 40 measured minutes.
       Reading the wall instead lets the catch-up trip through.

       Note what this deliberately is NOT: a distance to the curve. The
       biggest harvest on the menu often belongs to a trip that overshoots
       the target, and while the wall is behind, §5 says spend it.
    4. Inside the endgame hold, with the wall already at its reserve and no
       delivery on the menu, the ahead branch's trips all break nothing and
       the choice between them is a choice of RETURN TIME. There it is made
       by looking one trip further: `_steer_by_return_time`. Spec §5's
       endgame steering, and the reason it is here rather than in the
       controller is that it is the same greedy schedule question — which
       trip to fly — asked with a clock instead of a brick count.
    5. None when the guard barred all seven. That is a real answer and the
       controller's terminal-safety signal (spec §5): there is no legal
       bucket, so the paddle declines the intercept and the neutral
       `BallLost` returns the game to the inherently safe serving state.

    `buckets` narrows the menu to the exits the CALLER can actually fly, and
    all seven is only the default. The one thing this module cannot know is
    where the paddle is allowed to stand: an exit is produced by placing the
    paddle at an offset under the ball, and near a wall the offsets that
    would produce the low buckets lie off the panel. Choosing among all
    seven and letting the caller substitute the nearest legal exit is not a
    smaller version of this rule, it is a different one — measured, it walks
    the ball into a sterile vertical rally against the side wall and stops
    spending the wall at all — so the restriction belongs HERE, where the
    schedule can pick the best trip that is actually available.

    The schedule comparison is the one place raw ghost time is used rather
    than its presentation frame, and deliberately: this is a smooth
    heuristic about how fast to spend a wall over tens of seconds, not a
    judgment about which frame shows an event. Every judgment that decides
    whether a minute is shown too soon goes through `clears_early` and
    `delivers`, which quantize.
    """
    menu = tuple(range(N_BUCKETS) if buckets is None else buckets)
    cells = state.brick_cells()
    ghosts = _trips(state, menu, from_serve=from_serve, cells=cells)
    allowed = [
        (bucket, ghost)
        for bucket, ghost in zip(menu, ghosts)
        if not clears_early(ghost, deadline, now)
    ]
    if not allowed:
        return None
    for bucket, ghost in allowed:
        if delivers(ghost, deadline, now):
            return bucket
    standing = len(cells)

    def is_behind(ghost: TripGhost) -> bool:
        return standing > target_remaining(
            total, level_start, deadline, now + _trip_end(ghost)
        )

    behind = [candidate for candidate in allowed if is_behind(candidate[1])]
    if behind:
        return max(behind, key=lambda c: (len(c[1].bricks), -c[0]))[0]
    if now >= endgame_start(deadline):
        steered = _steer_by_return_time(state, allowed, deadline, now)
        if steered is not None:
            return steered
    return min(allowed, key=lambda c: (len(c[1].bricks), c[0]))[0]


def _steer_by_return_time(
    state: TripView,
    allowed: Sequence[tuple[int, TripGhost]],
    deadline: float,
    now: float,
) -> int | None:
    """Endgame steering: the flub whose RETURN sets up a delivery (spec §5).

    Inside the hold the schedule has nothing left to say — the wall is at its
    reserve, every trip that is not the final hit breaks nothing, and the old
    rule broke that tie by bucket number. But the tie is not about bricks at
    all, it is about WHEN the ball comes back, and that is the one thing the
    controller can still choose: a one-trip menu decides where the ball goes
    and never when it arrives to a tenth of a second, which is why delivery
    measured ~5% while the wall sat finished for the whole endgame.

    So each flub is priced by the trip AFTER it. The board cannot change in
    between (at the reserve a non-clearing trip breaks nothing), and the next
    trip launches from exactly this ghost's `return_x`, so the second leg is
    not an estimate — it is the same tracer over the same board, and its
    landing frame is computed from the SAME `now`. Quantization makes that
    identical to what the next approach will compute for itself: both are
    `now + (ceil(T/DT) - 1) * DT` for the same absolute instant T.

    The first flub (lowest bucket, the fixed tie-break) whose next trip can
    put the final brick inside the window wins. Nothing is promised by it:
    the delivery is still taken by the delivering-bucket fast path when that
    next approach comes around, under the same guard as everything else. If
    no flub sets one up, the caller falls back on the plain rule.

    One limit is deliberate: it runs ONLY inside the hold — outside it the
    schedule owns the choice and this would be a second, quieter schedule.
    """
    for bucket, ghost in allowed:
        if ghost.bricks:
            continue  # only the flubs steer; a harvest is the schedule's call
        if sets_up_delivery(state, ghost, deadline, now):
            return bucket
    return None


def sets_up_delivery(
    state: TripView, ghost: TripGhost, deadline: float, now: float
) -> bool:
    """Could the trip AFTER this one land the final brick inside the window?

    The steering's own test, public because the controller asks it too: before
    it spends an intercept on the timed serve-release setup (spec §5's hybrid
    delivery) it has to know whether a rally plan is already in the air, and
    "the trip I am about to fly sets one up" is exactly that question.
    """
    if ghost.t_return is None or ghost.return_x is None:
        return False
    return any(
        delivers(follow, deadline, now)
        for follow in _next_trips(state.brick_cells(), ghost, state.paddle_x)
    )


def _next_trips(
    cells: frozenset[tuple[int, int]], ghost: TripGhost, paddle_x: float
) -> Iterator[TripGhost]:
    """Every trip the ball could fly out of `ghost`'s return, timed from the
    same origin as `ghost` itself.

    Only the exits the paddle will be able to stand for are offered, because
    an exit it cannot reach is not a plan (`realizable_buckets`), and the
    horizon is a fresh MAX_GHOST_S measured from the return — the second leg
    starts where the first one ended, so sharing the first leg's budget would
    price a long trip's successor as impossible rather than long.
    """
    assert ghost.t_return is not None and ghost.return_x is not None
    for bucket in realizable_buckets(ghost.return_x):
        yield _from_plane(
            ghost.return_x,
            paddle_x,
            cells,
            bucket,
            ghost.t_return,
            (),
            span=MAX_GHOST_S,
        )


def _trip_end(ghost: TripGhost) -> float:
    """Seconds from now to where a trip's story ends — the instant the
    schedule is asked about.

    Normally the return to the paddle plane, because that is where the next
    bucket choice is made. A trip that empties the wall has no return (the
    sim rebuilds instead of flying on), so it is priced at its clear; one
    that does neither inside the horizon is priced at the horizon, the far
    edge of what was looked at.
    """
    if ghost.t_return is not None:
        return ghost.t_return
    if ghost.t_clear is not None:
        return ghost.t_clear
    return MAX_GHOST_S


def assess(state: TripView, deadline: float, now: float) -> Reachability:
    """Can the wall still clear inside the window? Spec §6's tri-state, with
    each answer held to its own standard of proof.

    "unreachable" is a STRUCTURAL impossibility proof and nothing else. The
    ball closes distance no faster than the quicker of flying (BALL_SPEED)
    and being carried by the paddle (PADDLE_SPEED, attached only), so it
    cannot touch any brick sooner than the straight line to the nearest one
    at that speed, and the wall cannot clear before it touches one; if the
    frame that would show that
    soonest-possible contact is already past the window, no clear can land
    inside it, whatever the ball bounces off on the way. Nothing empirical,
    no calibrated rate, and never "too many bricks left" — that is a guess,
    and the third state exists so a guess never has to be dressed as a
    proof.

    "reachable" is constructive and nothing else: some bucket's ghost — the
    sim's own tracer run forward from here — lands the clear inside the
    window. Not "no proof against it", which is what the director would then
    plan on; a board that has merely not been disproven is unknown. The
    window test is the contract's JUDGING form, dust absorbed at both edges,
    where `choose_bucket` uses `delivers`'s hard early edge: this reports
    whether an outcome can still land, while that DECIDES to spend a trip on
    one. The difference is an ulp at the edges and it errs towards
    reachable, which is the side the contract picks for a question that only
    informs (contract.py, acting-vs-judging).

    Two details decide the direction this can err in, and both are chosen so
    it errs towards unknown. The distance is measured to the brick's rect
    INFLATED by the ball's half-size, because the ball's centre only has to
    reach that surface — measuring the raw rect would overstate every trip
    by a pixel and could disprove a board that delivers. And the comparison
    is made on the frame grid like every other landing in this module, since
    quantization moves a landing EARLIER: a flight whose raw arrival is past
    the window's end can still be SHOWN inside it, so comparing raw time
    would again disprove a board that delivers.
    """
    soonest = _soonest_brick(state)
    if soonest is None:
        # No bricks is not a proof of anything. The sim rebuilds inside the
        # tick that empties the wall, so this is a state the director never
        # sees, and inventing an answer for it would be the invention §6
        # exists to forbid.
        return "unknown"
    if past_landing_window(landing_now(now, soonest), deadline):
        return "unreachable"
    if deadline - now > MAX_GHOST_S:
        # No CONSTRUCTIVE proof can exist out here, so there is nothing for
        # the menu to find: a ghost's clear is at most MAX_GHOST_S away by
        # construction, and quantization only moves a landing EARLIER, so no
        # ghost can land inside a window that has not even opened by the
        # horizon. The disproof above has already had its say, which leaves
        # "unknown" — the same answer the menu would reach, without the seven
        # traces it would take to reach it. This is `assess`'s common case
        # (the director asks every unparked tick, most of them a whole minute
        # out) and it is most of Breakout's per-frame CPU.
        return "unknown"
    menu = _trips(state, range(N_BUCKETS), from_serve=_attached(state))
    if any(_lands_in_window(ghost, deadline, now) for ghost in menu):
        return "reachable"
    return "unknown"


def _lands_in_window(ghost: TripGhost, deadline: float, now: float) -> bool:
    """`delivers` asked the JUDGING way — the same clear, the same frame,
    the contract's both-edges-dusted window instead of the acting one."""
    land = clear_landing(ghost, now)
    return land is not None and in_landing_window(land, deadline)


def _attached(state: TripView) -> bool:
    """Is the ball riding the paddle rather than flying?

    `vy == 0` is the exact test, not an approximation of one: a live ball
    always carries the full BALL_SPEED and every exit angle is at least 34
    degrees off the horizontal, while a reflection only ever negates a
    component — so a zero vertical speed happens nowhere but where
    `sim._rest_ball` put it. It is also the only phase question this module
    needs: an attached ball is planned from a serve, a flying one across its
    approach.
    """
    return state.ball_vy == 0.0


def _soonest_brick(state: TripView) -> float | None:
    """Seconds before the ball could FIRST touch any remaining brick, or
    None on an empty wall.

    A hard lower bound and nothing more: the straight line from the ball's
    current position to the nearest point of the nearest brick's inflated
    rect, divided by the fastest that distance can possibly be closed. Every
    real path is at least this long, which is what makes it a proof rather
    than an estimate.

    A FLYING ball closes it at BALL_SPEED and nothing else — the magnitude is
    constant, bricks never speed it up, and a bounce only redirects it. An
    ATTACHED ball is measured from the paddle, since that is where it will be
    released from, but the divisor there is `max(BALL_SPEED, PADDLE_SPEED)`
    and not BALL_SPEED: the paddle CARRIES the attached ball at PADDLE_SPEED
    (60 px/s, faster than the ball flies), so a carry-then-release path can
    close the distance quicker than any flight would. The bound must be a
    lower bound over carry AND flight, so it takes the faster of the two.
    Erring high here is not conservative, it is unsound — it would let
    `unreachable` disprove a board that still delivers.
    """
    cells = state.brick_cells()
    if not cells:
        return None
    if _attached(state):
        x, y = state.paddle_x, ATTACHED_BALL_Y
        speed = max(BALL_SPEED, PADDLE_SPEED)
    else:
        x, y = state.ball_x, state.ball_y
        speed = BALL_SPEED
    return min(brick_gap(cell, x, y) for cell in cells) / speed
