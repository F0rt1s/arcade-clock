"""Pure delivery planning: land a scoring event on a deadline via inputs.

No RNG, no mutable state. Both controllers and the choreographer derive the
same plan from the same (state, deadline, now) — the ball is the shared
memory, so the plan is physically latched once the final return is struck.
All times are seconds on the loop's monotonic clock; landing instants are
tick-quantized (the event becomes visible at the frame that simulates it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# `X as X` is the explicit re-export form. The landing window, its judging
# predicates and the reachability vocabulary are the platform's (contract.py),
# but every consumer of this module's arithmetic wants them in the same
# breath, so planner keeps the names — and under mypy's strict
# `no_implicit_reexport` a plain import would make
# `from ...planner import LANDING_WINDOW_S` an error for any type-checked
# importer.
from arcade_clock.games.contract import (
    EDGE_EPSILON as EDGE_EPSILON,
    LANDING_WINDOW_S as LANDING_WINDOW_S,
    Reachability as Reachability,
    in_landing_window as in_landing_window,
    past_landing_window as past_landing_window,
)
from arcade_clock.games.pong.sim import (
    BALL_SIZE,
    MAX_ANGLE,
    MAX_SPEED,
    PADDLE_HEIGHT,
    PADDLE_INSET,
    PADDLE_SPEED,
    PADDLE_WIDTH,
    REACH,
    SERVE_SPEED,
    SPEEDUP,
    PongState,
    Side,
    face_x,
    opponent,
)

# COUPLED to the loop's frame rate, which config exposes as `loop.fps`
# (settable 1..1000, default 30). Every landing instant here is quantized to
# this tick — `ticks_ahead` and `landing_now` answer "which FRAME renders the
# event", not "which second" — so if the loop runs at some other rate this
# constant is simply wrong, and the failure is DIRECTIONAL:
#
#   fps < 30  ->  real frames are LONGER than DT. The event is visible from
#                 the START of the frame that simulates it, and a longer frame
#                 containing the landing starts EARLIER than the DT-sized one
#                 the planner priced — so the score can appear BEFORE the
#                 deadline, the one failure the clock cannot explain away.
#   fps > 30  ->  shorter frames start later within the same flight: the
#                 landing is late instead — a missed delivery, not a broken
#                 promise.
#
# Do NOT "clean this up" into a bare literal or fold it into a helper: this
# comment is what records that the planner is not rate-agnostic. The guard
# that refuses the mismatched pairing is declared on Pong's registry entry —
# `games/registry.py` sets `required_fps=30`, this constant's reciprocal, and
# `__main__._build_scene` enforces it. Change one, change both.
DT = 1 / 30
_BALL_HALF = BALL_SIZE / 2

def _in_window(land: float, deadline: float) -> bool:
    """Is this landing DELIVERABLE — may we act on it?

    The early edge is exact, because acting on it means the loser steps aside
    and the rally is spent: a shot that computes even 4e-16 s early must be
    refused and returned instead. The contract's `in_landing_window` is the
    same question asked diagnostically (`assess` reporting whether the
    outcome can still land), where this asymmetry would be a lie: rounding
    against ourselves there throws away a delivery the sim would have made
    and swaps the session over a landing that was on the deadline to within
    a nanosecond, while the paired `advise` still refuses to act on it.
    """
    return deadline <= land <= deadline + LANDING_WINDOW_S + EDGE_EPSILON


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


def predict_crossing_y(state: PongState, plane_x: float) -> float:
    """Exact crossing y at the given plane: linear motion folded at walls.

    Valid while velocity is constant, which it is between hits — the sim
    uses the same linear model and the same `face_x` plane (swept
    collisions), so this never disagrees with the physics. Reads only the
    ball fields and `height`, so any object exposing those works.
    """
    t = (plane_x - state.ball_x) / state.ball_vx
    raw = state.ball_y + state.ball_vy * t
    lo = _BALL_HALF
    hi = state.height - _BALL_HALF
    span = hi - lo
    folded = (raw - lo) % (2.0 * span)
    if folded > span:
        folded = 2.0 * span - folded
    return folded + lo


def heading(state: PongState, side: Side) -> bool:
    """Is the ball flying toward this side? The one spelling of the
    side/direction convention — controllers and planner both read it here."""
    return state.ball_vx < 0 if side == "left" else state.ball_vx > 0


def _exit_time(state: PongState, side: Side) -> float:
    """Sim-seconds for the ball center to cross fully past `side`'s outer
    edge at current velocity — callers guarantee it is heading there."""
    edge_x = -_BALL_HALF if side == "left" else state.width + _BALL_HALF
    return (edge_x - state.ball_x) / state.ball_vx


def exit_rel(state: PongState, loser: Side) -> float | None:
    """Sim-seconds until the ball fully exits past the loser's edge, if the
    ball is heading there and nobody intervenes."""
    if state.serving or not heading(state, loser):
        return None
    return _exit_time(state, loser)


def strike_rel(state: PongState, scorer: Side) -> float | None:
    """Sim-seconds until the ball reaches the scorer's paddle plane, or None
    when no strike lies ahead — the ball heads away, or it has already passed
    the plane. A plane behind the ball yields a NEGATIVE time, and consuming
    that as a strike still to come is how a lost rally used to read as
    reachable."""
    if state.serving or not heading(state, scorer):
        return None
    t = (face_x(scorer, state.width) - state.ball_x) / state.ball_vx
    return t if t > 0.0 else None


def committed_exit(state: PongState) -> tuple[Side, float] | None:
    """(side scored ON, exact sim-seconds to its exit) once no input can
    prevent it: the ball is past that paddle's plane and still heading out,
    so the sim's swept collision can never register the hit (it rejects
    negative impact times). The landing is then exact, not merely earliest —
    the distinction `assess` needs to tell "soonest possible" from "already
    decided"."""
    if state.serving:
        return None
    side: Side = "left" if state.ball_vx < 0 else "right"
    plane = face_x(side, state.width)
    past = state.ball_x < plane if side == "left" else state.ball_x > plane
    if not past:
        return None
    return side, _exit_time(state, side)


@dataclass(frozen=True)
class Advice:
    loser_miss: bool             # loser steps aside on this approach
    scorer_offset: float | None  # contact offset (ball_y - paddle_y) to strike with
    loser_offset: float | None = None  # loser's aim delta on a NON-final return


def advise(state: PongState, deadline: float, now: float, scorer: Side) -> Advice:
    loser = opponent(scorer)
    t_exit = exit_rel(state, loser)
    if t_exit is not None:
        land = landing_now(now, t_exit)
        if now > deadline:
            miss = land >= deadline  # expired: deliver ASAP (trivially true)
        else:
            # Live deadline: miss ONLY into the landing window. An approach
            # predicted late is returned — a deliberate late score is as
            # wrong as an early one; shaping or the fallback handles it.
            miss = _in_window(land, deadline)
        t_loser = strike_rel(state, loser)
        aim = (
            None
            if miss or t_loser is None
            else _choose_loser_offset(state, loser, deadline, now, t_loser)
        )
        return Advice(loser_miss=miss, scorer_offset=None, loser_offset=aim)
    t_strike = strike_rel(state, scorer)
    if t_strike is None:
        return Advice(False, None)
    return Advice(False, _choose_offset(state, scorer, deadline, now, t_strike))


# How much contact margin the planner keeps in hand: purely a float-dust guard
# on the sim's inclusive `<= REACH` collision test, so that a contact planned
# AT the limit cannot be turned into a missed delivery by a rounding ulp.
# Measured planned-vs-realized contact error under analog throttle is
# 1.78e-15 px (57 delivery strikes, 12 seeds), so 0.5 px is fourteen orders of
# magnitude of headroom.
#
# It was 1.0 px while paddles moved on a PADDLE_SPEED*dt lattice (1.5 px per
# tick) and this band had to absorb a real settle error — that is the era the
# earlier "6.5 tripled the wrong-side count" measurement belongs to. Analog
# throttle retired the lattice, and re-measuring the cap on top of the
# interval lookahead showed zero wrong-side at every value up to REACH itself.
# The band is now sized against float dust alone, and the 0.5 px it costs buys
# the delivery rate: the reachable landing bands stretch as 1/cos(_AIM_LIMIT),
# so this constant sets how wide the holes between them are.
#
# Measured on the HARNESS SWEEP (test_delivery_reachability_sweep: 576 cells,
# of which 288 have leads >= 6 s; a cold directive per cell, no director in the
# loop) — at 1.0 the holes swallow 48 of those 288 long-lead cells, 240/288 =
# 83.3% delivered; at 0.5 they close to 18, 270/288 = 93.8%. That is the pin
# the suite asserts. It is NOT the wired rate: the running clock issues its
# directives ~60 s ahead and replans every tick, and measures 90.9% of minute
# boundaries delivered by rally (40/44, eight probes of 5.5 virtual minutes) —
# a different question with a different denominator. See the round-4/5 reports
# for the arithmetic — a serve-adjacent 6 s deadline needs a 6.49 px contact,
# which 6.0 could not ask for.
_CONTACT_MARGIN = 0.5

# The steepest contact the planner may ask for.
_AIM_LIMIT = REACH - _CONTACT_MARGIN  # 6.5 px
_OFFSET_STEP = 0.25                     # planning granularity, px
_REACH_SAFETY = 0.9                     # fraction of travel time assumed usable

# Every leg of a rally is a straight flight of a fixed x-distance, so its
# duration is dist / (cos(aim) * speed): flat is the fastest it can be flown
# and `_AIM_LIMIT` the slowest, a factor 1/_COS_LIMIT longer. That single ratio
# is what makes the lookahead below arithmetic rather than search.
_COS_LIMIT = math.cos(_AIM_LIMIT / REACH * MAX_ANGLE)

# How far the chain search looks. A leg is at least _plane_dist/MAX_SPEED =
# 0.77 s, so 64 legs reach ~50 s — far past COMMIT_WINDOW_S, the only horizon a
# live directive can present. A deadline beyond even that is not unreachable,
# merely distant, and the scan falls through to a flat aim rather than to None.
_MAX_CHAIN_LEGS = 64


def _after_hit(speed: float) -> float:
    return min(speed * SPEEDUP, MAX_SPEED)


def _angle(offset: float) -> float:
    return (offset / REACH) * MAX_ANGLE


def _flight(dist: float, offset: float, speed_after: float) -> float:
    return dist / (math.cos(_angle(offset)) * speed_after)


def _exit_dist(width: float) -> float:
    return width - PADDLE_INSET - PADDLE_WIDTH          # plane -> far edge (60)


def _plane_dist(width: float) -> float:
    return width - 2 * (PADDLE_INSET + PADDLE_WIDTH + _BALL_HALF)  # plane -> plane (54)


# Every contact offset the planner will consider, ignoring reachability.
_OFFSET_GRID = tuple(
    i * _OFFSET_STEP
    for i in range(-int(_AIM_LIMIT / _OFFSET_STEP), int(_AIM_LIMIT / _OFFSET_STEP) + 1)
)


def _settleable(state: PongState, side: Side, t_strike: float) -> tuple[float, float] | None:
    """The closed interval of contact offsets this paddle can settle on before
    the strike, or None when it cannot reach the ball at all.

    The single definition of what a delivering paddle can do, and it is an
    interval rather than a lattice: under analog throttle a paddle stops
    exactly on its target, so snapping a wanted aim to the planning grid throws
    away timing the paddle could genuinely have flown — on a final approach,
    the difference between landing in the window and handing the rally another
    whole cycle. `_grid_within` is the enumerable view of this same interval,
    used only where the objective is a step function of the offset and there is
    nothing to solve; see `_choose_offset`'s COMMIT branch.
    """
    paddle_y = state.left_paddle_y if side == "left" else state.right_paddle_y
    crossing = predict_crossing_y(state, face_x(side, state.width))
    half = PADDLE_HEIGHT / 2
    budget = PADDLE_SPEED * t_strike * _REACH_SAFETY
    rest_lo = max(half, paddle_y - budget)
    rest_hi = min(state.height - half, paddle_y + budget)
    lo = max(-_AIM_LIMIT, crossing - rest_hi)
    hi = min(_AIM_LIMIT, crossing - rest_lo)
    return (lo, hi) if lo <= hi else None


def _grid_within(bounds: tuple[float, float]) -> list[float]:
    """The planning grid restricted to what the paddle can settle on: the
    enumerable view of `_settleable`, for the one branch that must search."""
    lo, hi = bounds
    return [o for o in _OFFSET_GRID if lo <= o <= hi]


def _offset_at(cos_aim: float) -> float:
    """Inverse of `_angle`: the contact magnitude that flies at this cosine,
    clamped to the aim the planner is allowed to ask for."""
    return math.acos(min(max(cos_aim, _COS_LIMIT), 1.0)) / MAX_ANGLE * REACH


def _phase_aim(
    width: float,
    t_first: float,
    speed_pre: float,
    exit_first: bool,
    deadline: float,
    now: float,
) -> float | None:
    """The contact magnitude every leg of the shortest reaching chain must fly.

    Interval lookahead, and the whole of the phase-walking policy. A rally is a
    chain of legs; each leg's duration is continuously tunable between flat
    (fastest) and `_AIM_LIMIT` (a factor 1/_COS_LIMIT slower). So the landings
    reachable by exactly `leg` legs form one closed interval
    `[lo, lo/_COS_LIMIT]`, and what the rally can reach overall is the union of
    those bands over the leg indices that end at a scorer's exit. The bands are
    sparse early — a gap sits between the first two — and overlap from about
    four seconds out, which is why long leads are the easy case, not the hard
    one.

    Pick the SMALLEST chain whose band meets the landing window, then fly every
    one of its legs at the SAME angle. A chain flown at constant cos scales its
    total duration by exactly 1/cos, so one angle both selects the chain and
    places the landing where we want it inside the window — no per-leg
    bookkeeping, and no shared memory between the two paddles: each striker
    re-derives the identical angle from its own view of the ball, and rounding
    that one leg leaves behind is re-absorbed by the next, because the next
    solves the same equation against what is actually left.

    `None` means no chain reaches: the window is already behind the earliest
    landing, or it falls in a gap between two bands. Both are honest "arm the
    fallback" answers, and `assess` reads them as exactly that.
    """
    win_lo = deadline - (now + t_first)  # the window, measured from the strike
    exit_leg = 0 if exit_first else 1    # which legs end at the scorer's exit
    speed = _after_hit(speed_pre)
    exit_d, plane_d = _exit_dist(width), _plane_dist(width)
    plane_total = 0.0                    # flat seconds for the legs before it
    for leg in range(_MAX_CHAIN_LEGS):
        if (leg - exit_leg) % 2 == 0:
            lo = plane_total + exit_d / speed
            hi = lo / _COS_LIMIT
            if hi >= win_lo:
                # First band that can reach this far. Anything shorter lands
                # before the deadline; anything longer starts later still, so
                # if this one begins past the window nothing meets it at all.
                if past_landing_window(lo, win_lo):
                    return None
                want = min(max(win_lo + LANDING_WINDOW_S / 2, lo), hi)
                return _offset_at(lo / want)
        plane_total += plane_d / speed
        speed = _after_hit(speed)
    return 0.0  # past the search horizon: distant, not unreachable — play on


def _pick_offset(bounds: tuple[float, float], aim: float) -> float:
    """The settleable contact closest to the chain's aim.

    Magnitude is what carries the timing — flight goes as 1/cos and cos is
    even — so the two signs price identically and only reachability separates
    them. Ties go to the negative side, the tie-break every planner aim has
    resolved to since the offsets were a grid.
    """
    lo, hi = bounds
    down = min(max(-aim, lo), hi)
    up = min(max(aim, lo), hi)
    return down if abs(abs(down) - aim) <= abs(abs(up) - aim) else up


def _choose_offset(
    state: PongState, scorer: Side, deadline: float, now: float, t_strike: float
) -> float | None:
    bounds = _settleable(state, scorer, t_strike)
    if bounds is None:
        return None  # natural play; nothing settleable this approach
    speed = math.hypot(state.ball_vx, state.ball_vy)
    speed_after = _after_hit(speed)

    def land(o: float) -> float:
        return landing_now(now, t_strike + _flight(_exit_dist(state.width), o, speed_after))

    # COMMIT alone still enumerates the planning grid: its objective is the
    # TICK-QUANTIZED landing, a step function of the offset, so there is
    # nothing to solve — only to search. Every other branch below has a
    # monotone objective and answers exactly, off the interval.
    feasible = [o for o in _grid_within(bounds) if _in_window(land(o), deadline)]
    if feasible:
        # COMMIT: aim at the MIDDLE of the window, not the flattest shot in it.
        # The window is only three ticks wide, and the flattest feasible offset
        # always lands on its earliest tick — flush against the one edge that
        # is a HARD inequality, where any error at all scores early, the loser
        # must return, and the rally is lost. The middle tick is the one
        # furthest from both edges. Flattest still wins ties among equals,
        # keeping our own contact safe.
        centre = deadline + LANDING_WINDOW_S / 2
        return min(feasible, key=lambda o: (abs(land(o) - centre), abs(o)))
    flattest = _pick_offset(bounds, 0.0)  # the soonest exit this approach has
    if past_landing_window(land(flattest), deadline):
        return flattest  # running late: earliest possible exit
    # SHAPE: this exit cannot land in the window, so walk the rally's phase
    # toward one that can. `_phase_aim` prices every future leg at once and
    # returns the single angle the whole chain flies at; this strike is simply
    # its first leg. The same call answers whether the chain exists at all —
    # None is a gap in the reachable set, where only the fallback can help, and
    # flat play is then as good an answer as any.
    aim = _phase_aim(state.width, t_strike, speed, True, deadline, now)
    return flattest if aim is None else _pick_offset(bounds, aim)


def _choose_loser_offset(
    state: PongState, loser: Side, deadline: float, now: float, t_loser: float
) -> float | None:
    """The loser's aim delta on a return it is NOT missing: the second
    phase-delay lever.

    A single leg can only stretch its own flight by a factor 1/_COS_LIMIT, so a
    one-sided rally reaches a sparse set of landing instants and most deadlines
    fall between them. Steering the loser's non-final returns as well makes
    every leg of the chain tunable, which is what turns the reachable set from
    a scatter of narrow bands into a continuum a few seconds out.

    The loser's return is simply the first leg of the same chain the scorer
    will finish, so it flies at the same `_phase_aim` angle — derived here from
    the loser's own view of the ball, never handed over.

    Returned as an aim DELTA (the controller aims `crossing + delta`), which
    is the negation of a contact offset. Flight time depends on cos(angle),
    so the sign is irrelevant to every prediction here — it only decides
    which way the ball leaves, which the partner re-plans against anyway.
    """
    bounds = _settleable(state, loser, t_loser)
    if bounds is None:
        return None  # nothing settleable; the flat return stands
    speed = math.hypot(state.ball_vx, state.ball_vy)
    aim = _phase_aim(state.width, t_loser, speed, False, deadline, now)
    # No chain reaching the window means either it is behind us, where flattest
    # is soonest, or the deadline sits in a gap and the fallback owns it. A
    # flat return serves both.
    return -_pick_offset(bounds, 0.0 if aim is None else aim)


def assess(state: PongState, scorer: Side, deadline: float, now: float) -> Reachability:
    """Reachability of the SCORER's outcome, answered with exactly the power
    the planner has: it runs the same interval lookahead and calls the outcome
    "unreachable" when that search finds no chain — the window is behind the
    earliest possible landing, or it falls in a gap between two reachable
    bands. Anything the planner can walk to, this reports as reachable, so the
    director never arms the fallback out from under a live plan; anything it
    cannot, this reports early enough for the fallback to take over."""
    loser = opponent(scorer)
    if state.serving:
        # Conservative floor: serve remainder, then a flat traverse from
        # center to the loser's edge at serve speed (the fastest possible
        # correct-outcome exit from a standing start).
        earliest_rel = state.serve_seconds_remaining + (
            state.width / 2 + _BALL_HALF
        ) / SERVE_SPEED
        if past_landing_window(landing_now(now, earliest_rel), deadline):
            return "unreachable"
        return "unknown"  # cannot confirm a plan while the ball is parked
    committed = committed_exit(state)
    if committed is not None:
        # This rally is decided. Not "how soon could it land" but "when WILL
        # it land, and for whom" — the only honest answers are reachable when
        # that fixed landing is ours and inside the window, unreachable
        # otherwise. Arming now is the whole point of the fallback.
        scored_on, t_committed = committed
        if scored_on == scorer:
            return "unreachable"  # the scorer is the side being scored on
        if in_landing_window(landing_now(now, t_committed), deadline):
            return "reachable"
        return "unreachable"
    speed = math.hypot(state.ball_vx, state.ball_vy)  # nonzero: the ball is live
    t_exit = exit_rel(state, loser)
    if t_exit is not None:
        earliest = landing_now(now, t_exit)
        if in_landing_window(earliest, deadline):
            return "reachable"  # the exit already in flight lands right
        if past_landing_window(earliest, deadline):
            return "unreachable"  # even the soonest correct landing is late
        # Too early to take: the loser returns it, and the chain starts from
        # the loser's plane. `or 0.0` covers the ball sitting exactly on that
        # plane, where a hit is still legal but `strike_rel` reports nothing.
        t_first, exit_first = strike_rel(state, loser) or 0.0, False
    else:
        t_strike = strike_rel(state, scorer)
        if t_strike is None:
            return "unknown"
        t_first, exit_first = t_strike, True
    if _phase_aim(state.width, t_first, speed, exit_first, deadline, now) is None:
        return "unreachable"
    return "reachable"
