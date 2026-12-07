"""The paddle — this game's only player, and the guard's last mile.

Four layers over one throttle (spec §5). The INTERCEPT baseline means no
ball is ever missed by accident: the planner says where the ball meets the
paddle plane and the paddle is there. The AIM layer offsets it so the ball
leaves in a chosen exit bucket, and that choice is LATCHED per approach, so
a descent is one decision carried out rather than thirty decisions arguing.
The SCHEDULE is not implemented here at all — `choose_bucket` is the whole
of it, and this module's job is to ask once and obey. What is implemented
here is the fourth layer, the two TERMINAL actions that make the never-early
guard total through legal inputs: withholding the serve, and declining the
intercept.

Three things about that last layer are worth stating plainly.

The guard's last mile is the clamp. An aim point is a paddle position and
the paddle cannot stand outside the panel, so within REACH of a wall the
offset an exit needs is not available and the ball would really leave in a
DIFFERENT bucket than the one the guard cleared. The exits the paddle can
actually stand for are therefore filtered out BEFORE the chooser sees them,
so the trip it clears is the trip that flies. Deciding freely and flying the
nearest available exit instead is not a smaller version of that — measured,
it parks the ball in a sterile vertical rally against the side wall and
stops spending the wall entirely.

The latch is also the cost control. `choose_bucket` builds a seven-ghost
menu, which is not a per-frame price on a Pi Zero. It is paid once when an
approach begins (the ball turning downward below the brick field, where the
remaining flight is brick-free and the intercept can no longer move), once
when a serve comes off its pause, and once when the director supersedes its
directive. Between those the decision is reused verbatim. `assess` is never
called from here: the director reaches it through the choreographer.

And the park is not a special case. A stand-down directive is a deadline an
hour out (contract.Directive), which makes every clearing trip early and so
forbidden — the same rule that refuses an early minute holds the wall alive
while parked. The only park-specific line in this module is reading a
distant deadline as "nothing staged" so the serve keeps its seeded exit;
everything else falls out of the guard.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from arcade_clock.games.breakout.planner import (
    DT,
    TripGhost,
    TripView,
    aim_x,
    choose_bucket,
    clears_early,
    delivers,
    endgame_start,
    ghost_trip,
    in_window_acting,
    next_paddle_crossing,
    realizable_buckets,
    serve_landing,
    sets_up_delivery,
)
from arcade_clock.games.breakout.sim import (
    ATTACHED_BALL_Y,
    BRICK_FIELD_BOTTOM,
    LOSS_Y,
    N_BUCKETS,
    PADDLE_SPEED,
    PADDLE_WIDTH,
    PLAYFIELD_W,
    REACH,
    SERVE_PAUSE_S,
    BreakoutInput,
    BreakoutState,
    brick_gap,
)
from arcade_clock.games.contract import Directive, past_landing_window

# Past this far ahead a deadline is the director's stand-down, not a target:
# "a deadline far beyond the game's commit horizon is the director's stand
# down ... controllers must read a distant deadline as 'play on, nothing
# staged' — never chase it" (contract.Directive). The armed director parks a
# doomed minute an hour out; five minutes is already an order of magnitude
# beyond any real minute's deadline, so anything past it is a park.
PARKED_HORIZON_S = 300.0

# How much of the paddle's speed the between-trips drift spends. The paddle
# has nothing to catch until the ball comes back down, and a paddle that
# snaps to its waiting mark and then sits reads as a machine; half speed
# still arrives with a second to spare, since the aim layer below gets the
# whole brick-free descent (about a second, worth 60 px of travel against a
# 52 px board) to place the strike.
_DRIFT_THROTTLE = 0.5

# How far past REACH a declining paddle has to get before it counts as clear
# of the ball. Contact is decided at REACH exactly, so fleeing to precisely
# that distance is a coin flip on the last bit; one pixel is a whole frame of
# paddle travel and settles it.
_CLEARANCE = 1.0


@dataclass(frozen=True)
class _Plan:
    """One decision, held for as long as its key does.

    `key` is (directive id, approach id) — the two things that can make a
    decision stale. `bucket` is the exit to take, or None when the guard
    allows none: that is the terminal signal, read as a withheld release
    while the ball is attached and as a declined intercept while it flies.
    `impact_x` is where the live ball meets the paddle plane (None while
    there is no crossing to meet), and `hold_x` is where the paddle waits
    when it is not striking — the chosen trip's own return point, so the
    paddle drifts toward the ball it is about to receive.

    `timed` is the timed-release menu, priced from `hold_x`, with each
    flight time to the clearing hit. During the wait the paddle makes
    preparation sweeps starting at `wait_start`, returning to that exact
    origin before a release can land in the window. The menu is computed
    once; movement never changes the launch point it was priced from.

    `decline` marks the deliberate legal loss: the paddle is not steering to
    a strike but to `hold_x`, the near-miss point one clearance outside the
    ball's REACH — close enough to read as an attempt, far enough that the
    catch provably cannot happen.
    Without a bucket AND without it, the plan is a HOLD — nothing legal was
    reachable in the time left, so the flight already in progress is left to
    finish (`_hold_course`).
    """

    key: tuple[int, int]
    bucket: int | None
    impact_x: float | None
    hold_x: float
    timed: tuple[tuple[int, float], ...] = ()
    decline: bool = False
    wait_start: float = 0.0


class PaddleController:
    """Pong's constructor shape: everything replayable comes from the seed.

    The rng is unused today — every decision below is a pure function of the
    state, the directive and the clock — and it is kept anyway, because the
    session factory derives it from the master seed in a fixed draw order and
    dropping it would move every later draw in a replay.
    """

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._plan: _Plan | None = None
        self._approach_id = 0
        self._armed = False
        self._level: tuple[int, int] | None = None
        self._level_start = 0.0
        self._total = 1

    def decide(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> BreakoutInput:
        """This tick's throttle, and — while serving — whether to let go."""
        self._observe(state, now)
        if state.phase == "dropping":
            return BreakoutInput(self._throttle(state.paddle_x, _serve_origin_x(), dt))
        if state.phase == "serving":
            return self._serve(state, directive, now, dt)
        return self._play(state, directive, now, dt)

    # ----------------------------------------------------------------
    # What the paddle notices before it decides anything

    def _observe(self, state: BreakoutState, now: float) -> None:
        """Track the level the schedule is measured against, and count
        approaches.

        The level's own numbers are what `target_remaining` wants: `total` is
        the wall the level STARTED with — the pre-depleted count for a session
        that opened mid-minute — and `level_start` is when that wall appeared.
        Both are read off the first frame of a level, which for a mid-minute
        session is the first frame there is: the clearing tick rebuilds the
        wall and increments the level together, so a changed level pair always
        arrives with the new wall already standing.

        An approach begins where a decision becomes possible and stays valid:
        the ball turning downward below the brick field (from there its path
        is brick-free, so the intercept it is heading for is final), or a
        serve coming off its pause. Both are edges, counted once.
        """
        level = (state.level_h, state.level_m)
        if level != self._level:
            self._level = level
            self._level_start = now
            self._total = max(1, state.bricks_remaining)
        armed = _descending(state) or _ready_to_serve(state)
        if armed and not self._armed:
            self._approach_id += 1
        self._armed = armed

    # ----------------------------------------------------------------
    # Serving — where the totality proof lives

    def _serve(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> BreakoutInput:
        """Hold the ball through the pause, then let it go — or not.

        The releasing tick carries a ZERO throttle, and that is load-bearing
        rather than tidy: the sim moves the paddle before it launches, and the
        ball leaves from wherever the paddle then is, so any movement on this
        tick would launch a trip the guard never priced.
        """
        if state.serve_seconds_remaining > 0.0:
            # Walk to the serve origin while the pause runs — the position
            # the setup priced its serves from. Arriving is not required:
            # whatever the pause ends on is what the menu below is priced at.
            return BreakoutInput(self._throttle(state.paddle_x, _serve_origin_x(), dt))
        plan = self._latched(state, directive, now)
        if plan.timed:
            bucket = _releasing_now(plan.timed, directive, now)
            if bucket is not None and abs(state.paddle_x - plan.hold_x) < 1e-8:
                return BreakoutInput(0.0, release=True, serve_override=bucket)
            missed = directive is None or past_landing_window(now, directive.deadline)
            if not missed:
                return BreakoutInput(self._waiting_motion(state, plan, directive, now, dt))
            # The window went by without a releasable frame (it cannot, given
            # the menu is built only from landings that are still ahead — but
            # a missed minute must not leave the paddle holding the ball
            # forever). Fall back to an ordinary serve.
            self._plan = plan = self._serve_plan(
                state, directive, now, plan.key, timed=False
            )
        if plan.bucket is None:
            return BreakoutInput(self._drift(state.paddle_x, plan.hold_x, dt))
        override = None if plan.bucket == state.serve_bucket else plan.bucket
        return BreakoutInput(0.0, release=True, serve_override=override)

    def _serve_plan(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
        key: tuple[int, int],
        timed: bool = True,
    ) -> _Plan:
        """A releasing frame if the minute is still there to be taken, else
        the first serve the guard allows, else the withheld one.

        Safety here rests on ghosting THE CANDIDATE and asking `clears_early`
        about it, never on a regularity of the chooser: `choose_bucket` has
        never been observed to answer None from a serve, but that is an
        observation about this geometry and not a theorem, so a None is simply
        one fewer candidate. When the scan runs out, release is withheld —
        the attached ball is the game's inherently safe state and holding it
        is a legal input, which is the whole of spec §5's totality argument
        for the serving phase.
        """
        deadline = _guard_deadline(directive, now)
        if timed:
            menu = _timed_menu(state, directive, now)
            if menu:
                return _Plan(key, None, None, state.paddle_x, menu, wait_start=now)
        for bucket in self._serve_candidates(state, directive, now):
            ghost = ghost_trip(state, bucket, from_serve=True)
            if not clears_early(ghost, deadline, now):
                return _Plan(key, bucket, None, _or_centre(ghost.return_x))
        return _Plan(key, None, None, self._safest_x(state))

    def _serve_candidates(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
    ) -> Iterator[int]:
        """Preference order: the sim's own seeded exit, then the schedule's
        pick, then the fixed bucket order.

        The seeded exit comes first because it is CONTENT — the wall's serve,
        drawn by the session rng — and content is only overruled when the
        guard says so; a directed minute that keeps taking its natural serve
        is the look this game is for. The schedule is consulted only once that
        serve is barred, which also keeps the seven-ghost menu off the common
        path entirely. A parked directive skips the schedule: nothing is
        staged, so there is nothing for it to say.

        All seven exits are candidates here, unlike in flight: a serve is
        taken by NAME through `serve_override`, so no exit needs a paddle
        stance under a moving ball to be available.
        """
        seeded = state.serve_bucket
        if seeded is not None:
            yield seeded
        if not _parked(directive, now):
            scheduled = choose_bucket(
                state,
                _guard_deadline(directive, now),
                now,
                total=self._total,
                level_start=self._level_start,
                from_serve=True,
            )
            if scheduled is not None:
                yield scheduled
        yield from range(N_BUCKETS)

    def _safest_x(self, state: BreakoutState) -> float:
        """Where to sit out a withheld serve: the end of the paddle's travel
        whose attached ball is farthest from the nearest brick, ties to the
        left.

        Any deterministic drift would satisfy spec §5 — the safety is in the
        withheld release, not in where the paddle stands — and this is the one
        chosen: it walks the serve origin away from what is left of the wall,
        which is the direction a serve is most likely to become legal in when
        the director next changes its mind, and it reads as a paddle playing
        for position rather than a frozen one.
        """
        cells = state.brick_cells()
        if not cells:
            return PLAYFIELD_W / 2
        half = PADDLE_WIDTH / 2
        return max(
            (half, PLAYFIELD_W - half),
            key=lambda x: (
                min(brick_gap(cell, x, ATTACHED_BALL_Y) for cell in cells),
                -x,
            ),
        )

    # ----------------------------------------------------------------
    # Playing — intercept, aim, or decline

    def _waiting_motion(
        self, state: BreakoutState, plan: _Plan, directive: Directive | None,
        now: float, dt: float,
    ) -> float:
        """Smooth preparation sweeps, returning before any priced release.

        The menu remains anchored at hold_x. No ghosts need rebuilding on
        each frame, and the release still happens from the exact priced spot.
        """
        if directive is None:
            return self._throttle(state.paddle_x, plan.hold_x, dt)
        end = directive.deadline - max(t for _, t in plan.timed) - 3 * DT
        span = end - plan.wait_start
        if span < 0.25 or now + dt >= end:
            return self._throttle(state.paddle_x, plan.hold_x, dt)
        cycles = max(1, round(span / 2.0))
        direction = 1 if plan.hold_x <= PLAYFIELD_W / 2 else -1
        room = (PLAYFIELD_W - PADDLE_WIDTH / 2 - plan.hold_x
                if direction > 0 else plan.hold_x - PADDLE_WIDTH / 2)
        amplitude = min(8.0, room, 15.0 * span / (math.pi * cycles))
        progress = min(1.0, max(0.0, (now + dt - plan.wait_start) / span))
        offset = amplitude * (1 - math.cos(2 * math.pi * cycles * progress)) / 2
        return self._throttle(state.paddle_x, plan.hold_x + direction * offset, dt)

    def _play(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> BreakoutInput:
        """Strike the latched aim while the ball is on its way down; drift
        toward the trip's own return point the rest of the time."""
        plan = self._latched(state, directive, now, dt)
        if not _descending(state) or plan.impact_x is None:
            return BreakoutInput(self._drift(state.paddle_x, plan.hold_x, dt))
        if plan.decline:
            # Full speed with an EXACT last step — never `_toward`'s bang-bang,
            # whose 2 px overshoot oscillates around the near-miss point and
            # swings the paddle back INTO the ball's reach (seed-7 regression:
            # an early clear off a decline that was priced as uncatchable).
            return BreakoutInput(self._throttle(state.paddle_x, plan.hold_x, dt))
        if plan.bucket is None:
            # Nothing reachable and nowhere to flee: stand still and let the
            # flight already in progress finish (see `_flight_plan`).
            return BreakoutInput(0.0)
        target = aim_x(plan.impact_x, plan.bucket)
        return BreakoutInput(self._throttle(state.paddle_x, target, dt))

    def _flight_plan(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
        dt: float,
        key: tuple[int, int],
    ) -> _Plan:
        """The trip to fly and the mark to fly it from.

        The schedule is the planner's and stays there: what this adds is the
        one fact the planner cannot know — which exits this paddle can
        actually produce — and it adds it by narrowing the menu BEFORE the
        choice, never by substituting a different bucket after it. The trip
        the chooser clears is then exactly the trip that will fly, which is
        what keeps the guard exact.

        Reachable means two things, and BOTH are the guard's business. In
        SPACE: the aim point has to be somewhere the paddle may stand, or the
        clamp lands it under a different bucket. In TIME: the aim point has
        to be somewhere the paddle can GET TO before the ball arrives, or the
        sprint is still in progress at the strike and the ball leaves in
        whatever bucket the paddle happened to be passing. The second one is
        invisible at the normal latch — an approach begins a whole descent
        early, and the paddle can cross the panel twice in that — but a
        directive change re-latches mid-descent, and the director's own
        fallback park (`director/core.py`, `_issue(deadline + _PARK_S)`)
        arrives late in the minute with the wall at its reserve. Measured
        without this filter: a re-latch 84 ms before the crossing chose a
        bucket 10 px away with 5 px of runway, the paddle sprinted, and the
        ball left in the barred bucket it was passing through — the wall
        cleared an hour before its deadline. Over a sweep of injected
        directive changes (12 seeds x 95 instants x two directive kinds) that
        filterless controller struck a barred exit twice while a legal one was
        still reachable; with the filter, never.

        None from the chooser is the in-flight terminal signal: no legal exit
        exists, so the paddle declines the intercept and the neutral
        `BallLost` hands safety back to the serving phase. When even that
        cannot be reached in time, see `_hold_course`.
        """
        deadline = _guard_deadline(directive, now)
        crossing = next_paddle_crossing(state)
        if crossing is None:
            # No crossing inside the ghost horizon: there is nothing to aim
            # at yet, and nothing to decline either. Wait where it stands.
            return _Plan(key, None, None, state.paddle_x)
        t_cross, impact_x = crossing
        reachable = tuple(
            bucket
            for bucket in realizable_buckets(impact_x)
            if _in_time(
                state.paddle_x, aim_x(impact_x, bucket), t_cross, dt
            )
        )
        if not reachable:
            return self._hold_course(key, impact_x, state)
        bucket = choose_bucket(
            state,
            deadline,
            now,
            total=self._total,
            level_start=self._level_start,
            from_serve=False,
            buckets=reachable,
        )
        if bucket is None:
            return self._declining(key, impact_x, state, t_cross, dt)
        ghost = ghost_trip(state, bucket, from_serve=False)
        if self._setup_due(state, ghost, directive, now, t_cross):
            return self._declining(key, impact_x, state, t_cross, dt)
        return _Plan(key, bucket, impact_x, _or_centre(ghost.return_x))

    def _declining(
        self,
        key: tuple[int, int],
        impact_x: float,
        state: BreakoutState,
        t_cross: float,
        dt: float,
    ) -> _Plan:
        """Decline the intercept — if there is runway left to decline it in.

        A refusal is a paddle movement like any other and it can be asked for
        too late: a re-latch with 5 px of travel left cannot get clear of a
        ball that is 84 ms away. So the escape is priced the same way an aim
        is, and when it does not fit, the answer is to hold course rather
        than to sprint pointlessly across the ball's path.
        """
        escape = _escape(state.paddle_x, impact_x, t_cross, dt)
        if escape is None:
            return self._hold_course(key, impact_x, state)
        return _Plan(key, None, impact_x, escape, decline=True)

    def _hold_course(
        self, key: tuple[int, int], impact_x: float, state: BreakoutState
    ) -> _Plan:
        """Nothing can be re-aimed and nothing can be fled: keep flying what
        was already decided.

        This is the least-bad legal act, and it is genuinely the safe one.
        The plan being held was guard-legal when it was made, and the paddle
        is already most of the way to its mark; a new decision taken with no
        runway cannot be EXECUTED, so acting on it only replaces a vetted
        strike with wherever the sprint happens to be interrupted — which is
        exactly the failure this branch exists to prevent. Standing still is
        therefore not a shrug: it is the only action whose outcome is still
        the one that was checked.

        A held ESCAPE is carried forward too, not just a held strike: a
        decline in progress is as vetted as an aim and abandoning it halfway
        would leave the paddle standing in the ball's path, which is the one
        place it was deliberately leaving.

        Only a plan from the SAME approach can be re-flown, and that is a
        guarantee rather than a nicety: a plan from an earlier approach was
        aimed at an earlier crossing, so its `impact_x` describes a ball that
        is no longer coming. Today's intercept baseline never produces that
        combination — a fresh approach begins a whole descent from the
        crossing, where everything is reachable — but "never, by
        construction" is the only version of that worth relying on.

        The residual is honest and stated: if a directive change has made
        that already-committed trip early under the NEW deadline, holding
        does not undo it. Nothing available to a paddle 80 ms from contact
        could — the ball's fate was sealed when the previous plan was struck,
        and the platform's `wrong_event` handling is the defence of last
        resort the spec keeps for exactly this.
        """
        held = self._plan
        if (
            held is not None
            and held.key[1] == key[1]  # same approach: the same ball, still coming
            and held.impact_x is not None
            and (held.bucket is not None or held.decline)
        ):
            return replace(held, key=key)
        return _Plan(key, None, impact_x, state.paddle_x)

    def _setup_due(
        self,
        state: BreakoutState,
        ghost: TripGhost,
        directive: Directive | None,
        now: float,
        t_cross: float,
    ) -> bool:
        """Is this the intercept to spend on a timed serve? (spec §5)

        The hybrid's whole judgement, and it is a judgement about the CLOCK
        rather than about the wall. The rally keeps the minute as long as it
        has a plan — a trip that delivers, or one whose return sets a delivery
        up — because a rally-timed clear costs nothing and looks like play.
        When it has neither, the only remaining lever on WHEN the last brick
        falls is the serve release, and reaching it takes time the minute may
        not have twice: the ball must fall off the panel, the serve pause must
        run out, and the serve must fly. So the setup begins on the first
        approach where the deadline is within those three plus one more trip's
        return — declining an intercept the paddle could have taken, which is
        the same terminal action the guard already owns and which the spec
        accepts as visible play (Pong's engineered lunges are the precedent).

        That margin is a heuristic, not a proof: it says "one more rally would
        probably not leave room for the longest serve on the menu", using this
        trip's own return as the estimate of when the next chance comes. It
        can fire an approach early, which costs a longer hold on the ball, and
        on an unusually short trip it can fire an approach late, which costs
        the minute. What it never does is fire when the setup provably cannot
        land in time — that is the check above it, and that one is exact.

        Everything about it is gated to the endgame at the reserve: outside
        the hold the schedule owns the choice, above the reserve there is no
        one-serve clear to time, and a parked minute never gets here at all.
        """
        deadline = _staged_deadline(directive, now)
        if deadline is None:
            return False
        if state.bricks_remaining != 1 or state.ball_vy <= 0.0:
            return False
        if delivers(ghost, deadline, now) or sets_up_delivery(
            state, ghost, deadline, now
        ):
            return False  # the rally is still holding a plan of its own
        # What the setup costs, read off the world rather than estimated: the
        # ball's fall past the paddle and off the panel, then the sim's serve
        # pause, and then the serve's own flight — ghosted from the origin the
        # pause will walk the paddle to, so the flight times are this board's
        # and not a constant.
        ready_at = (
            now + t_cross + (LOSS_Y - ATTACHED_BALL_Y) / state.ball_vy + SERVE_PAUSE_S
        )
        flights = _serve_flights(_ServeOrigin(_serve_origin_x(), state.brick_cells()))
        if not flights:
            return False  # no serve empties this board: nothing to set up
        if not _still_landable(flights, deadline, ready_at):
            # Every serve would already land late by the time the ball is back
            # on the paddle. The minute is out of reach this way, so the
            # intercept is played instead of spent — never force, because a
            # decline that buys nothing is just a miss.
            return False
        # Otherwise: hold off until waiting ONE MORE TRIP would put the setup
        # out of reach. Every approach spent rallying is another chance at a
        # rally-timed clear, which costs nothing and looks like play, while
        # arriving early costs only a longer hold on the ball — so the setup
        # begins at the last decision point that still fits, and the next
        # decision point is this trip's own return.
        horizon = 0.0 if ghost.t_return is None else ghost.t_return
        return deadline - ready_at <= max(t for _, t in flights) + horizon

    def _latched(
        self,
        state: BreakoutState,
        directive: Directive | None,
        now: float,
        dt: float = DT,
    ) -> _Plan:
        """The decision for this (directive, approach), computed once.

        Everything expensive in this module happens on the tick this misses:
        one menu of ghosts and the chosen trip's own, then nothing until the
        ball turns around, the serve pause ends, or the director supersedes
        itself. Between those the paddle is arithmetic on a latched mark.
        """
        key = (-1 if directive is None else directive.id, self._approach_id)
        plan = self._plan
        if plan is None or plan.key != key:
            plan = (
                self._serve_plan(state, directive, now, key)
                if state.phase == "serving"
                else self._flight_plan(state, directive, now, dt, key)
            )
            self._plan = plan
        return plan

    # ----------------------------------------------------------------
    # Moving

    @staticmethod
    def _throttle(paddle_x: float, target: float, dt: float) -> float:
        """The exact analog step: full speed while the target is more than a
        tick away, and precisely the fraction that lands ON it for the last
        one. Pong's `_throttle` and for Pong's reason — a paddle that can only
        rest on a PADDLE_SPEED*dt lattice realizes a planned hit offset to
        within a deadband, and with this small paddle that deadband is most of a
        bucket band."""
        step = PADDLE_SPEED * dt
        if step <= 0.0:
            return 0.0
        return min(max((target - paddle_x) / step, -1.0), 1.0)

    def _drift(self, paddle_x: float, target: float, dt: float) -> float:
        """The same step, capped: waiting is not a sprint."""
        full = self._throttle(paddle_x, target, dt)
        return min(max(full, -_DRIFT_THROTTLE), _DRIFT_THROTTLE)


def _descending(state: BreakoutState) -> bool:
    """Is the ball on its final, brick-free run at the paddle?

    Below `BRICK_FIELD_BOTTOM` (sim.py owns that plane) nothing can be hit,
    so the predicted impact point cannot move again — which is what makes
    ONE intercept prediction per approach exact rather than a stale sample,
    and what makes this the honest instant to call an approach begun.
    """
    return (
        state.phase == "play"
        and state.ball_vy > 0.0
        and state.ball_y >= BRICK_FIELD_BOTTOM
    )


def _ready_to_serve(state: BreakoutState) -> bool:
    return state.phase == "serving" and state.serve_seconds_remaining <= 0.0


def _parked(directive: Directive | None, now: float) -> bool:
    """Is the director standing down? No directive counts as parked: a
    controller with nothing staged has no minute to show and no business
    emptying a wall."""
    return directive is None or directive.deadline - now > PARKED_HORIZON_S


def _guard_deadline(directive: Directive | None, now: float) -> float:
    """The instant the never-early guard is judged against.

    With no directive there is no deadline to judge against, and the guard
    still has to answer, so it is handed a horizon: every trip is shorter than
    MAX_GHOST_S and therefore early against it, which bars every clearing trip
    and leaves the wall alive — the same behaviour a parked directive gets,
    for the same reason.
    """
    return now + PARKED_HORIZON_S if directive is None else directive.deadline


def _staged_deadline(directive: Directive | None, now: float) -> float | None:
    """The deadline this endgame decision is timed against, or None when
    nothing is staged for it — parked, or still outside the hold.

    The one gate both timed-serve decisions open with. Outside the hold the
    schedule owns the choice and there is nothing to time; while parked every
    clearing serve lands early forever, so a controller waiting for a
    releasing frame would hold the ball for an hour.
    """
    if _parked(directive, now):
        return None
    deadline = _guard_deadline(directive, now)
    return deadline if now >= endgame_start(deadline) else None


def _serve_origin_x() -> float:
    """Where a serve is taken from: the middle of the paddle's travel.

    The serve pause walks the paddle here and the setup prices its serves
    from here, so the ACTION and the PREDICTION are one number rather than
    two that agree by coincidence. It is also the one position from which
    every one-brick board the generator can leave has a clearing serve
    (swept).
    """
    return PLAYFIELD_W / 2


@dataclass(frozen=True)
class _ServeOrigin:
    """The board as it will look when the setup's serve is ready to go: the
    same wall, and the ball attached where the serve pause will have walked
    the paddle to.

    A `TripView` in its own right — the planner's ghosts are structural about
    what they read — which is what lets the setup be priced against the real
    serve it is about to set up rather than against a constant. The attached
    pose is spelled as defaults rather than as property stubs: an attached
    ball rides at ATTACHED_BALL_Y, dead still, and only `ball_x` has to be
    derived, because it IS the paddle.
    """

    paddle_x: float
    cells: frozenset[tuple[int, int]]
    ball_y: float = ATTACHED_BALL_Y
    ball_vx: float = 0.0
    ball_vy: float = 0.0

    @property
    def ball_x(self) -> float:
        return self.paddle_x

    def brick_cells(self) -> frozenset[tuple[int, int]]:
        return self.cells


if TYPE_CHECKING:
    # A real assignment, not a bare annotation: only this makes mypy check
    # the class against the Protocol the ghosts are read through. It never
    # runs — the branch is typing-only (choreographer.py, same pattern).
    _conforms: TripView = _ServeOrigin(0.0, frozenset())


def _still_landable(
    flights: tuple[tuple[int, float], ...], deadline: float, at: float
) -> tuple[tuple[int, float], ...]:
    """The serves off `flights` whose landing is not ALREADY past the window,
    for a release on the frame `at`.

    Early is exactly what the paddle waits out — each frame of holding slides
    a landing one frame later — so only late is disqualifying. Both timed
    decisions ask this: the menu asks it of NOW, and the setup asks it of the
    frame the ball would be back on the paddle.
    """
    return tuple(
        (bucket, t_clear)
        for bucket, t_clear in flights
        if not past_landing_window(serve_landing(at, t_clear), deadline)
    )


def _timed_menu(
    state: TripView,
    directive: Directive | None,
    now: float,
) -> tuple[tuple[int, float], ...]:
    """The serves that could still land this minute, with their flight times.

    Priced once, at the paddle position the pause ended on, because an
    attached board cannot change. A serve is on the menu when it empties the
    wall and its landing is still ahead of the window's close.

    Empty outside the endgame hold and empty while parked (`_staged_deadline`),
    which is where the park's safety comes from. Parked minutes go back to the
    ordinary serve logic, where the guard refuses the clearing serves and a
    non-clearing one is released instead.
    """
    deadline = _staged_deadline(directive, now)
    if deadline is None:
        return ()
    return _still_landable(_serve_flights(state), deadline, now)


def _serve_flights(view: TripView) -> tuple[tuple[int, float], ...]:
    """Every serve that empties the wall from where the ball is sitting, and
    how long each flies to the hit that empties it.

    The seven ghosts are traced off ONE `_ServeOrigin` built here: a serve
    reads nothing from the view but the paddle and the wall, and a raw state
    would otherwise rebuild its brick snapshot once per bucket.
    """
    origin = _ServeOrigin(view.paddle_x, view.brick_cells())
    flights = []
    for bucket in range(N_BUCKETS):
        ghost = ghost_trip(origin, bucket, from_serve=True)
        if ghost.t_clear is not None:
            flights.append((bucket, ghost.t_clear))
    return tuple(flights)


def _releasing_now(
    timed: tuple[tuple[int, float], ...], directive: Directive | None, now: float
) -> int | None:
    """Which serve to let go THIS frame, or None to keep holding.

    Pure arithmetic over the menu — no ghosts, so the wait costs nothing per
    tick. The window is three frames wide and consecutive frames slide the
    landing by one, so a menu entry that starts early cannot skip over it: the
    paddle holds while the landing would be early and releases on the first
    frame it falls inside. Which is also the guard, in the only form it can
    take here — a release whose landing is early is never taken.
    """
    if directive is None:
        return None
    for bucket, t_clear in timed:
        if in_window_acting(serve_landing(now, t_clear), directive.deadline):
            return bucket
    return None


def _in_time(paddle_x: float, target: float, t_cross: float, dt: float) -> bool:
    """Can the paddle be standing on `target` before the ball gets here?

    Pong's own feasibility test, down to the two ticks of slack (pong/ai.py):
    a plan the paddle cannot finish executing is not a plan, it is a sprint
    that gets interrupted wherever the ball happens to arrive. The slack
    covers the tick the decision is made on and the tick it is acted on.
    """
    return abs(target - paddle_x) / PADDLE_SPEED + 2.0 * dt <= t_cross


def _escape(
    paddle_x: float, impact_x: float, t_cross: float, dt: float
) -> float | None:
    """The NEAR-MISS point to stand at for a deliberate loss, or None when
    neither side can be cleared in the time left.

    No teleport and no illegal move — the paddle spends the descent getting
    out of the ball's way, and the neutral `BallLost` returns the game to the
    serving phase where withholding release owns safety (spec §5).

    The stop point is one clearance past REACH from the intercept — the
    closest spot the ball provably cannot be caught from — clamped to the
    paddle's travel. Stopping THERE instead of fleeing to a corner is what
    makes the refusal read as a missed catch: a paddle outside the contact
    zone runs toward the landing point and pulls up a pixel short; one inside
    it slides just clear and no further. The safety is positional, not timed
    — a paddle parked past REACH cannot touch the ball whenever it arrives —
    so the look costs nothing.

    Away is measured from the intercept and the other side is tried when the
    first is a false escape: an end of travel still within REACH of the ball
    leaves no room to stand clear on that side, and the panel is wider than
    two REACHes plus the paddle, so at most one side can be false. Each side
    is then priced like an aim — the paddle has to reach the point where it
    is CLEAR of the ball, a pixel past REACH, before the ball arrives.

    The distance is SIGNED, which matters once an escape is under way: a
    paddle that has already run past the clearance point has nothing left to
    do, and measuring how far past it went would price a finished escape as an
    impossible one and abandon it mid-flight. A paddle already beyond the
    miss point walks back to it — that approach comes from OUTSIDE the
    contact zone and stops at its edge, so it never enters REACH on the way.
    """
    half = PADDLE_WIDTH / 2
    away = -1.0 if impact_x >= paddle_x else 1.0
    for side in (away, -away):
        wall = half if side < 0.0 else PLAYFIELD_W - half
        if abs(impact_x - wall) <= REACH:
            continue  # that corner is still inside the ball's reach
        clear_at = impact_x + side * (REACH + _CLEARANCE)
        togo = max(0.0, side * (clear_at - paddle_x))
        # `_in_time` in its distance form: `togo` is already a non-negative
        # gap, so it is priced as a walk from 0 to `togo`.
        if _in_time(0.0, togo, t_cross, dt) or togo == 0.0:
            return min(max(clear_at, half), PLAYFIELD_W - half)
    return None


def _or_centre(return_x: float | None) -> float:
    """Where to wait for a trip that reports no return: the middle.

    Only two trips do — one that empties the wall (the sim rebuilds instead of
    flying on) and one still airborne at the ghost horizon — and in both cases
    the middle is the least-committed place to be standing.
    """
    return PLAYFIELD_W / 2 if return_x is None else return_x


