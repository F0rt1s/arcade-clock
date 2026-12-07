"""Pure delivery planning: the frame grid, the ghost rollout, the fire gate.

No RNG, no mutable state, no sim mutation — every function here is a pure
read of the sim's read-only view. Fire decisions are the ONLY thing that
perturbs the projectile future (steering and thrust move the ship, which
touches no bullet and no rock), so a gate that judges the rollout WITH a
candidate shot is a total guard: withholding fire is always safe, and
Asteroids therefore needs no deliberate-loss escape hatch (spec §5).

Times are seconds on the loop's monotonic clock. Landing instants are
tick-quantized — a kill becomes visible at the frame that simulates it —
and the RAW impact time is never compared against a deadline or a window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

# `X as X` is the explicit re-export form. The landing window, its dust
# epsilon, the judging predicates and the reachability vocabulary are the
# platform's (contract.py), but every consumer of this module's arithmetic
# wants them in the same breath, so planner keeps the names — and under
# mypy's strict `no_implicit_reexport` a plain import would make
# `from ...planner import LANDING_WINDOW_S` an error for any type-checked
# importer.
from arcade_clock.games.contract import (
    EDGE_EPSILON as EDGE_EPSILON,
    LANDING_WINDOW_S as LANDING_WINDOW_S,
    Reachability as Reachability,
    in_landing_window as in_landing_window,
    past_landing_window as past_landing_window,
)

# The collision authority and the split arithmetic are IMPORTED, never
# re-derived: `sweep_hit` and `split_children` are what make a ghost match
# reality instead of approximating it, and a second copy of either would be
# free to drift. `_CHILD_SIZE`, `_TIMER_EPSILON` and `rock_from_root` come
# across for the same reason — the rollout mirrors the sim's tick step for
# step, and a private copy of the split tree, of the timer tolerance or of
# the fields a scheduled root becomes would be a silent disagreement about
# when a rock splits, when a timer is spent, and what enters the field.
from arcade_clock.games.asteroids.sim import (
    _CHILD_SIZE,
    _TIMER_EPSILON,
    BULLET_LIFETIME_S,
    BULLET_SPEED,
    FIRE_COOLDOWN_S,
    KILLS_PER_WAVE,
    MAX_BULLETS,
    ROLLOUT_HORIZON_S,
    SHIP_DRAG,
    SHIP_MAX_SPEED,
    SHIP_RADIUS,
    THRUST_ACCEL,
    TURN_RATE,
    AsteroidsState,
    Bullet,
    Rock,
    Size,
    rock_from_root,
    split_children,
    sweep_hit,
    wrap_x,
    wrap_y,
)

# COUPLED to the loop's frame rate, which config exposes as `loop.fps`
# (settable 1..1000, default 30). Every landing instant here is quantized to
# this tick — `ticks_ahead` and `landing_now` answer "which FRAME renders the
# kill", not "which second" — so if the loop runs at some other rate this
# constant is simply wrong, and the failure is DIRECTIONAL:
#
#   fps < 30  ->  real frames are LONGER than DT. A kill is visible from the
#                 START of the frame that simulates it, and a longer frame
#                 containing the kill starts EARLIER than the DT-sized one
#                 the planner priced — so the seconds register, or the wave
#                 clear itself, can appear BEFORE its deadline: the one
#                 failure this project forbids outright.
#   fps > 30  ->  shorter frames start later within the same flight: the kill
#                 lands late instead — a missed delivery, not a broken
#                 promise.
#
# Do NOT "clean this up" into a bare literal: this comment is what records
# that the planner is not rate-agnostic. The guard that refuses the
# mismatched pairing is declared on the registry entry (`required_fps=30`,
# this constant's reciprocal) and enforced by `__main__._build_scene`.
DT = 1 / 30

# What one tick of drag leaves of a velocity — `1 - SHIP_DRAG * dt` at the
# loop's own dt, clamped as the sim clamps it. Hoisted because it is a
# constant of the pinned rate and two hot paths want it: `nose_ghost` here
# and `ai._intercept`, which used to carry the expression a second time.
# The sim keeps its own `dt` form, because a sim tick is not promised to be
# DT — this is the planner's grid, which is.
DRAG_DECAY = max(0.0, 1.0 - SHIP_DRAG * DT)


# `ticks_ahead`, `landing_now` and `in_window_acting` are DUPLICATED FROM
# `games/pong/planner.py` (where the third is called `_in_window`), body for
# body; every planner keeps its own local `visible_at` conversion and its own
# acting edge (design §5). That is deliberate, and it is the milestone's
# content-only allowlist talking: Asteroids' production diff may touch only
# `games/asteroids/**`, so promoting these lines to a shared platform home is
# not a change this milestone is allowed to make. The acting edge is by now
# the THIRD copy across the games (pong's `_in_window`, breakout's and this
# one's `in_window_acting`), which is worth DECLARING here rather than leaving
# to be rediscovered a fourth time. `games/contract.py` owns what the games
# must AGREE on — the window, the dust epsilon, the judging predicates — and
# each game converts to its own frame grid, and states its own acting edge,
# locally. If a later milestone is free to move them, move every game's copy
# at once; a partial move is worse than the duplication.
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
    """Is this landing DELIVERABLE — may we act on it?

    The early edge is exact, because acting on it means a shot leaves and the
    target is spent: a kill that computes even 4e-16 s early must be refused
    and re-planned. The contract's `in_landing_window` is the same question
    asked diagnostically (`assess` reporting whether the outcome can still
    land), where this asymmetry would be a lie.
    """
    return deadline <= land <= deadline + LANDING_WINDOW_S + EDGE_EPSILON


@dataclass(frozen=True)
class PredictedKill:
    """One kill the deterministic future contains.

    `t_rel` is the exact impact instant in sim-seconds from the start of the
    tick the planner is deciding for — the RAW instant, which is never itself
    compared against a deadline; every gate reads it through `landing_now`.
    `kill_number` is the counter value this kill PRODUCES, i.e. the seconds
    register it will display, which is what `second_deadline` is indexed by.
    """

    t_rel: float
    rock_id: int
    size: Size
    kill_number: int


@dataclass(frozen=True)
class GhostBullet:
    """A candidate shot, as it will exist once the tick has run.

    Positioned at the ship's POST-TICK nose: the tick that consumes a fire
    input turns and moves the ship BEFORE `_fire` reads the pose, so a
    candidate placed at the pre-tick nose would fly down last frame's
    heading. The controller owns that arithmetic (it is the deterministic
    effect of its own candidate input) and hands the result over here.

    The ghost is collision-eligible from rollout tick 1, never tick 0,
    mirroring the sim's fire queue — an immediately-eligible candidate would
    predict every impact one frame early, which is the forbidden direction.
    `ttl` defaults to the sim's own lifetime because a candidate is by
    definition freshly fired: there is exactly one correct value, so making
    the caller restate it only invites a wrong restatement.
    """

    x: float
    y: float
    vx: float
    vy: float
    ttl: float = BULLET_LIFETIME_S


@dataclass(frozen=True)
class PacingLatch:
    """The per-second schedule's anchor: which directive it belongs to, the
    instant it was latched, and the kill count at that instant.

    Re-latching on directive change is what keeps the schedule honest after a
    ship death or a slow minute — it re-spaces the kills that are LEFT over
    the time that is left, so a wave that fell behind is asked to hurry
    rather than to have already fired.
    """

    directive_id: int
    t0: float
    k0: int


def second_deadline(n: int, latch: PacingLatch, deadline: float) -> float:
    """The earliest instant kill `#n` may become visible (spec §2).

    The remaining kills share the remaining time evenly:
    `deadline - (60 - n) * (deadline - t0) / (60 - k0)`. At time_scale 1.0
    this is one second per kill, conservatively — the latch lands ~100 ms
    after the boundary, so every derived deadline is slightly late, never
    early. `n = 60` reduces to the minute deadline itself, which is why the
    per-kill gate IS the minute's never-early rule at the end of a wave.
    """
    return deadline - (KILLS_PER_WAVE - n) * (deadline - latch.t0) / (
        KILLS_PER_WAVE - latch.k0
    )


# The horizon in whole ticks: 36 at the pinned constants. `round` rather than
# `ceil` so a horizon that is a whole number of ticks stays one — `ceil` reads
# a dusty quotient as a spare tick, and this quotient (1.2 / (1/30)) only
# happens to divide exactly today. The count is a bound, not a promise: 36
# already covers a full bullet lifetime (30 ticks) plus the one-tick fire
# queue, which is every kill an in-flight or candidate bullet can still land.
_ROLLOUT_TICKS = round(ROLLOUT_HORIZON_S / DT)


class _Resolved(NamedTuple):
    """One tick's phase-1 outcome: what died, what was born, and what is left
    to carry into the endpoint step."""

    kills: tuple[PredictedKill, ...]
    born: tuple[Rock, ...]
    bullets: list[Bullet]
    rocks: list[Rock]
    next_rock_id: int


def _resolve(
    tick: int,
    kills: int,
    next_rock_id: int,
    bullets: list[Bullet],
    rocks: list[Rock],
) -> _Resolved:
    """Phase 1 for one rollout tick: every eligible bullet x rock pair, swept
    from START-OF-TICK positions and applied in impact order — the mirror of
    `AsteroidsSim._resolve_impacts`.

    Eligible means "was in these lists when the tick began"; the roots and
    children the caller appends afterwards are not in the pair set, which is
    what makes "no intra-tick chains" true for the ghost tracer exactly as it
    is for the sim. Impacts run ascending in time, ties broken on the
    spawn-ordered ids; a bullet is spent by its first one and a rock awards
    exactly one kill, so both drop out of every later pair.
    """
    impacts: list[tuple[float, int, int]] = []
    for bullet in bullets:
        window = min(DT, bullet.ttl)
        for rock in rocks:
            t = sweep_hit(bullet.x, bullet.y, bullet.vx, bullet.vy, rock, window)
            if t is not None:
                impacts.append((t, bullet.id, rock.id))
    if not impacts:
        return _Resolved((), (), bullets, rocks, next_rock_id)
    impacts.sort()
    by_id = {rock.id: rock for rock in rocks}
    landed: list[PredictedKill] = []
    born: list[Rock] = []
    spent: set[int] = set()
    killed: set[int] = set()
    for t, bullet_id, rock_id in impacts:
        if bullet_id in spent or rock_id in killed:
            continue
        spent.add(bullet_id)
        killed.add(rock_id)
        rock = by_id[rock_id]
        kills += 1
        # The tick's own offset plus the sub-tick impact instant: a kill in
        # tick k at local t is k*DT + t sim-seconds from the planning sample.
        landed.append(PredictedKill(tick * DT + t, rock.id, rock.size, kills))
        if _CHILD_SIZE[rock.size] is None:
            continue
        hit = replace(
            rock, x=wrap_x(rock.x + rock.vx * t), y=wrap_y(rock.y + rock.vy * t)
        )
        born.extend(split_children(hit, (next_rock_id, next_rock_id + 1)))
        next_rock_id += 2
    return _Resolved(
        tuple(landed),
        tuple(born),
        [b for b in bullets if b.id not in spent],
        [r for r in rocks if r.id not in killed],
        next_rock_id,
    )


def joint_rollout(
    state: AsteroidsState, *, extra: GhostBullet | None = None
) -> tuple[PredictedKill, ...]:
    """Every kill the deterministic future holds, in time order.

    A JOINT rollout, never a per-bullet test: all in-flight bullets, the
    candidate, every live rock, the pending roots that come due inside the
    horizon and the children of every predicted impact, all resolved
    together. That is what makes the custody gate a preservation test for
    free — a candidate that steals an older bullet's target, or spawns a
    child into its path, changes THIS list, and the caller re-judges every
    entry of it.

    The loop mirrors `AsteroidsSim.tick`'s pinned order for the projectile
    world, step for step: advance the wave clock, pop the due roots (queued,
    so they are targets only from the NEXT tick), sweep phase 1 from
    START-OF-TICK positions through the shared `sweep_hit`, commit the
    survivors' endpoints, retire burnt-out bullets, and append the tick's
    roots and children last. Ids continue from the sim's own counters so the
    equal-time tie order and the identity of every child match bit for bit.

    Two steps of the sim's tick are deliberately NOT modelled:

    * the ship. Phase 2 can kill it, which clears its magazine and so
      REMOVES predicted kills. That can only make pacing lag, the safe
      direction, and modelling it would make the rollout depend on a pose
      the controller is still free to change.
    * everything after a predicted 60th kill. The wave clears atomically in
      that tick, taking the magazine and installing the next schedule, so a
      37th modelled tick would be inventing kills for a wave that does not
      exist yet. The same boundary is why the candidate is withheld from a
      tick predicted as the clear: the sim refuses a trigger held through
      it, so the ghost must not exist there either.

    One documented conservatism: a bullet that starts a tick already INSIDE
    a rock's disc — reachable only when a root or a child materialises on
    top of it — impacts at t = 0, and `landing_now` then reads the frame
    before the one the kill actually renders on. The error is one frame in
    the REFUSING direction for both gates, so it costs a shot, never a
    promise.
    """
    rocks = list(state.rocks())
    bullets = list(state.bullets())
    pending = list(state.pending_spawns())
    wave_elapsed = state.wave_elapsed_s
    kills = state.kills
    next_rock_id = state.next_rock_id
    # The candidate is the bullet the sim's `_fire` would append at the end
    # of the tick being decided, so it carries the id that counter is on.
    queued = (
        None
        if extra is None
        else Bullet(
            id=state.next_bullet_id,
            x=extra.x,
            y=extra.y,
            vx=extra.vx,
            vy=extra.vy,
            ttl=extra.ttl,
        )
    )
    predicted: list[PredictedKill] = []
    for tick in range(_ROLLOUT_TICKS):
        wave_elapsed += DT
        due = 0
        while due < len(pending) and pending[due].t <= wave_elapsed + _TIMER_EPSILON:
            due += 1
        spawning, pending = pending[:due], pending[due:]
        hit = _resolve(tick, kills, next_rock_id, bullets, rocks)
        predicted.extend(hit.kills)
        kills += len(hit.kills)
        bullets, rocks, next_rock_id = hit.bullets, hit.rocks, hit.next_rock_id
        # POSITIONAL construction, not `replace`, and this is the one place
        # in the file where that is worth saying: these two comprehensions
        # run every tick of every rollout, and `dataclasses.replace` — which
        # builds a kwargs dict and re-enters `__init__` through it — measured
        # 40% of the wired tick's own time and 63% cumulative across 818k
        # calls. `Rock` and `Bullet` are frozen dataclasses with pinned field
        # order, so the constructor call is the same object built the cheap
        # way. Anything that reorders those fields must come back here.
        rocks = [
            Rock(
                r.id,
                r.size,
                wrap_x(r.x + r.vx * DT),
                wrap_y(r.y + r.vy * DT),
                r.vx,
                r.vy,
                r.shape,
            )
            for r in rocks
        ]
        alive: list[Bullet] = []
        for bullet in bullets:
            ttl = bullet.ttl - DT
            if ttl <= _TIMER_EPSILON:
                continue  # burned out mid-tick; step 6 bounded its sweep
            alive.append(
                Bullet(
                    bullet.id,
                    wrap_x(bullet.x + bullet.vx * DT),
                    wrap_y(bullet.y + bullet.vy * DT),
                    bullet.vx,
                    bullet.vy,
                    ttl,
                )
            )
        bullets = alive
        if kills == KILLS_PER_WAVE:
            return tuple(predicted)  # the atomic clear: never model past it
        for root in spawning:
            rocks.append(rock_from_root(root, next_rock_id))
            next_rock_id += 1
        rocks.extend(hit.born)
        if queued is not None:
            bullets.append(queued)  # eligible from the next tick, like the sim
            queued = None
        if not bullets:
            # Nothing left that can take a target: no bullet in flight and no
            # candidate still to be queued. Every remaining tick would sweep
            # an empty pair set, so it can add no kill, and `kills` cannot
            # move either — the horizon's remaining ticks are dead. Measured
            # at 62% of all rollout tick-iterations, a fifth of the whole
            # wired tick, so the exit is worth the two lines it costs.
            break
    return tuple(predicted)


def fire_is_legal(
    state: AsteroidsState,
    extra: GhostBullet,
    now: float,
    latch: PacingLatch,
    deadline: float,
    predicted: tuple[PredictedKill, ...] | None = None,
) -> bool:
    """The custody gate (spec §5): may this shot leave?

    Runs the JOINT rollout with the candidate and re-judges the WHOLE
    predicted future, not just the candidate's own kill. Every predicted kill
    must land at or after its second — a hard edge, dust withheld, because
    refusing is the direction that can only cost a shot while permitting can
    cost a promise. Any kill numbered 60 additionally has to land inside the
    delivery window: the per-kill gate at n=60 already IS the minute's
    never-early rule (`second_deadline(60)` reduces to the deadline), and the
    window adds the late edge that makes it a delivery rather than a lag.

    The preservation property of spec §5 falls out of the joint form: a shot
    that would steal an older bullet's target, or spawn a child into its
    path, changes that bullet's predicted kill — and this loop re-judges it.

    Asking about a candidate the sim will refuse anyway — a live cooldown, a
    full magazine, a dead ship — is answered as if it flew. That can only
    add predicted kills and so only refuse more, which is the direction that
    costs a shot instead of a promise; the cheap pre-checks stay with the
    controller, which knows its own trigger. The one refusal that is NOT
    left to the caller is the clearing tick, because there the sim's answer
    changes what the rest of the wave looks like: the rollout withholds the
    candidate from a tick it predicts as the clear.

    `predicted` is that same rollout, when the caller has already run it —
    a controller weighing a shot asks what the candidate BUYS before asking
    whether it may leave, and the two questions read the same list. Passing
    it is an optimisation and nothing else: it must be
    `joint_rollout(state, extra=extra)` for this state and this candidate,
    and omitting it computes exactly that. It is worth threading because
    this rollout is the single most expensive thing the controller does —
    around 40% of a tick, on a Pi's budget.
    """
    if predicted is None:
        predicted = joint_rollout(state, extra=extra)
    for kill in predicted:
        land = landing_now(now, kill.t_rel)
        if land < second_deadline(kill.kill_number, latch, deadline):
            return False
        if kill.kill_number == KILLS_PER_WAVE and not in_window_acting(land, deadline):
            return False
    return True


# How many split GENERATIONS lie between a root's own death and the last kill
# of its tree. A child is born on the tick its parent dies and is a target
# only from the NEXT one, so a big owes two ticks (its mediums, then their
# smalls) and a medium one. A small is the bottom of the tree and owes none —
# which is also why the 60th kill of a wave is always a small.
_SPLIT_DEPTH: dict[Size, int] = {"big": 2, "medium": 1, "small": 0}


def _earliest_clear_rel(state: AsteroidsState) -> float:
    """The soonest sim-instant this wave's 60th kill could POSSIBLY land.

    An OPTIMISTIC structural bound, and every liberty it takes is
    deliberate: each bullet already in flight is credited a kill at this
    instant, every remaining shot is assumed to fire at the minimum cooldown
    and to hit with ZERO flight time, and the ship's pose, aim, drift and
    survival are not modelled at all. Nothing here is calibrated from
    measured play — an empirical rate would make "unreachable" a prediction
    rather than a proof, and this verdict has to be a proof: the director
    swaps the session on it.

    Three constraints are certain enough to honor, and only those:

    * the fire cooldown (and with it the bullet cap, which cannot bind
      tighter — four bullets is exactly what a 1 s lifetime holds at a
      0.25 s cooldown): the last of `shots` fresh shots cannot leave before
      `(shots - 1) * FIRE_COOLDOWN_S`;
    * the spawn schedule: an unspawned rock cannot die before it exists, so
      no root can yield a kill before `root.t - state.wave_elapsed_s`;
    * split-generation depth: a child cannot die before its parent, and it
      is not even a target until the tick after the split.

    Every pending root is under the bound because the whole remaining budget
    must die for the wave to clear — kills + live + scheduled is always
    KILLS_PER_WAVE — so the wave's last kill cannot precede ANY pending
    tree's completion. The terms join under a `max` rather than a sum: each
    is an independent floor, and adding them would invent a bound the
    structure does not support.
    """
    remaining = state.remaining_budget
    free = min(len(state.bullets()), remaining)
    shots = remaining - free
    # Negative with no shots to fire; the outer `max(0.0, ...)` is what
    # floors it, so the term does not restate the floor.
    cooldown_bound = (shots - 1) * FIRE_COOLDOWN_S
    spawn_bound = max(
        (
            (root.t - state.wave_elapsed_s) + _SPLIT_DEPTH[root.size] * DT
            for root in state.pending_spawns()
        ),
        default=0.0,
    )
    return max(0.0, cooldown_bound, spawn_bound)


def trigger_would_arm(state: AsteroidsState, dt: float = DT) -> bool:
    """Would the coming tick turn a `fire` input into an actual bullet?

    `_fire`'s three refusals that are visible from the state alone. The
    cooldown test mirrors the sim's ORDER, not just its value: the tick
    decays the cooldown BEFORE it reads it, so exactly one tick's worth left
    is already spent by the time the trigger is checked. Its fourth refusal
    — a tick that clears the wave — is not a state read at all, and
    `fire_is_legal` already applies it by withholding the candidate from a
    tick the rollout predicts as the clear.

    Public, and it takes the coming tick's `dt`, because the controller asks
    the same question before every shot it weighs: `fire_is_legal` answers
    about a candidate the sim would refuse AS IF IT FLEW — conservative, and
    deliberately leaving these cheap refusals to the caller that knows its
    own trigger. One copy of the sim's order, not two.
    """
    return (
        state.ship_state == "alive"
        and max(0.0, state.fire_cooldown_remaining - dt) <= _TIMER_EPSILON
        and len(state.bullets()) < MAX_BULLETS
    )


def nose_ghost(state: AsteroidsState, rotate: float, thrust: bool) -> GhostBullet:
    """The candidate `AsteroidsInput(rotate, thrust, fire=True)` would fire.

    `_move_ship` under the contemplated input, then `_fire`'s nose offset:
    the tick that consumes the input turns and MOVES the ship before it
    shoots, so the bullet leaves the POST-tick pose — down the heading this
    input arrives at, from the position it arrives at. The order mirrors the
    sim step for step, thrust before drag included, because a candidate that
    is not bit-identical to the shot the sim will produce is a certificate
    for a different bullet. The ship's own velocity is deliberately not
    added to the shot, exactly as in `_fire`.

    One helper, three callers: `assess`'s hold-course ruling below, the
    controller weighing its own input, and the tests' parity check. A second
    copy of this arithmetic is free to drift out of the sim's tick order,
    and the whole delivery rests on it not drifting.
    """
    heading = (state.heading + rotate * TURN_RATE * DT) % math.tau
    # The heading's sine and cosine serve the burn, the nose offset and the
    # shot's velocity alike, so they are taken once.
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    vx, vy = state.ship_vx, state.ship_vy
    if thrust:
        vx += cos_h * THRUST_ACCEL * DT
        vy += sin_h * THRUST_ACCEL * DT
    vx, vy = vx * DRAG_DECAY, vy * DRAG_DECAY
    speed = math.hypot(vx, vy)
    if speed > SHIP_MAX_SPEED:
        vx, vy = vx * SHIP_MAX_SPEED / speed, vy * SHIP_MAX_SPEED / speed
    nose = SHIP_RADIUS + 0.5
    return GhostBullet(
        x=wrap_x(wrap_x(state.ship_x + vx * DT) + cos_h * nose),
        y=wrap_y(wrap_y(state.ship_y + vy * DT) + sin_h * nose),
        vx=cos_h * BULLET_SPEED,
        vy=sin_h * BULLET_SPEED,
    )


def assess(state: AsteroidsState, deadline: float, now: float) -> Reachability:
    """Can this wave still clear inside the delivery window (spec §6)?

    An honest tri-state, and the two decidable verdicts are answered from
    opposite ends:

    * `"unreachable"` is a STRUCTURAL IMPOSSIBILITY PROOF. The optimistic
      bound above says when the 60th kill could conceivably land; if even
      that instant's FRAME is past the window's late edge, no play exists.
    * `"reachable"` is CONSTRUCTIVE and CURRENT-SHOT-ONLY: the wave is one
      kill from the clear and the shot the ship can take THIS TICK, from the
      pose it is actually in, carries kill 60 into the window. It is a
      post-plan ruling, not a plan — the certificate is a rollout that
      contains the kill, and the gate is the custody guard that would let
      the controller take it.
    * `"unknown"` is everything else, and it is the honest answer for every
      promising-but-not-immediate state. "Not yet disproven" is never
      reported as reachable; the director reads unknown optimistically and
      the missed-window fallback carries the rest.

    This JUDGES rather than acts — it reports whether an outcome can still
    land and spends nothing — so the window test is the contract's
    dust-absorbing `past_landing_window`: an ulp of float dust must never be
    the reason a still-deliverable minute is declared dead. The one ACTING
    edge in here is the one inside `fire_is_legal`, and that is right rather
    than inconsistent: "reachable" names a shot the controller may actually
    take, and a shot the acting gate refuses is not one.

    The two verdicts cannot collide. A world with a constructive kill 60
    in-window has an earliest-possible instant no later than that kill, so
    the bound cannot have disproven it — checking the proof first is only
    the cheaper order.
    """
    if past_landing_window(landing_now(now, _earliest_clear_rel(state)), deadline):
        return "unreachable"
    if state.remaining_budget != 1 or not trigger_would_arm(state):
        return "unknown"
    # Hold course is the ONLY candidate this may price. A ship cannot turn
    # instantly, so a ghost swung to some more convenient heading would be
    # reporting a maneuver that has not been flown.
    extra = nose_ghost(state, 0.0, False)
    # The certificate has to be the kill itself. `fire_is_legal` judges the
    # kills a rollout CONTAINS, so it is vacuously true for a shot that hits
    # nothing — passing it is necessary for "reachable" and nowhere near
    # sufficient.
    predicted = joint_rollout(state, extra=extra)
    if not any(k.kill_number == KILLS_PER_WAVE for k in predicted):
        return "unknown"
    # `second_deadline(60)` reduces to the deadline itself for any latch, so
    # this degenerate one — anchored at the instant being judged — cannot
    # distort the window ruling, and no directive is in scope here to latch.
    # The gate re-judges the rollout just run, so it is handed over rather
    # than recomputed: the delivery frames are where this runs, and the
    # rollout is the most expensive thing on them.
    latch = PacingLatch(directive_id=-1, t0=now, k0=state.kills)
    if not fire_is_legal(state, extra, now, latch, deadline, predicted):
        return "unknown"
    return "reachable"
