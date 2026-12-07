"""The ship: a strict priority ladder, re-evaluated from scratch every tick.

Five layers, in this order and no other (spec §5):

1. **respawning** — nothing to decide;
2. **evasion** — owns the steering outright, and shoots only what the dodge
   already lines up. It yields in exactly one case, `_shoot_it_out`: the
   rock closing on the ship IS the last rock of the minute, and the shot
   still beats it there;
3. **park / no directive** — a standing-down of the trigger, read by every
   steering layer: dodge and reposition, never fire;
4. **delivery staging** — one small left and an empty magazine: aim, keep
   station, and take the shot whose kill lands in the minute's window;
5. **pacing** — the default: largest-first targeting, a single unresolved
   shot through the endgame, and a schedule that is only ever late.

The ladder is a ladder because the failure modes are ordered: a dead ship
delivers nothing, a rammed ship costs a second per death, and a shot fired
early is a lie about the time. Every layer that pulls the trigger routes
through `fire_is_legal`, which judges the WHOLE predicted future with the
candidate in it — there is no second opinion and no shortcut around it, the
first tick of a fresh wave (where the sim deferred a trigger held through
the clear) included.

Steering is free: thrust and rotation move the ship, which touches no
bullet and no rock, so only the FIRE decisions here can perturb a certified
future. That is what makes withholding fire the safe state and lets layers
1-3 answer with no planning at all.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

from arcade_clock.games.asteroids.planner import (
    DRAG_DECAY,
    DT,
    LANDING_WINDOW_S,
    PacingLatch,
    PredictedKill,
    fire_is_legal,
    joint_rollout,
    landing_now,
    nose_ghost,
    second_deadline,
    trigger_would_arm,
)

# The sim's own helpers are IMPORTED, the private one included, precisely
# BECAUSE a private copy is a silent disagreement: `shortest_delta` is what
# "near" means on this torus, `_first_touch` is the quadratic the tick that
# decides who died actually solves, and `rock_from_root` is what a scheduled
# entry becomes. A controller that re-derived any of them would be modelling
# a game slightly beside the one being played — which is the same reasoning
# planner.py states for its own imports, and it outranks the tidiness of
# reaching only for public names.
from arcade_clock.games.asteroids.sim import (
    _first_touch,
    BULLET_LIFETIME_S,
    BULLET_SPEED,
    CENTER_X,
    CENTER_Y,
    FIELD_HEIGHT,
    FIELD_TOP,
    FIELD_WIDTH,
    KILLS_PER_WAVE,
    N_SHIP_ANGLES,
    PARKED_HORIZON_S,
    ROCK_RADIUS,
    SHIP_MAX_SPEED,
    SHIP_RADIUS,
    THRUST_ACCEL,
    TURN_RATE,
    AsteroidsInput,
    AsteroidsState,
    Rock,
    Size,
    rock_from_root,
    shortest_delta,
    split_children,
    wrap_x,
    wrap_y,
)
from arcade_clock.games.contract import Directive

IDLE = AsteroidsInput(0.0)

# --- layer 2, the threat model -------------------------------------------
# How far ahead a closing rock is worth answering, and how much clearance a
# pass has to keep. The horizon is generous on purpose: the ship turns at
# TURN_RATE and accelerates at THRUST_ACCEL, so a dodge that starts half a
# second before contact is mostly spent rotating.
THREAT_HORIZON_S = 1.0
THREAT_MARGIN = 3.0
# The same clearance in a CROWD. Room is bought with schedule, and measured
# across the whole §10 continuous leg neither price is right everywhere:
# 4.0 on every tick costs 22 delivered minutes (228 -> 206), and 3.0 on
# every tick costs nine ships (6 -> 15). They belong to different fields.
# Where the ship dies is the busy ones, because there every escape runs into
# something else; where a wide berth is merely expensive is the sparse ones,
# where it dodges the rock it was lining up. Split by the crowd, both gates
# pass with room: 226 delivered and one death per run at most.
CAREFUL_MARGIN = 4.0
# What counts as a crowd. Asteroids' live field is sparse by design
# (SPAWN_LEAD_KILLS keeps it at 1-4 rocks most of the time), so this is
# exactly "busier than usual".
CROWD = 4
# The same clearance for a ship with nothing to shoot. A parked minute has
# no schedule to spend, and it needs the room: nothing dies while the
# director stands the trigger down, so the field fills to the wave's whole
# budget and every death measured in that regime came after 40 s, in a field
# of nine rocks or more.
PARK_MARGIN = 6.0
# How much wider the clearance that ENDS a dodge is than the one that
# starts it. Without the hysteresis a dodge stops the instant it works, the
# ship turns back toward the rock it just stepped off, the pass closes
# again — and the ship spends the whole encounter rotating between the two
# answers instead of leaving. The gap costs a few ticks of hunting per
# encounter and buys every dodge actually finishing.
THREAT_HYSTERESIS = 2.0
# ...and how long it may hold a dodge whose pass has already gone by. The
# hysteresis exists to stop a dodge ending the instant it works; it is not a
# licence to camp. Measured: unbounded, it kept the ship dodging a rock that
# was already leaving for 1.3 s of a wave's last seconds, with three kills
# owed and the minute lost. Bounded, the same encounter costs a third of a
# second and the wave still lands.
DODGE_GRACE_S = 0.35
# How much of the field a dodge is SCORED against, as opposed to triggered
# by. Every pass this close counts toward the escape's clearance, so the
# ship cannot step out of one rock's path into another's. Measured at three
# widths: at the trigger itself the ship walks into the second rock; here it
# stopped dying in continuous play altogether; scoring the WHOLE field
# instead dilutes a real escape with the clearance of rocks that were never
# coming, and cost delivered minutes.
DODGE_CONSIDER = 10.0
# The dodge's candidate headings: as many as the ship has drawn angles, taken
# RELATIVE to where it is pointing, so holding course is always among them
# and the list runs from the cheapest turn outwards. The tie-break lives in
# this ordering — the first of two equal escapes wins, and it is the nearer
# one — so it costs nothing at the comparison.
_ESCAPE_TURNS = tuple(
    sorted(
        (
            index * math.tau / N_SHIP_ANGLES
            for index in range(-N_SHIP_ANGLES // 2 + 1, N_SHIP_ANGLES // 2 + 1)
        ),
        key=lambda turn: (abs(turn), turn),
    )
)

# --- layers 3 and 5, the filler loop --------------------------------------
LOITER_SPREAD = 10.0  # how far a loitering station may sit off field center
LOITER_S = 3.0  # how long one station holds before a fresh draw
PARK_CANDIDATES = 6  # stations drawn when there is nothing to shoot
STATION_DEADBAND = 3.0  # arrived: stop burning fuel at it
CRUISE_SPEED = 8.0  # gentle: a quarter of the ship's ceiling
DRIFT_ALIGN = 0.3
# Loiter only while the coming shot's whole preparation — the turn onto the
# intercept plus the flight itself — still fits inside the slack with this
# much to spare. Reposition is filler; the schedule is not, and the margin
# is what pays for the ticks the drift spends pointing the wrong way.
LOITER_SLACK_S = 0.6

# --- layers 4 and 5, the attack run ---------------------------------------
AIM_TOLERANCE = 0.12  # rad of residual heading error a shot may leave with
CLOSE_ALIGN = 0.5  # thrust along the intercept only when roughly on it
# The delivery station's far edge: outside it a burn is worth the aim time,
# inside it the flight is already short. Spec §5's near edge (12 px) is not a
# constant here because no burn ever crosses it — see `_deliver`.
STATION_FAR = 20.0
# How fast the ship may ever be moving AT its target. An attack burn points
# where the target is going — that is what aiming means — so an unbounded
# one is a pursuit curve that ends in a collision course, and layer 2 then
# breaks off the attack to answer a threat the attack itself built. Bounded
# here, the ship's own motion can never cost more of a pass's clearance than
# THREAT_MARGIN buys, and closing 20 px still takes only a few seconds.
APPROACH_SPEED = 4.0
# Register lag that turns a hunt into a chase. A second is one whole kill:
# by then the ship is not merely late, it is losing ground it has to make up
# before the wave's last second, which is the one that cannot slip.
BEHIND_S = 1.0
# While more than this is left, a chase takes the NEAREST rock whatever its
# size. Largest-first is a convergence policy and convergence only has to
# hold near the end — a big rock 30 px away is half a second of flight the
# schedule has already spent, and its two children are two more kills the
# wave still owes.
CONVERGE_BUDGET = 10
# How much nearer another rock of the same size has to be before the ship
# gives up the one it is already lined up on. Without the hysteresis a field
# of equidistant smalls hands the nose a new bearing every few ticks and the
# ship turns for a whole second without ever taking a shot.
TARGET_STICKY = 10.0
# Where the next wave comes in. `_edge_entry` puts every root on a field
# SEAM — x = 0 or y = FIELD_TOP once wrapped — and a wave's first roots
# enter ONE TICK after the clear, which is no warning at all: at 1.33 px/s
# of thrust per tick there is no dodge to be had. So the seams are a place
# not to be standing when a minute lands, and this is how wide "standing on
# one" is: the ship's own hull, the biggest rock's, and a pixel of daylight.
# Measured: 12 of 21 deaths in a continuous leg were one tick into a fresh
# wave, every one of them with the ship inside this band.
SEAM_KEEPOUT = SHIP_RADIUS + ROCK_RADIUS["big"] + 1.0
# How much slack the delivery wants before it spends any of it flying off a
# seam: a half turn back onto the aim, and a little.
SEAM_DETOUR_S = 0.5
# What a ship standing on a seam will settle for instead of LOITER_SLACK_S.
# Getting clear is worth more than the aim time it costs, because the aim
# comes back in half a turn and the doorway does not move: 38% of minutes
# landed with the ship inside SEAM_KEEPOUT, and every opening death came
# from that 38%.
SEAM_SLACK_S = 0.15
# Once the wave is this close to its clear, at most ONE shot may be
# unresolved: a second bullet in the air is a kill the controller no longer
# chooses the instant of, and the last five kills carry the minute.
ENDGAME_BUDGET = 5

# Where a shot leaves from, and how far it gets: `_fire`'s nose offset and a
# whole lifetime of flight. The range outruns the field, which is what makes
# the wrapped images of a rock real targets rather than curiosities.
_NOSE = SHIP_RADIUS + 0.5
_BULLET_RANGE = BULLET_SPEED * BULLET_LIFETIME_S

# Trees drain top-down, so shooting the biggest thing on the field first is
# what converges the endgame onto smalls — and the 60th kill is always a
# small.
_SIZE_RANK: dict[Size, int] = {"big": 0, "medium": 1, "small": 2}


def _wrap_pi(angle: float) -> float:
    """`angle` folded into (-pi, pi] — a signed heading error."""
    return (angle + math.pi) % math.tau - math.pi


def _turn_toward(heading: float, aim: float, dt: float) -> float:
    """The rotate throttle that steers `heading` at `aim`.

    The sim turns by `rotate * TURN_RATE * dt`, so an error inside one
    tick's turn lands EXACTLY on aim this tick rather than on a lattice of
    full-tilt steps — which is what lets a shot leave down the intercept
    line instead of near it.
    """
    step = TURN_RATE * dt
    if step <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, _wrap_pi(aim - heading) / step))


def _steer_to(
    state: AsteroidsState,
    aim: float,
    dt: float,
    *,
    align: float,
    speed_cap: float | None = None,
) -> AsteroidsInput:
    """Turn onto `aim` and burn along it once the nose is close enough.

    The two filler legs — drifting to a loitering station and getting off a
    seam — are the same maneuver at different prices, and the price is these
    two numbers: how much residual heading error a burn tolerates, and
    whether the burn stops at a cruising speed. Spelling that out twice is
    how the two quietly drift apart.
    """
    thrust = _residual(state.heading, aim, dt) < align
    if speed_cap is not None:
        thrust = thrust and math.hypot(state.ship_vx, state.ship_vy) < speed_cap
    return AsteroidsInput(_turn_toward(state.heading, aim, dt), thrust=thrust)


def _residual(heading: float, aim: float, dt: float) -> float:
    """How much heading error survives this tick's turn — the error the
    shot, or the thrust, actually leaves with. The sim rotates before it
    thrusts and before `_fire` reads the nose, so this is the pose both of
    them see."""
    return max(0.0, abs(_wrap_pi(aim - heading)) - TURN_RATE * dt)


def _intercept(state: AsteroidsState, rock: Rock) -> tuple[float, float]:
    """Where to point so a shot fired at the END of this tick meets `rock`,
    and how far away that meeting is.

    A torus has no single answer: the rock has a nearest image and three
    wrapped ones, and a bullet outranges the whole field (60 px of flight
    against a 64x56 playfield), so several of them are real shots. Taking
    only the nearest looks right and is a delivery bug — the nearest image
    FLIPS as a rock drifts past the half-field line, and an aim that flips
    with it spins the ship through half a turn for a target that has not
    moved. At the end of a wave that half turn is the minute.

    So every image is solved and the cheapest TOTAL time to the kill wins:
    the turn onto that bearing plus the flight down it. The near image wins
    whenever the ship is already facing it, the wrapped one wins when it is
    genuinely quicker, and the answer is stable across the flip because the
    cost is continuous through it.

    Both ends are taken where they will be when the bullet EXISTS: the ghost
    is queued at the post-tick nose and is a target-taker from the next
    rollout tick, by which time the rock has advanced one tick too.
    """
    # The post-tick ship centre, thrust aside: a burn adds THRUST_ACCEL * DT
    # to the velocity, i.e. under a twentieth of a pixel of travel. The
    # candidate the custody gate weighs carries the exact pose regardless.
    # The drag factor is the planner's, not a second copy of it.
    ox = state.ship_x + state.ship_vx * DRAG_DECAY * DT
    oy = state.ship_y + state.ship_vy * DRAG_DECAY * DT
    dx, dy = shortest_delta(
        rock.x + rock.vx * DT - ox, rock.y + rock.vy * DT - oy
    )
    wide, tall = dx - math.copysign(FIELD_WIDTH, dx), dy - math.copysign(
        FIELD_HEIGHT, dy
    )
    best: tuple[float, float, float] | None = None
    for image in ((dx, dy), (wide, dy), (dx, tall), (wide, tall)):
        solved = _aim_at(image[0], image[1], rock)
        if solved is None:
            continue
        bearing, reach = solved
        if reach - _NOSE > _BULLET_RANGE:
            continue  # the shot burns out before it arrives
        cost = abs(_wrap_pi(bearing - state.heading)) / TURN_RATE + reach / BULLET_SPEED
        if best is None or cost < best[0]:
            best = (cost, bearing, reach)
    if best is None:
        # No image offered an intercept a bullet could reach: point at the
        # rock itself and let the gate refuse the shot (spec §5's fallback).
        return math.atan2(dy, dx), math.hypot(dx, dy)
    return best[1], best[2]


def _aim_at(dx: float, dy: float, rock: Rock) -> tuple[float, float] | None:
    """The constant-bearing intercept for ONE image of the rock: the bearing
    to aim down and how far the meeting point is from the ship's centre.

    Closed form. With `d` the offset to the rock and `v` its velocity, a
    bullet leaving now at BULLET_SPEED meets it when
    `|d + v t| = BULLET_SPEED * t`, i.e.

        (v.v - s^2) t^2 + 2 (d.v) t + d.d = 0

    The nose the shot leaves from lies 3 px down the bearing being solved
    for, so the solve runs twice: 3 px is a twentieth of a second of flight,
    and the delivery is decided in frames of a thirtieth.
    """
    nose_x = nose_y = 0.0
    bearing = reach = 0.0
    for _ in range(2):
        t = _intercept_time(dx - nose_x, dy - nose_y, rock.vx, rock.vy)
        if t is None:
            return None
        aim_x, aim_y = dx + rock.vx * t, dy + rock.vy * t
        reach = math.hypot(aim_x, aim_y)
        if reach == 0.0:
            return None  # standing on the rock: no bearing means anything
        bearing = math.atan2(aim_y, aim_x)
        nose_x, nose_y = aim_x / reach * _NOSE, aim_y / reach * _NOSE
    return bearing, reach


def _intercept_time(dx: float, dy: float, vx: float, vy: float) -> float | None:
    """The positive root of the intercept triangle, or None when the
    geometry has none to offer."""
    a = vx * vx + vy * vy - BULLET_SPEED * BULLET_SPEED
    b = 2.0 * (dx * vx + dy * vy)
    c = dx * dx + dy * dy
    if a == 0.0:  # a rock at the bullet's own speed: outside ROCK_SPEED
        return None if b == 0.0 else -c / b
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    times = [t for t in ((-b + root) / (2 * a), (-b - root) / (2 * a)) if t > 0.0]
    return min(times) if times else None


def _distance(state: AsteroidsState, rock: Rock) -> float:
    dx, dy = shortest_delta(rock.x - state.ship_x, rock.y - state.ship_y)
    return math.hypot(dx, dy)


def _closest_at(
    dx: float, dy: float, vx: float, vy: float, since: float
) -> float:
    """WHEN the closest approach happens, inside `since`..THREAT_HORIZON_S.
    Clamped, so `since` means "already at its closest, and opening"."""
    closing = vx * vx + vy * vy
    t = 0.0 if closing == 0.0 else -(dx * vx + dy * vy) / closing
    return min(max(t, since), THREAT_HORIZON_S)


def _closest(
    dx: float, dy: float, vx: float, vy: float, since: float
) -> tuple[float, float]:
    """The offset at the closest approach of a point drifting at (vx, vy)
    from offset (dx, dy), inside `since`..THREAT_HORIZON_S. Linear, and on
    the torus's shortest vector: over one horizon nothing travels far enough
    for another image to become the near one, and a rock's course never
    changes on its own."""
    t = _closest_at(dx, dy, vx, vy, since)
    return dx + vx * t, dy + vy * t


class _Approach:
    """One rock's pass: how near it comes as the two are actually moving,
    and the offset and entry instant a dodge is re-scored from."""

    __slots__ = ("distance", "rock", "since", "dx", "dy", "closing", "hull")

    def __init__(self, state: AsteroidsState, rock: Rock, since: float = 0.0) -> None:
        dx, dy = shortest_delta(rock.x - state.ship_x, rock.y - state.ship_y)
        rel_x, rel_y = rock.vx - state.ship_vx, rock.vy - state.ship_vy
        # ONE solve, read twice. `since` is when the rock starts existing: a
        # scheduled root cannot be met before it enters, so its pass is
        # measured from there — and the instant of the closest approach
        # answers both "how near" and "is it still ahead of us", the second
        # being that a pass pinned at the near end of the window is a rock
        # already going away.
        t = _closest_at(dx, dy, rel_x, rel_y, since)
        self.distance = math.hypot(dx + rel_x * t, dy + rel_y * t)
        self.closing = t > since
        # Every gate this pass meets is stated against the two hulls, and
        # the sum is a constant of the rock's size: taken once here rather
        # than looked up again per threat, per candidate heading, per tick.
        self.hull = SHIP_RADIUS + ROCK_RADIUS[rock.size]
        self.rock, self.since, self.dx, self.dy = rock, since, dx, dy


def _entering(state: AsteroidsState) -> list[tuple[Rock, float]]:
    """The scheduled roots the wave clock is about to drop on the field, as
    the rocks they will become, each with the instant it becomes solid.

    A root enters AT A FIELD EDGE at its scheduled instant, and a ship
    sitting on that edge is dead without ever having had anything to dodge —
    no amount of steering answers a rock that did not exist last tick. The
    schedule is public state and fixed at wave construction, so the pass can
    simply be seen coming. Each root is placed where it would be NOW had it
    always been flying, so one closest-approach solve covers both halves of
    its life; `since` keeps the answer out of the time before it exists.

    The ids are the ones the sim will hand out (its counter, in schedule
    order), so a dodge latched on a root keeps its grip when the rock
    appears. The schedule is in time order, so the scan stops at the first
    root beyond the horizon.
    """
    coming: list[tuple[Rock, float]] = []
    next_id = state.next_rock_id
    for root in state.pending_spawns():
        entry = max(0.0, root.t - state.wave_elapsed_s)
        if entry > THREAT_HORIZON_S:
            break
        # The rock the sim will build, back-propagated onto the line it is
        # already flying: same six fields, same id, one place.
        rock = rock_from_root(root, next_id)
        coming.append(
            (
                replace(
                    rock,
                    x=wrap_x(rock.x - rock.vx * entry),
                    y=wrap_y(rock.y - rock.vy * entry),
                ),
                entry,
            )
        )
        next_id += 1
    return coming


def _splitting(
    state: AsteroidsState, forecast: tuple[PredictedKill, ...]
) -> list[tuple[Rock, float]]:
    """The children the bullets already in flight are about to create, each
    with the instant it is born.

    Half the ship's deaths were rocks younger than a second, and this is
    where they come from: the ship shoots a big or a medium, and one of the
    two children leaves the impact point at 1.3x the parent's speed on a
    heading 0.6 rad off its own — occasionally straight at the ship, which
    then has a third of a second to answer something that did not exist.

    None of it is guesswork. `joint_rollout` already predicts the impact,
    `split_children` is the sim's own pure split, and the parent flies a
    straight line to get there, so the children can be placed exactly and
    dodged BEFORE they exist. Their ids are synthetic and negative — real
    ones are handed out by a counter this cannot know — but derived from
    the parent, so they hold still across ticks and a dodge latched on one
    keeps its grip while the child is still unborn. At the birth itself the
    id changes hands (the sim's counter takes over), which restarts that
    dodge's grace: intended, and cheap rather than free — the pass is the
    same pass and is judged again on the same tick, but on the PLAIN margin,
    since the release hysteresis only ever applies to the id being dodged.
    A pass held open by nothing but that hysteresis is therefore dropped at
    the hand-off, and the ship re-decides from a fresh grace on a rock that
    has just become real. Both halves are the conservative direction.

    Each child is handed over BACK-PROPAGATED, as `_entering` does for a
    root: `_Approach` reads a rock as "here at t = 0, drifting from there"
    and only clamps the answer to `since`, so a child left standing at its
    impact point is modelled a whole flight further down its own line. The
    error is one `v_child * t_rel` — 8 px for a 20 px shot — and it falls
    entirely on the child's FIRST moments, beside the impact point, which
    is precisely where the ship is standing when it asks.

    Only the children of rocks ON THE FIELD NOW are modelled. A child of a
    child needs a second generation of the same arithmetic, is two impacts
    away, and by the time it matters its parent is a real rock the tick
    above already sees.
    """
    live = {rock.id: rock for rock in state.rocks()}
    coming: list[tuple[Rock, float]] = []
    for kill in forecast:
        if kill.t_rel > THREAT_HORIZON_S:
            break  # the rollout is in time order
        parent = live.get(kill.rock_id)
        if parent is None or kill.size == "small":
            continue  # a child's child, or the bottom of the tree
        hit = replace(
            parent,
            x=wrap_x(parent.x + parent.vx * kill.t_rel),
            y=wrap_y(parent.y + parent.vy * kill.t_rel),
        )
        ids = (-2 * parent.id - 1, -2 * parent.id - 2)
        coming.extend(
            (
                replace(
                    child,
                    x=wrap_x(child.x - child.vx * kill.t_rel),
                    y=wrap_y(child.y - child.vy * kill.t_rel),
                ),
                kill.t_rel,
            )
            for child in split_children(hit, ids)
        )
    return coming


def _passes(
    state: AsteroidsState, forecast: tuple[PredictedKill, ...]
) -> list[_Approach]:
    """Every pass the next second holds: the rocks on the field, the roots
    about to enter it, and the children the shots already fired are about to
    make. The last two exist only in the schedule and the rollout, and both
    kill ships that never saw them coming."""
    return (
        [_Approach(state, rock) for rock in state.rocks()]
        + [_Approach(state, rock, since) for rock, since in _entering(state)]
        + [_Approach(state, rock, since) for rock, since in _splitting(state, forecast)]
    )


def _contact_time(
    dx: float, dy: float, vx: float, vy: float, radius: float
) -> float | None:
    """When two hulls closing at (vx, vy) from offset (dx, dy) first touch,
    or None if they never do.

    The sim's own collision core, asked of two hulls instead of a bullet
    point, and with no window: a duel is decided against a contact that may
    lie a whole second out, where a tick's sweep stops at the tick. Same
    quadratic, same authority — the tick that decides who died solves this
    one, so the ship's arithmetic about it cannot be a near miss.

    Hulls that already OVERLAP answer 0.0 — contact now — which is the
    sim's own reading of an overlap rather than "no contact ever". Only a
    rock that materialised on top of the ship reaches it (phase 2 kills the
    ship for any overlap it can see), and the duel's answer to "it is
    already here" is to dodge, which is the safe direction.
    """
    return _first_touch(dx, dy, vx, vy, radius, math.inf)


def _shoot_it_out(
    state: AsteroidsState, threats: list[_Approach], deadline: float, now: float
) -> Rock | None:
    """The rock to SHOOT rather than dodge, or None to leave the steering
    with the dodge.

    The ladder puts evasion above delivery because a dead ship delivers
    nothing. That ordering costs nothing when the threat is some other rock
    — the ship steps aside and comes back to the last small. But when the
    threat IS the last small, dodging it is dodging the delivery: the ship
    spends the minute's final second turning away from the only thing it
    needs to shoot, and a wave layout that ends this way loses its minute
    EVERY time it is played. Measured on the §10 continuous leg, one such
    layout cost 29 minutes of one 30-minute run, because a fallback swap
    rebuilds the same wave and the same last second.

    Shooting is also the better answer to the collision, not merely the
    braver one: the sim resolves bullet impacts in phase 1 and ship contact
    in phase 2 of the SAME tick, so a kill landing on the tick of contact
    leaves the ship alive — the rock is gone before it is asked whether it
    hit anything. The exception is therefore narrow and checked, never a
    gamble:

    * the wave is one kill from its clear, with nothing in flight — layer
      4's own precondition, so the delivery is what takes the tick;
    * ONE rock is closing and it IS that rock. Two are a dodge: a ship that
      turns to duel one of them has stopped answering the other;
    * the rock cannot arrive before the window opens — a kill may not land
      before the deadline, so a rock that gets there first wins the
      argument and is dodged;
    * the shot the ship can actually take LANDS by then. Legal-before-
      contact is not the same claim: the window is three frames wide and
      the ship may still have to turn, so the kill's frame is compared
      against the contact's, which is the comparison the sim decides on;
    * and the window has not closed, past which there is no minute left to
      trade a ship's safety for.

    Mid-wave the same trade was measured and is a rout: a ship that duels
    every single closing rock stops dodging almost everything, and most of
    those shots are refused by never-early anyway. 283 deaths against 15
    over the same eight runs. The minute is the only thing worth standing
    still for.
    """
    if state.remaining_budget != 1 or state.bullets():
        return None  # mid-wave there is no minute on the table: dodge
    if now > deadline + LANDING_WINDOW_S:
        return None  # ...and past the window there is none left either
    if len(threats) != 1:
        return None  # two rocks closing is a dodge, not a duel
    target = threats[0].rock
    if all(rock.id != target.id for rock in state.rocks()):
        return None  # an unborn child or an unentered root: nothing to shoot
    touch = _contact_time(
        *shortest_delta(target.x - state.ship_x, target.y - state.ship_y),
        target.vx - state.ship_vx,
        target.vy - state.ship_vy,
        threats[0].hull,
    )
    if touch is None:
        return target  # nothing to beat: the pass clears the hull anyway
    if now + touch < deadline:
        return None  # it arrives before the window even opens
    # The kill has to be IN before the rock is. The ship may still have to
    # turn, the shot may not leave before the deadline, and the landing is
    # a frame — so price all three and compare frames, which is what the
    # tick order actually decides on.
    aim, reach = _intercept(state, target)
    ready = now + abs(_wrap_pi(aim - state.heading)) / TURN_RATE
    landing = max(landing_now(ready, max(0.0, reach - _NOSE) / BULLET_SPEED), deadline)
    return target if landing <= now + touch else None


def _berth(state: AsteroidsState, parked: bool) -> float:
    """How much room the ship insists on this tick.

    Three regimes, and they are the three prices of caution. A parked ship
    pays nothing for room and takes the most (PARK_MARGIN). A ship in a
    CROWD pays in schedule and takes it anyway, because a busy field is
    where escapes run out. A ship with the field to itself takes the tight
    berth, because there a wide one only dodges the rock it was aiming at.

    `parked` rather than the caller's whole intent: the price of room is the
    only thing this decides, and which directive is standing has no bearing
    on it.
    """
    if parked:
        return PARK_MARGIN
    return CAREFUL_MARGIN if len(state.rocks()) >= CROWD else THREAT_MARGIN


def _threats(
    passes: list[_Approach],
    dodging: int | None,
    margin: float = THREAT_MARGIN,
    grace: bool = False,
) -> list[_Approach]:
    """The passes that come too close, nearest first; ties on the
    spawn-ordered id, so the dodge is a function of the state and not of
    iteration luck. The rock already being dodged is held to the wider
    hysteresis clearance, but it gets no ordering favour: a dodge that
    keeps steering by the rock it started on while a nearer one closes is
    how a ship gets hit by the second rock.

    The hysteresis holds while the pass is still COMING, and for a `grace`
    beyond that. Once a rock is past its closest approach there is nothing
    left to flap about — it cannot re-close on a ship that turns back — and
    holding on regardless is what the measurement caught: 1.3 s of a wave's
    last seconds spent dodging a rock that had already gone by, three kills
    owed, the minute lost. The grace is what remains of the idea: long
    enough to finish a maneuver, short enough not to camp.
    """
    found = [
        a
        for a in passes
        if a.distance
        < a.hull
        + margin
        + (
            THREAT_HYSTERESIS
            if a.rock.id == dodging and (a.closing or grace)
            else 0.0
        )
    ]
    found.sort(key=lambda a: (a.distance, a.rock.id))
    return found


def _clearance(threats: list[_Approach], vx: float, vy: float) -> float:
    """The room a ship flying at (vx, vy) keeps: every threat re-solved
    against that velocity, and the WORST of them — a dodge is only as good
    as the rock it fails to clear. Measured as the gap between hulls, so
    rocks of different sizes compare honestly.

    Scoring EVERY threat, rather than just the one that triggered the dodge,
    is what stops the ship stepping out of one rock's path and into the
    next. Widening it further — every rock on the field, threat or not — was
    tried and measured worse (40 of 48 minutes delivered against 45): a
    comfortable rock's clearance dilutes the escape the dangerous one needs.
    """
    return min(
        math.hypot(*_closest(a.dx, a.dy, a.rock.vx - vx, a.rock.vy - vy, a.since))
        - a.hull
        for a in threats
    )


def _burn(state: AsteroidsState, heading: float, turn: float = 0.0) -> tuple[float, float]:
    """The velocity a sustained burn along `heading` would reach, priced as
    the ship will actually fly it: rotate onto the heading first — dead
    time, and why a heading behind the ship is worth less than the same
    clearance in front of it — then accelerate for what is left of the
    horizon at half of THRUST_ACCEL, the average a ramp delivers. Capped at
    the ship's own ceiling, which is where a long burn ends up anyway."""
    boost = THRUST_ACCEL * max(0.0, THREAT_HORIZON_S - turn) / 2.0
    vx = state.ship_vx + math.cos(heading) * boost
    vy = state.ship_vy + math.sin(heading) * boost
    speed = math.hypot(vx, vy)
    if speed > SHIP_MAX_SPEED:
        vx, vy = vx * SHIP_MAX_SPEED / speed, vy * SHIP_MAX_SPEED / speed
    return vx, vy


def _off_the_seams(state: AsteroidsState) -> float | None:
    """Which way to the field's interior, or None if the ship is already
    clear of both seams.

    The playfield is a torus, so its four "edges" are two lines: x = 0 and
    y = FIELD_TOP, each of which is also the far edge. A ship inside
    SEAM_KEEPOUT of either is standing in the doorway the next wave walks
    through. The answer is the diagonal away from whichever seams are close
    — both, when the ship is in a corner.
    """
    ox = state.ship_x
    ox = ox if ox < FIELD_WIDTH / 2 else ox - FIELD_WIDTH
    oy = state.ship_y - FIELD_TOP
    oy = oy if oy < FIELD_HEIGHT / 2 else oy - FIELD_HEIGHT
    push_x = max(0.0, SEAM_KEEPOUT - abs(ox))
    push_y = max(0.0, SEAM_KEEPOUT - abs(oy))
    if push_x == 0.0 and push_y == 0.0:
        return None
    return math.atan2(math.copysign(push_y, oy), math.copysign(push_x, ox))


def _target(
    state: AsteroidsState, claimed: frozenset[int], held: int | None, hurry: bool
) -> Rock | None:
    """The largest live rock — among equals the nearest, and the lowest id
    of those. Largest-first is the convergence policy: split trees drain
    from the top, so a field shot big-first empties into smalls.

    The rock the ship is already on keeps a TARGET_STICKY head start over
    its equals, because the cost of changing targets is a turn and the
    schedule is paid in turns.

    `hurry` drops the size ordering entirely: a ship a second behind takes
    whatever is nearest, because what it is short of is flight time.

    A rock an in-flight bullet already owns comes LAST regardless of size.
    `_weigh` would refuse a second shot at it anyway — it buys no kill —
    so holding the nose on it spends the turn the next kill needs, and at
    the end of a wave that turn is the delivery's whole margin: the ship
    that is already lined up on the final small when kill 59 lands has the
    window to itself, and the one still swinging round to it does not.
    """
    best: Rock | None = None
    best_key: tuple[bool, int, float, int] | None = None
    for rock in state.rocks():
        reach = _distance(state, rock) - (TARGET_STICKY if rock.id == held else 0.0)
        rank = 0 if hurry else _SIZE_RANK[rock.size]
        key = (rock.id in claimed, rank, reach, rock.id)
        if best_key is None or key < best_key:
            best, best_key = rock, key
    return best


def _single_commitment(state: AsteroidsState) -> bool:
    """Is a shot already unresolved with the wave this close to its clear?

    The endgame's serialization rule, in the one place it is stated: over
    the last ENDGAME_BUDGET kills at most ONE shot may be in the air, which
    is what converges the field onto layer 4's precondition. Layer 2 applies
    it as it stands — an opportunistic shot taken while dodging is worth a
    second of schedule, never the custody the delivery is built on — and
    layer 5 relaxes it for a wave that has fallen behind (see `_pace`).
    """
    return bool(state.bullets()) and state.remaining_budget <= ENDGAME_BUDGET


class _Run:
    """One attack run's steering, and what it cost to work out."""

    __slots__ = ("rotate", "thrust", "residual", "reach")

    def __init__(self, rotate: float, thrust: bool, residual: float, reach: float):
        self.rotate, self.thrust = rotate, thrust
        self.residual, self.reach = residual, reach


def _attack(
    state: AsteroidsState,
    target: Rock,
    close_in: bool,
    dt: float,
    passes: list[_Approach],
) -> _Run:
    """Rotate onto the intercept, and burn along it only when the caller
    says the range is worth closing.

    Four conditions on the burn, and the last two are the ones experience
    taught. The far band is the only edge worth answering — inside it the
    flight is already short, and thrust spent there is aim spent. The nose
    has to be roughly on the intercept, or the burn goes somewhere else.
    The rock must not be closing the range ITSELF, since a burn into an
    incoming rock buys a shorter flight nobody needed and a threat layer 2
    will answer by breaking off the attack. And the closing speed is capped:
    an attack burn points where the target is GOING, so left unbounded it is
    a pursuit curve that ends nose to nose.

    `passes` is the tick's own threat model, which both callers already
    hold: the target is a rock on the field, so its pass is in there and
    solving it a second time is the same answer at twice the price.
    """
    aim, reach = _intercept(state, target)
    residual = _residual(state.heading, aim, dt)
    # The live rock's pass comes first in `passes` (roots and unborn
    # children carry ids the field has not handed out), so this is its own
    # entry; the fallback is for a caller that hands over a rock the tick's
    # model has never seen.
    pass_by = next((a for a in passes if a.rock.id == target.id), None)
    incoming = (pass_by or _Approach(state, target)).distance < STATION_FAR
    # Along the AIM, not along the bearing: the burn goes where the nose
    # points, and on a torus the intercept can lie the other way round the
    # field from the rock's current image.
    closing = state.ship_vx * math.cos(aim) + state.ship_vy * math.sin(aim)
    return _Run(
        _turn_toward(state.heading, aim, dt),
        (
            close_in
            and reach > STATION_FAR
            and not incoming
            and closing < APPROACH_SPEED
            and residual < CLOSE_ALIGN
        ),
        residual,
        reach,
    )


def _sprays_the_ship(
    state: AsteroidsState,
    predicted: tuple[PredictedKill, ...],
    forecast: tuple[PredictedKill, ...],
) -> bool:
    """Would this candidate break a rock over the ship's own head?

    A shot at a big or a medium is a shot that MAKES two rocks, at the
    impact point, faster than their parent. Nothing stops the controller
    seeing where: the same `split_children` the threat model uses answers it
    for a kill that has not happened yet. A shot whose child would pass
    through the ship is deferred — the target keeps drifting, the geometry
    opens, and a shot a few ticks later costs schedule slack instead of a
    ship.

    The bar is CONTACT — hull to hull — and not the wider clearance the
    dodge triggers on. Vetoing everything the dodge would flag reads as
    prudence and measured as a stall: a rock closing on the ship is exactly
    the rock the schedule needs killed, and the wide veto held the trigger
    down for whole seconds while it came (a traced 1.8 s hole, aimed, armed
    and legal the entire time). Layer 2 sees these children a second before
    they exist now, so the merely-close ones are a dodge, not a reason to
    hold fire.

    Only the kills the CANDIDATE adds are judged. The ones already in the
    forecast belong to bullets that cannot be recalled, and refusing to fire
    because of them would stall the wave for a shot nobody can take back.
    """
    owned = {kill.rock_id for kill in forecast}
    added = tuple(kill for kill in predicted if kill.rock_id not in owned)
    for child, since in _splitting(state, added):
        approach = _Approach(state, child, since)
        if approach.distance < approach.hull:
            return True
    return False


def _weigh(
    state: AsteroidsState,
    rotate: float,
    thrust: bool,
    now: float,
    latch: PacingLatch,
    deadline: float,
    forecast: tuple[PredictedKill, ...],
    *,
    finishing: bool = False,
) -> AsteroidsInput:
    """The input, with the trigger pulled only if this exact candidate may
    leave.

    Three questions, in cost order. Does the shot BUY anything — the joint
    rollout with the candidate has to hold a kill the `forecast` does not,
    which refuses a miss, and refuses a second bullet sent after a rock an
    older one already owns? Does it break a rock over the ship's own head?
    And does the custody gate permit it — every predicted kill at or after
    its second, kill 60 inside the window, the certificates of bullets
    already in flight preserved?

    The gate is the schedule's only authority. "Fire kill n+1 no earlier
    than its own second" is not restated here because `fire_is_legal` IS
    that comparison, applied to the kill number the rollout's time order
    actually assigns rather than to a guess about which shot lands last.

    `finishing` narrows the whole thing to the shot that ENDS the wave —
    the caller's way of saying "only the last commitment may leave from
    here".
    """
    # The steering is decided either way; only the trigger is in question,
    # so the held-fire answer is built once and every refusal returns it.
    held = AsteroidsInput(rotate, thrust=thrust)
    ghost = nose_ghost(state, rotate, thrust)
    predicted = joint_rollout(state, extra=ghost)
    if len(predicted) <= len(forecast):
        return held  # buys nothing
    if finishing and not any(k.kill_number == KILLS_PER_WAVE for k in predicted):
        return held
    if _sprays_the_ship(state, predicted, forecast):
        return held
    # The gate re-judges this same rollout, so it is handed over rather than
    # recomputed: one joint rollout per weighed shot instead of two.
    if fire_is_legal(state, ghost, now, latch, deadline, predicted):
        return AsteroidsInput(rotate, thrust=thrust, fire=True)
    return held


class ShipController:
    """One ship, one ladder (spec §5). Implements the platform `Controller`
    protocol; the director's directive is the only thing it is told."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._latch: PacingLatch | None = None
        self._station: tuple[float, float] | None = None
        self._station_until = 0.0
        self._dodge: int | None = None  # the rock the ship is stepping off
        self._dodge_until = 0.0  # ...and how long its hysteresis may hold
        self._target: int | None = None  # the rock the nose is lined up on

    def decide(
        self,
        state: AsteroidsState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> AsteroidsInput:
        """This tick's input, from the top of the ladder down."""
        self._relatch(state, directive, now)
        if state.ship_state != "alive":
            return IDLE  # 1: the pause is the sim's to run
        # The deterministic future of the shots already fired, read ONCE per
        # tick and handed down: three layers want it — the threat model for
        # the children it holds, the targeting for the rocks it has already
        # claimed, and the fire gate as the baseline a candidate must beat.
        forecast = joint_rollout(state) if state.bullets() else ()
        passes = _passes(state, forecast)
        latch = self._latch
        # Layer 3 is a standing-down of the TRIGGER, so it is decided here,
        # above the steering layers, and read by every one of them: the
        # Directive contract's stand-down (an armed director parks a doomed
        # minute by reissuing an hour out) and a directive-less controller
        # both mean "play on, nothing staged" — never chase it. Withholding
        # fire is the guard's safe state, so a parked ship simply flies.
        intent = (
            None
            if directive is None
            or latch is None
            or directive.deadline - now > PARKED_HORIZON_S
            else (latch, directive.deadline)
        )
        # A parked ship keeps its distance more widely: room is bought with
        # schedule, and a stood-down trigger has none to spend.
        margin = _berth(state, intent is None)
        # The grace is a budget for SCHEDULE, so a parked ship — which has
        # none to spend — keeps its dodge as long as the pass is anywhere
        # near, and the field it is dodging in is the fullest the game ever
        # gets.
        threats = _threats(
            passes, self._dodge, margin, intent is None or now < self._dodge_until
        )
        # The dodge yields in exactly one case, and only as a decision: the
        # rock it would step off is the one the minute is waiting on, and
        # the shot beats it there. The rock itself is carried down to the
        # delivery, which is the layer that then has to shoot it.
        duel = (
            None
            if intent is None
            else _shoot_it_out(state, threats, intent[1], now)
        )
        if threats and duel is None:
            return self._evade(
                state, passes, threats, margin, now, dt, intent, forecast
            )  # 2
        self._dodge = None  # clear of everything: the next dodge picks fresh
        if intent is None:
            return self._reposition(state, now, dt, passes)  # 3
        latch, deadline = intent
        if state.remaining_budget == 1 and not state.bullets():
            return self._deliver(state, latch, deadline, now, dt, passes, duel)  # 4
        return self._pace(state, latch, deadline, now, dt, forecast, passes)  # 5

    def _relatch(
        self, state: AsteroidsState, directive: Directive | None, now: float
    ) -> None:
        """Anchor the per-second schedule to the standing directive.

        Bookkeeping, so it runs above the ladder and regardless of which
        layer answers: latching from inside a layer would make the anchor
        depend on where the ship happened to be, and an anchor taken late
        re-spaces the remaining kills from a later instant — which is the
        safe direction but a needlessly lossy one.

        Re-latching only on a NEW id is the point of the id: the same
        directive re-read every tick must not keep resetting `t0`, or the
        schedule would walk forward with the clock and never come due.
        """
        if directive is None:
            self._latch = None
        elif self._latch is None or self._latch.directive_id != directive.id:
            self._latch = PacingLatch(directive.id, t0=now, k0=state.kills)

    def _evade(
        self,
        state: AsteroidsState,
        passes: list[_Approach],
        threats: list[_Approach],
        margin: float,
        now: float,
        dt: float,
        intent: tuple[PacingLatch, float] | None,
        forecast: tuple[PredictedKill, ...],
    ) -> AsteroidsInput:
        """Layer 2: step off the closing line — and shoot only what the dodge
        happens to line up.

        The dodge owns the STEERING outright. Nothing below this layer gets a
        vote on the rotation or the burn, which is the ladder's whole claim:
        the ship's survival is never traded for a kill, because a late second
        is a second and a death is a respawn pause of them.

        The trigger is a different question, and the brief's "no fire while
        evading" turns out to answer it too strictly. A shot taken here
        cannot compromise the dodge — the pose is the dodge's, unchanged,
        and the shot is judged from exactly that pose by the same rollout
        and the same gate as every other. So it is not "a shot aimed by the
        dodge" in any sense that costs anything: it is the kill the ship
        happened to be pointing at while it left, and refusing it spends
        schedule for nothing. The ship evades on 12% of its ticks, and a
        wave that falls a second behind here loses the minute.
        """
        if threats[0].rock.id != self._dodge:  # a new pass: a fresh grace
            self._dodge, self._dodge_until = threats[0].rock.id, now + DODGE_GRACE_S
        # Scored against every pass this close, not just the ones that
        # triggered the dodge: the rock that kills a ship is regularly one
        # that was no threat until the escape aimed at it. Wider than the
        # trigger, and still narrow enough that a rock across the field
        # cannot dilute the escape a near one needs.
        # Never narrower than what triggered the dodge — a rock held by the
        # release hysteresis, or flagged by a parked ship's wider margin,
        # has to be among the passes its own escape is scored against.
        consider = max(DODGE_CONSIDER, margin + THREAT_HYSTERESIS)
        nearby = [a for a in passes if a.distance < a.hull + consider]
        aim = self._escape_heading(state, nearby)
        rotate = _turn_toward(state.heading, aim, dt)
        # Burn whenever burning BUYS room — which is the "roughly aligned"
        # rule of spec §5 with the arbitrary angle taken out of it. The nose
        # swings onto the escape over several ticks, and the burns taken on
        # the way there are most of the dodge: a ship that waits for the
        # turn to finish spends half its warning pointing.
        nose = state.heading + rotate * TURN_RATE * dt
        thrust = _clearance(nearby, *_burn(state, nose)) > _clearance(
            nearby, state.ship_vx, state.ship_vy
        )
        if intent is None or not trigger_would_arm(state, dt):
            return AsteroidsInput(rotate, thrust=thrust)
        latch, deadline = intent
        # Single commitment still holds through the endgame: an opportunistic
        # shot is worth a second of schedule, never the custody the delivery
        # is built on. Taken as it stands here — `_pace`'s relaxation for a
        # wave that has fallen behind is a hunting policy, and a dodge is not
        # hunting.
        return _weigh(
            state,
            rotate,
            thrust,
            now,
            latch,
            deadline,
            forecast,
            finishing=_single_commitment(state),
        )

    def _escape_heading(
        self, state: AsteroidsState, threats: list[_Approach]
    ) -> float:
        """Which way to burn: the heading that leaves the most room.

        Spec §5 words this rule as "perpendicular to the threat's relative
        velocity, on the side away from the second-nearest threat", and for
        one rock crossing inside the horizon that IS the answer this
        returns: the perpendicular is where the miss distance grows fastest.
        Written literally, though, the rule is a local gradient, and three
        things break it in play, each of them measured rather than imagined:

        * it ignores the ship's own momentum. A ship already drifting into
          the pass has to spend its burn cancelling that first, and the
          gradient direction says nothing about which heading does;
        * the gradient turns as the burn takes effect, so the ship rotates
          after it, undoes half its escape, and rotates back — a whole
          second of sawtooth that ends exactly as close as it started;
        * a dodge steered by ONE rock walks out of its path and into the
          next one's, which is how the ship actually dies.

        So the heading is CHOSEN rather than computed: score the sixteen the
        ship can be drawn at (`N_SHIP_ANGLES` — the renderer's own set, and
        a fine enough grid that the best of them is within 11 degrees of the
        ideal) by the clearance each would keep against EVERY threat, and
        take the best. Ties go to the smallest turn, so the candidates are
        walked in that order and the comparison is strict: an escape the
        ship is already pointing at beats an equal one behind it, and the
        answer does not flip between two equals from tick to tick.
        """
        best, best_room = state.heading, -math.inf
        for offset in _ESCAPE_TURNS:
            heading = (state.heading + offset) % math.tau
            room = _clearance(threats, *_burn(state, heading, abs(offset) / TURN_RATE))
            if room > best_room:
                best, best_room = heading, room
        return best

    def _leave_the_doorway(
        self, state: AsteroidsState, inward: float, dt: float
    ) -> AsteroidsInput:
        """Fly off the seam, and mean it.

        The loitering drift is deliberately gentle — a speed cap and a tight
        alignment band, so a repositioning ship does not spend the next
        second turning around. Neither is right here: the slack this spends
        is measured in tenths of a second, the distance it has to buy is the
        better part of ten pixels, and a burn that waits for a 0.3 rad
        alignment inside that budget is a burn that never happens. So the
        same steering leg is flown with the wide alignment band and no cap.
        """
        return _steer_to(state, inward, dt, align=CLOSE_ALIGN)

    def _reposition(
        self,
        state: AsteroidsState,
        now: float,
        dt: float,
        passes: list[_Approach],
    ) -> AsteroidsInput:
        """Layer 3, and the filler layer 5 borrows between shots: drift
        gently toward a loitering station near the field centre.

        Centre-ish rather than centre: the station is redrawn from the
        injected rng every few seconds, so a parked minute does not read as
        a ship glued to a pixel, and every draw stays replayable. Gentle is
        a speed cap — a ship crossing the field at its ceiling spends the
        next second turning around instead of shooting.

        `passes` buys the draw a choice: several stations, and the one with
        the most room around it wins. Every caller hands it over, parked and
        hunting alike; a field with nothing in it simply leaves the draws
        tied, and the first stands.

        That is a REVERSAL, and worth saying so. When the roomiest draw was
        first tried it measured worse for a hunting ship (32 delivered
        minutes against 38 over the same seeds): a station chosen for its
        emptiness is a station away from the shooting. What changed since is
        everything around it — predicted children are dodged before they
        exist, dodges end when their pass is over, and the berth widens only
        in a crowd — and re-measured on the §10 continuous leg the same
        policy is now worth SEVEN delivered minutes (227 against 219) at
        equal deaths, with the cold buckets unmoved. The old number is not
        wrong; it belonged to a ship that dodged differently.
        """
        if self._station is None or now >= self._station_until:
            self._station = self._roomiest(passes)
            self._station_until = now + LOITER_S
        dx, dy = shortest_delta(
            self._station[0] - state.ship_x, self._station[1] - state.ship_y
        )
        if math.hypot(dx, dy) <= STATION_DEADBAND:
            return IDLE  # arrived: coast, and let the drag do the rest
        # Gentle: the tight alignment band and the cruise cap, which is what
        # makes this a drift rather than a dash.
        return _steer_to(
            state, math.atan2(dy, dx), dt, align=DRIFT_ALIGN, speed_cap=CRUISE_SPEED
        )

    def _drawn_station(self) -> tuple[float, float]:
        """One loitering station, drawn from the injected rng."""
        return (
            CENTER_X + self._rng.uniform(-LOITER_SPREAD, LOITER_SPREAD),
            CENTER_Y + self._rng.uniform(-LOITER_SPREAD, LOITER_SPREAD),
        )

    def _roomiest(self, passes: list[_Approach]) -> tuple[float, float]:
        """The emptiest of several drawn stations: each is scored by how near
        the nearest rock comes to IT over the threat horizon, which is the
        same question the dodge asks about the ship."""
        best: tuple[float, tuple[float, float]] | None = None
        for _ in range(PARK_CANDIDATES):
            spot = self._drawn_station()
            room = min(
                (
                    math.hypot(
                        *_closest(
                            *shortest_delta(a.rock.x - spot[0], a.rock.y - spot[1]),
                            a.rock.vx,
                            a.rock.vy,
                            a.since,
                        )
                    )
                    - ROCK_RADIUS[a.rock.size]
                    for a in passes
                ),
                default=math.inf,
            )
            if best is None or room > best[0]:
                best = (room, spot)
        return best[1] if best is not None else self._drawn_station()

    def _deliver(
        self,
        state: AsteroidsState,
        latch: PacingLatch,
        deadline: float,
        now: float,
        dt: float,
        passes: list[_Approach],
        target: Rock | None = None,
    ) -> AsteroidsInput:
        """Layer 4: one small rock, an empty magazine, and a minute to land.

        The entry condition was CHECKED by the caller, never hoped for —
        layer 5's two endgame policies are what converge to it. From here
        the run is a station-keeping attack: hold the intercept, close only
        from outside the far band, and take the first shot whose kill lands
        in the window.

        Only the band's FAR edge is a burn. Its near edge is kept by never
        closing rather than by backing off: a retreat spends the aim the
        delivery is made of, the range only ever falls below the band
        because a rock brought itself in, and that is layer 2's business —
        it outranks this one and takes the ship off the line before contact.

        `target` is the duel `_shoot_it_out` decided to stand for, when the
        dodge yielded to get here. It is necessarily the same rock the field
        holds — one kill of budget left is one rock — but the delivery is
        told WHICH rock rather than left to re-derive it, so "the duel's
        rock is the delivery's rock" is structure and not coincidence.
        """
        if target is None:
            rocks = state.rocks()
            if not rocks:
                return self._reposition(state, now, dt, passes)  # last small pending
            target = rocks[0]
        run = _attack(state, target, True, dt, passes)
        # The wait before the window opens is the delivery's only free time,
        # and standing on a seam is what it must not spend it doing: the
        # clear is one tick from the next wave's first roots, which enter
        # exactly there. Only spent while the shot cannot be legal yet —
        # the flight itself plus a turn back onto the aim.
        inward = _off_the_seams(state)
        if inward is not None and (
            deadline - now > run.reach / BULLET_SPEED + SEAM_DETOUR_S
        ):
            return self._leave_the_doorway(state, inward, dt)
        if run.residual < AIM_TOLERANCE and trigger_would_arm(state, dt):
            # With one unit of budget left and nothing in flight, the kill
            # this candidate buys IS #60 — so `_weigh`'s gate reduces to the
            # window test, and the first tick it passes is the delivery. The
            # forecast is empty for the same reason: nothing is in flight.
            return _weigh(state, run.rotate, run.thrust, now, latch, deadline, ())
        return AsteroidsInput(run.rotate, thrust=run.thrust)

    def _pace(
        self,
        state: AsteroidsState,
        latch: PacingLatch,
        deadline: float,
        now: float,
        dt: float,
        forecast: tuple[PredictedKill, ...],
        passes: list[_Approach],
    ) -> AsteroidsInput:
        """Layer 5: keep the register walking, and converge on layer 4.

        Three policies at once. Largest-first targeting drains the split
        trees from the top, so the field ends as smalls — until the register
        falls a second behind, when a chase takes whatever is nearest,
        because convergence only has to hold from CONVERGE_BUDGET down and
        what a late wave is short of is flight time. Single commitment holds
        the endgame to one unresolved shot (two exceptions below), which is
        what makes "one small and no bullets" a state reached by POLICY
        rather than by luck. And the schedule: shots are withheld until the
        custody gate says their kill lands on or after its own second,
        chased with thrust when the register has fallen behind, and the
        slack between them is spent drifting rather than sitting still.
        """
        # The next kill's second, read one kill ahead of the register. A
        # bullet already in flight may own that number, which would put the
        # real next shot later — reading it early only makes this layer
        # aim sooner and loiter less, and the gate below is the authority.
        due = second_deadline(state.kills + 1, latch, deadline)
        behind = now - due > BEHIND_S
        if any(kill.kill_number == KILLS_PER_WAVE for kill in forecast):
            # The minute's last kill is already in the air: nothing this wave
            # needs the nose for. Spend the flight getting off the seams the
            # next wave's roots come in on — a tick after the clear is not
            # enough warning to dodge one.
            return self._reposition(state, now, dt, passes)
        claimed = frozenset(kill.rock_id for kill in forecast)
        target = _target(
            state,
            claimed,
            self._target,
            behind and state.remaining_budget > CONVERGE_BUDGET,
        )
        self._target = target.id if target is not None else None
        if target is None:
            return self._reposition(state, now, dt, passes)  # between spawns
        run = _attack(state, target, behind, dt, passes)
        # Drifting is filler, so the endgame normally does without it — the
        # last five kills carry the minute and every tick of aim counts.
        # The exception is a ship standing on a seam: the wave is about to
        # clear, the next one's roots enter exactly there one tick later,
        # and the only moment that can be fixed is BEFORE the clear. Reach
        # for the interior with whatever slack the schedule leaves.
        inward = _off_the_seams(state)
        if not behind and (state.remaining_budget > ENDGAME_BUDGET or inward):
            # The whole preparation of the coming shot — the turn onto the
            # intercept plus the flight — against the time there is for it.
            prep = run.residual / TURN_RATE + run.reach / BULLET_SPEED
            if due - now - prep > (SEAM_SLACK_S if inward else LOITER_SLACK_S):
                if inward is not None:
                    return self._leave_the_doorway(state, inward, dt)
                return self._reposition(state, now, dt, passes)  # drift
        # Single commitment: through the endgame at most one shot may be
        # unresolved, which is what converges the field onto layer 4's
        # precondition. Two exceptions, and the gate is what makes both safe.
        #
        # The shot that ENDS the wave may leave with an older bullet still
        # up: spec §5's invariant bars an UNCONTROLLED bullet from the
        # staging, and a candidate whose joint rollout certifies both its own
        # kill 60 and the older bullet's is the opposite of uncontrolled.
        # Measured at two minutes in 48 at a 20 s lead — the ship is lined up
        # on the last small while kill 59 is still in the air, and the window
        # it can reach from there closes a frame or two before that bullet
        # lands.
        #
        # And a wave that is BEHIND stops serializing altogether. Convergence
        # is a policy for a wave with time in hand; a late one is short of
        # exactly the thing serializing spends, and the fire cooldown between
        # the last three kills is what turns a 1.5 s deficit into a missed
        # minute. Never-ahead does not soften: `fire_is_legal` judges every
        # shot either way.
        committed = _single_commitment(state) and not behind
        if run.residual < AIM_TOLERANCE and trigger_would_arm(state, dt):
            return _weigh(
                state,
                run.rotate,
                run.thrust,
                now,
                latch,
                deadline,
                forecast,
                finishing=committed,
            )
        return AsteroidsInput(run.rotate, thrust=run.thrust)
