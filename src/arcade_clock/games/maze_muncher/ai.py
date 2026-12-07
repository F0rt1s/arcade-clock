"""Maze Muncher's controllers: one muncher stance machine, three ghosts.

Spec §6's stance table, first match wins — RAMPAGE, ENDGAME, PARK, PACE.
This module implements the table itself, both filters and all four stances:
PACE and PARK, which need no delivery arithmetic, ENDGAME, which is nothing
but, and RAMPAGE, which is every minute's last twenty seconds.

ENDGAME is where the clock is actually told. It sweeps the stragglers on a
planned tour, walks to the staging center the planner names one to three
edges off the boundary, and then WAITS there — `MazeInput(hold=True)`, one
re-examined tick at a time — until the tick whose crossing would RENDER
inside the landing window. The padding is that hold and nothing else: no
lap of the maze is ever walked to burn time, and no raw arrival time is
ever compared against the deadline. The one comparison is the planner's
`in_window_acting(landing_now(now, t_rel), deadline)`, whose early edge is
hard, because the final dot is eaten once and a crossing that computes even
a frame early is a lie about the time.

RAMPAGE is every minute's last twenty seconds, and it is the one stance no
controller decides alone: on the first tick its clause turns true, the
muncher and all three ghosts run `planner.rampage_plan` over the same
pre-tick state and latch the same answer under `directive.id` (spec §6). The
muncher then walks its legs in spec §5's order — the pellet, up to two
hunts, the sweep through whatever dots are left, and the handoff to ENDGAME
for the boundary — lifting the reservation on ONLY the center the leg it is
on is for, while the ghosts it named run the escape routes the same plan
drew. No channel between them, and none needed.

The filters are what make every stance safe rather than only the delivering
one: SAFETY refuses an edge into anything a hunting ghost can reach in one,
and RESERVATION refuses the two centers the clock is made of — the final
dot and the pellet. Because RESERVATION is
stance-independent, a session with NO directive at all plays its natural
game and still cannot spend the boundary, which is the property the
director's park leans on.

Decisions are latched by `(directive id, center_visit_seq)`: dwelling on a
center does not replan, revisiting one decides afresh. All randomness would
come from the injected rng — PACE and PARK spend none, since their
tie-break is `Direction` order rather than a draw.

THE GHOSTS are the other half of the same conversation, and the half that
carries the never-caught invariant. One stance machine (scatter, chase,
frightened) drives all three; the personality is a TARGET FUNCTION and
nothing else. Spec §6's DIRECTIVE elasticity is gated on there being a
directive to defend — otherwise the plain scatter/chase cycle runs, so a
stand-down never turns the pressure off — and its magnitude is read from
public state (`dots_eaten` against the same capped pacing target PACE uses)
rather than from the directive, so no channel between the four controllers
is ever needed.

Over all of it sits the SPACING GUARD: a hunting ghost never takes an edge
into anything within one edge of what the muncher could reach this tick.
It is not a preference — it outranks the personality, the schedule and the
no-reversal rule alike, and it is the reason the muncher's escapes always
succeed. The two filters are NOT symmetric, and that asymmetry is the
ruling this game learned the hard way (spec §6, amended): the ghost's guard
is the primary never-catch invariant and reaches two edges out from
everything the muncher could touch, while the muncher's own filter is
defence-in-depth at ONE edge — the tiles a ghost stands on or can step to.
Drawn any wider it double-counted the guard, sealing corridors the ghosts
were already holding open and stalling the muncher for whole chase phases.
The near miss the game wants is what the two of them leave over.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass

from arcade_clock.games.contract import Directive
from arcade_clock.games.maze_muncher.maze import (
    TILE_COLS,
    TILE_ROWS,
    Maze,
    Tile,
    bfs_dist,
    bfs_from,
    # "A walk that never crosses these centers", from the module that BUILDS
    # the graphs — see `planner.py`'s import of the same name.
    without as _without,
)
from arcade_clock.games.maze_muncher.planner import (
    HANDOFF_LEAD_S,
    Catch,
    RampagePlan,
    dotted_path,
    escape_ahead,
    fleeing_maze,
    ghost_reach,
    hunt_affordable,
    hunting_maze,
    in_window_acting,
    landing_now,
    muncher_could_take,
    plan_catch,
    plan_final_approach,
    plan_tour,
    rampage_plan,
    shortest_path,
)
from arcade_clock.games.maze_muncher.sim import (
    DELTA,
    EDGE_S,
    ENTITY_COUNT,
    OUTCOME_MAZE_CLEAR,
    MazeInput,
    MazeState,
    # The sim's own rules about walking ITS world, imported rather than
    # copied — the same call `planner.py` makes and for the same reason.
    # `_neighbor` IS the tunnel-aware step, `_OPPOSITE` IS the reversal, and
    # `offset_step` IS the reading that says which center a decision belongs
    # to. A transcription here would be one rule with a second place to
    # drift apart in. Same game, so spec §1's allowlist is happy.
    _OPPOSITE,
    _neighbor,
    heading_to,
    offset_step,
)

log = logging.getLogger("clock.maze_muncher.ai")

# Spec §6's stance thresholds. Normal deadlines sit <= ~61 s out and the
# director's park reissues ~3600 s out, so 120 s separates them cleanly.
#
# FIFTEEN seconds of lead, ruled during implementation and up from ten. The
# §12 harness measured where the minutes were dying: at T-10 the pacing has
# ten or eleven dots still out — IN BAND, one a second, exactly as designed —
# and ten seconds is not enough to tour them AND stage AND release. The sweep
# is what the lead is for, so the lead is now long enough to finish it; the
# longer staging holds that follow are sanctioned pacing (spec §6, amended),
# and they are held, not walked, so nothing else about the delivery changes.
#
# LEFT AT 15 THROUGH THE USER'S TWENTY-SECOND FRENZY, and the round that
# raised it to 20 was reverted as a proven no-op: 7 wired minutes x 1770
# frames come out byte-identical either way, and the ENDGAME stance is never
# selected in the (15, 20] window on any seed swept. It cannot be — see
# `_rampage_active` below and `planner._RELEASE_HORIZON_S`, which gates a
# release at ~T-11 whatever the lead says.
ENDGAME_LEAD_S = 15.0
PARK_THRESHOLD_S = 120.0
# TWENTY seconds of rampage, every minute (spec §5/§6). A USER DESIGN
# CHANGE, in the user's own words: "the frenzy only has 10 seconds to find a
# pellet and hunt the ghosts. This sometimes is not enough, lets start the
# frenzy at :40 and give muncher 20 seconds to find the pellet and hunt the
# ghosts." It is one fright long, as it always was.
#
# The whole of it is played over dotted corridor: the muncher hunts THROUGH
# the dots it still owes the clock, so the counter never stalls while the
# ghosts are blue.
#
# THE HANDOFF IS THE DOT SET, not the clock, and this lead is why: it COVERS
# ENDGAME's, so anywhere ENDGAME's time clause is true RAMPAGE's is true as
# well. ENDGAME is therefore only ever selected when RAMPAGE's OTHER clause
# goes false — nothing but the boundary left — which is also why `_deliver`'s
# straggler branch is unreachable through the table (it is kept as a guard,
# and covered at the unit).
RAMPAGE_LEAD_S = 20.0

PACE = "pace"
PARK = "park"
ENDGAME = "endgame"
RAMPAGE = "rampage"

# The pacing target's ceiling: one dot a second, and the LAST dot is the
# minute boundary, which no stance may spend before its release. Dot 59 is
# an ordinary dot again (as ruled from the visual check) — the rampage eats
# it inside the fright like any other, so the pace tops out one below sixty
# rather than two.
_PACE_CAP = 59
# The ±2 dot band spec §6 writes both the muncher's pacing and the ghosts'
# elasticity in. ONE constant, but NOT one predicate, and the difference is
# worth naming: the muncher reads it as HYSTERESIS — chaining runs until
# `eaten` is more than this many dots ahead of the target, then loitering
# runs until the target has caught all the way up, and its "behind" has no
# band at all — while the ghosts read it as a symmetric dead zone around the
# same capped target (`_pace_target`). Half a band on each side of the
# muncher's flip would flap once a second; a band on only one side of the
# ghosts' would leave them latched in one branch.
_AHEAD_BAND = 2
# The mark the END of a minute starts at: from here `_pace_target` asks for
# the band's top edge rather than the clock's own count (spec §6, as ruled),
# because a count that is merely on time at :46 is a count that leaves the
# endgame everything to do. Read in every stance — the muncher's chase/loiter
# hysteresis and the ghosts' elasticity both — so it is load-bearing whatever
# the stance table says.
#
# ITS OWN RULING, not a function of any lead. A round that re-derived it as
# `60 - RAMPAGE_LEAD_S` was reverted: the arithmetic did not even hold (a
# fifteen-second endgame would put the mark at 45, not 46), and unlike the
# ENDGAME_LEAD change it was NOT inert — 3 of 25 wired minutes diverged, one
# each way. 46 is where the measurement put it and where it stays until a
# measurement moves it.
_BAND_EDGE_S = 46.0
# A quarry this close is admitted without asking the schedule anything: the
# muncher closes at more than twice a frightened ghost's speed, so three
# edges is about a second of walking and the dots it passes on the way are
# `dotted_path`'s to collect. This is the opportunistic hunting that always
# worked, kept as a FLOOR under the schedule gate below rather than as the
# cap it used to be (spec §5/§6, as ruled).
_FREE_CHASE_EDGES = 3
# How far a hunting ghost is projected. ONE edge, ruled during
# implementation and down from two: the ghost-side spacing guard is the
# PRIMARY never-catch invariant (`_danger`, proven at 0 unsafe steps in
# 320 000), and this filter is defence-in-depth behind it. At two, the belt
# DOUBLE-COUNTED that guard — a chase-phase ghost orbiting at guard distance
# projected over the corridor the muncher wanted, and the measured cost was
# whole ten-second dry spells with forty dots still on the board (spec §6,
# amended; Task 13's harness read 3/432 minutes delivered before this).
_GHOST_PROJECTION_EDGES = 1
# The latch key's stand-in for "no directive at all" — a real id is never
# negative, so a directive appearing or vanishing is always a key change.
_NO_DIRECTIVE = -1

def _within(
    graph: dict[Tile, tuple[Tile, ...]], sources: set[Tile], radius: int
) -> set[Tile]:
    """Every tile within `radius` edges of any of `sources`."""
    seen = set(sources)
    frontier = set(sources)
    for _ in range(radius):
        frontier = {
            n for tile in frontier for n in graph.get(tile, ()) if n not in seen
        }
        seen |= frontier
    return seen


def _threatened(state: MazeState) -> set[Tile]:
    """Every tile a hunting ghost could occupy inside a ONE-edge projection.

    Only `normal` ghosts: a frightened one is prey, and eyes and a
    respawning ghost are out of the hunt entirely — exactly the modes the
    sim's own catch rule reads. Each projection starts from the ghost's
    geometric tile AND from the tile its heading points into, since
    mid-edge it is already committed to that one, and spreads over the
    UNDIRECTED ghost graph, which is a supergraph of the muncher's: a
    distance through the pen can only be shorter.

    ONE edge and not two, and the reason is the OTHER filter. Over-reporting
    a threat is not free — it sends the muncher the long way round, and when
    the long way round is also covered it sends it nowhere. The ghosts' own
    guard (`_danger`) already refuses every tile within two edges of the
    muncher, so a hunting ghost is never nearer than three; a 2-edge belt on
    top of that reached back over the corridor the muncher was standing in
    and sealed it for as long as a chase phase lasted. Measured: two total
    stalls a minute, one dot in ten seconds with forty on the board. At one
    edge the filter still refuses every tile a ghost can be standing on or
    step to — which is what a catch is made of — and the guard behind it is
    what makes the near miss a near miss.
    """
    graph = state.maze.ggraph
    sources: set[Tile] = set()
    for ghost in range(1, ENTITY_COUNT):
        if state.mode(ghost) != "normal":
            continue
        here = state.tile(ghost)
        sources.add(here)
        ahead = _neighbor(here, state.heading(ghost), graph)
        if ahead is not None:
            sources.add(ahead)
    return _within(graph, sources, _GHOST_PROJECTION_EDGES)


def _reserved(state: MazeState) -> set[Tile]:
    """The centers no ordinary continuation may cross.

    TWO centers, and no more (as ruled from the visual check): the final dot
    IS the minute boundary, and the pellet is the rampage's to spend. Dot 59
    used to be reserved as well, for a four-second ceremony that had to find
    it on a schedule; the frenzy eats it in passing like any
    other dot. Each is reserved only while it still holds something — once
    eaten, a center that went on blocking would narrow the maze for no
    reason.

    The two exemptions are the stances that own these crossings: ENDGAME's
    scheduled release and RAMPAGE's leg order. Both lift entries out of what
    this returns rather than skipping the filter, so the ladder below stays
    whole — and `_plan` does the lifting ONCE, because the set is read in
    two places (its own `blocked`, and `_rank`'s dot set) and a lift that
    reached only one of them would be a bug in either direction.
    """
    maze = state.maze
    # THE BOUNDARY IS WHATEVER IS LEFT (the surplus ruling). There is no
    # `final_dot` any more: the board is placed with a surplus and thinned
    # toward the muncher, so the sixtieth dot is simply the last one
    # standing. It becomes reserved at the moment it becomes the only one,
    # which is exactly when `dots_on_board_target` says one remains — and
    # until then there is nothing to protect, because eating any dot while
    # others remain cannot deliver the minute.
    #
    # THIS IS WHAT NOW CARRIES NEVER-EARLY. See `_deliver`'s release for
    # the rest of the argument.
    reserved = set(state.dots_remaining) if len(state.dots_remaining) == 1 else set()
    if state.pellet_alive:
        reserved.add(maze.pellet)
    return reserved


def _rampage_active(
    state: MazeState, directive: Directive | None, now: float
) -> bool:
    """Spec §6's stance table, row 1 — as a PREDICATE, because four
    controllers ask it.

    A directive, unparked, asking for the outcome this game can cause, the
    boundary inside `RAMPAGE_LEAD_S`, and something still out there to eat.
    EVERY minute has a rampage now, and its END is the state it leaves
    behind: once the boundary is the only dot left there is nothing to hunt
    THROUGH, so the table falls to ENDGAME and the staged release delivers
    the minute from inside the fright (as ruled from the visual check —
    "the last dot being eaten while frenzied"). The muncher reads it as the
    first row of its table and the ghosts read it as "is there a plan to
    latch", and they have to agree on the tick, or the latch would not be
    the same one.

    The park clause is free and so is not re-tested, exactly as ENDGAME's
    is: a parked deadline sits over `PARK_THRESHOLD_S` out, which cannot be
    inside a twenty-second lead. The tests pin that ordering.
    """
    return (
        directive is not None
        and directive.outcome == OUTCOME_MAZE_CLEAR
        and now >= directive.deadline - RAMPAGE_LEAD_S
        and len(state.dots_remaining) > 1
    )


def _latch_rampage(
    latch: tuple[int, RampagePlan] | None,
    state: MazeState,
    directive: Directive | None,
    now: float,
) -> tuple[int, RampagePlan] | None:
    """The live latch of spec §6, shared by all four controllers.

    ONE plan per directive: computed on the first tick `_rampage_active`
    turns true and held under `directive.id` from then on, so every
    controller in the scene derives it from the same pre-tick state and the
    same `now` and none of them ever needs to hear what another decided. A
    re-issued directive is a new id and so a fresh plan — which is right,
    because a re-issued directive is how the deadline moves.

    Held PAST the rampage's own end (the last ordinary dot eaten flips the
    predicate false) so the ghosts it hunted keep their escape routes for
    whatever is left of the fright. Dropped only when the directive does.
    """
    if directive is None:
        return None
    if latch is not None and latch[0] == directive.id:
        return latch
    if not _rampage_active(state, directive, now):
        return None
    return (directive.id, rampage_plan(state, directive.deadline, now))


def _pivot(
    state: MazeState, entity: int, graph: dict[Tile, tuple[Tile, ...]]
) -> tuple[Tile, Tile | None]:
    """(the center this decision departs from, the center behind it).

    Not "where the entity is" but "the next center it will stand on":
    where it stands when it is ON one, and the center it is walking TOWARD
    when it is not. Both are the same rule — an input reaches the sim next
    tick, `_apply` only latches the turn, and `_depart` spends it at the
    next center reached, which for an entity already in flight is the one
    ahead of it.

    `state.tile(entity)` is the GEOMETRIC tile, which flips to the far tile
    at the halfway mark, so the offset alone cannot say which end is which.
    The heading settles it: an offset pointing along the heading means the
    first half of the edge (the center ahead is the next one), an offset
    pointing against it means the far half (the center ahead is this one).
    A mid-segment reversal flips the heading and both readings with it.

    Shared by both controllers because it is one rule about the sim's
    movement model, read in the caller's own graph: the muncher's, which
    has no pen at all, or the ghosts', which does.
    """
    here = state.tile(entity)
    heading = state.heading(entity)
    step = offset_step(state, entity)
    pivot = here
    if step is not None:
        ahead = _neighbor(here, heading, graph)
        if step == DELTA[heading] and ahead is not None:
            pivot = ahead
    return pivot, _neighbor(pivot, _OPPOSITE[heading], graph)


def _departure(state: MazeState) -> tuple[Tile, Tile | None]:
    """The muncher's pivot, in the maze the muncher may walk.

    It is the reading the reservation filter needs: the crossing it must
    refuse is the far end of the edge this decision chooses, and the far
    end of the edge already being walked was chosen (and filtered) one
    center ago.

    The mid-edge case looks unreachable and is not. At 30 fps an edge is
    exactly ten ticks, so a muncher that starts on a center lands on
    every center it crosses and is standing still each time it decides —
    but a MID-RAMPAGE cold start — any minute's, since the rampage is every
    minute's — sets it down PART WAY along the rampage route (sim
    `_place_along`), after which every arrival falls mid-tick, and a held
    muncher re-decides all the way to the center it is stopping on.
    A ghost is mid-edge almost always: its edge is 4/9 s, which is not a
    whole number of ticks at any frame rate the registry pins.
    """
    return _pivot(state, 0, state.maze.mgraph)


def _pace_target_at(elapsed: float) -> int:
    """`_pace_target`'s formula at a stated instant.

    Split out for the chase gate (`_chase_pays`), which has to ask what the
    clock will be asking for when a chase ENDS rather than what it asks for
    now. One formula, so the pacing, the ghosts' elasticity and the gate
    cannot drift apart — see `_pace_target` for what it means.
    """
    wanted = math.floor(elapsed)
    if elapsed > _BAND_EDGE_S:
        wanted += _AHEAD_BAND
    return min(_PACE_CAP, wanted)


def _pace_target(state: MazeState) -> int:
    """The dot count the clock is asking for RIGHT NOW: one a second, capped.

    The cap is the whole reason this is a function and not a subtraction.
    Sixty dots are one minute's worth, but the last of them is the boundary,
    so the reservation filter holds `dots_eaten` at 59 for as long as a
    minute runs over — while `floor(elapsed_in_level)` climbs for ever.
    Compared against the uncapped clock, an over-running minute reads as
    further and further BEHIND, which is a state no schedule can ever leave.

    EVERY MINUTE RIDES THE BAND'S TOP EDGE AT THE END. Spec §5 pins the
    rampage's timeline at it — the pellet at `:40` with the counter already
    two dots ahead — because the rampage has twenty seconds and a fright to
    spend and cannot also be recovering stragglers. The §12
    harness then measured the ORDINARY minute dying of the same arithmetic
    one stance further along: asking for `floor(elapsed)` and being content
    with it leaves ten dots out at T-10, which is exactly what one a second
    means, and the sweep has to tour them AND stage AND release in the lead
    it has left. So from `_BAND_EDGE_S` the ask is two dots ahead of the
    clock in EVERY minute (spec §6, amended) — the band's own edge and not a
    step past it: the drift a viewer reads (`eaten - floor(elapsed)`) is +2
    at worst by construction, and the caps below are untouched.

    One reader would have got that right by luck; two would not. So the one
    formula serves both — PACE's chase/loiter hysteresis and the ghosts'
    elasticity — and neither can drift from it. The ghosts' side of the edge
    is deliberate too: a muncher that has not reached it yet reads as BEHIND
    to them, and spec §6's behind clause is exactly "open its lanes".

    THIS is `_BAND_EDGE_S`'s ONLY reader, and it is live in every stance:
    `_plan` computes the pacing flags alongside the stance rather than under
    it, and the ghosts read the same formula whatever the muncher is doing,
    so the +2 edge is asked for past :46 under ENDGAME and RAMPAGE as well.
    (Its other reader — a `:59`-only pellet pre-stage inside PACE — went
    with the every-minute rampage, code and all: the RAMPAGE plan owns the
    approach to the pellet from T-20, and there was nothing left for a bias
    to improve.)
    """
    return _pace_target_at(state.elapsed_in_level)


def _on_center(state: MazeState) -> bool:
    """Is the muncher standing exactly ON a center?

    `_departure` reads the same offset to decide which center a decision
    belongs to; ENDGAME's release needs the stricter question, because the
    crossing it schedules is a whole number of edges from a standing start
    and a muncher a sliver short of the center would walk a sliver further.
    Both are `offset_step`, which is the point of it being one function.
    """
    return offset_step(state, 0) is None


@dataclass(frozen=True)
class _Delivery:
    """A delivering stance's intent for one tick, decided BEFORE the filters
    run — ENDGAME's and RAMPAGE's alike.

    `target` is the center to walk to. None is a WAIT, which
    `MazeInput(hold=True)` expresses in both the shapes ENDGAME needs it:
    standing still on staging, and finishing an edge already in flight — a
    hold stops at the NEXT center, so one issued mid-edge neither shortens
    nor lengthens the edge being walked, and a crossing already released
    still lands on the tick it was scheduled for. (It also RE-ALIGNS a
    muncher whose arrivals fall mid-tick, which is how a mid-rampage cold
    start leaves one: it comes to rest exactly on a center, and every edge
    after that is ten whole ticks again.)

    `lift` is which reserved centers this decision is allowed to cross:
    ENDGAME's release names the boundary, and RAMPAGE names the pellet on
    the leg that is for it. It has to be known before the filters, because
    the set it is subtracted from is what BOTH readings of the reservation
    filter are built from.
    """

    target: Tile | None
    lift: frozenset[Tile] = frozenset()


class MuncherController:
    """Entity 0's controller — the platform `Controller` protocol."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._latch: tuple[int, int, MazeInput] | None = None
        # Hysteresis state, not a stance: PACE flips it, and it survives
        # across latch points because that is the whole point of it.
        self._chasing = True
        self._warned: int | None = None
        self._rampage: tuple[int, RampagePlan] | None = None

    def decide(
        self,
        state: MazeState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> MazeInput:
        """One turn (or a hold) for the coming tick.

        `dt` is not read: every decision here is a fact about the maze at
        this instant, and the one piece of arithmetic that IS timed —
        ENDGAME's release — runs on the planner's frame grid, not on the
        tick length.

        The latch is what stops the muncher replanning under its own feet:
        a decision applies at the center it is walking toward, so
        re-deciding it every frame as the ghosts shuffle would turn a
        latched turn into a mid-edge reversal. THREE things are not dwells
        and so are not latched: a hold, which is a WAIT rather than a plan
        — the ghost it waits on moves, so it is re-examined every tick — a
        catch, which teleports the muncher to its spawn and leaves whatever
        was staged belonging to a center it is no longer on, and a LEVEL
        BOUNDARY, which is the same argument one maze larger (below).
        """
        if state.mode(0) == "caught_freeze":
            self._latch = None
        # BEFORE the decision latch, and that ordering is the whole of spec
        # §6's "same tick": a muncher mid-edge would otherwise skip the tick
        # the ghosts latched on and plan from a maze that had moved under it.
        self._rampage = _latch_rampage(self._rampage, state, directive, now)
        if state.phase != "play":
            return self._idle(state)
        directive_id = _NO_DIRECTIVE if directive is None else directive.id
        seq = state.center_visit_seq(0)
        latched = self._latch
        if latched is not None:
            staged_id, staged_seq, command = latched
            if (staged_id, staged_seq) == (directive_id, seq) and not command.hold:
                return command
        decision = self._plan(state, directive, now)
        self._latch = (directive_id, seq, decision)
        return decision

    def _idle(self, state: MazeState) -> MazeInput:
        """The celebration and the build: no decision, and no latch either.

        THE LATCH MUST GO, and that is a FIX rather than an optimisation
        (a USER RULING, after the review characterised the defect). Its key
        is `(directive.id, center_visit_seq)`, and across a boundary neither
        moves: nothing ARRIVES during the 21 clearing ticks and 30 build
        ticks — `_Actor.place` sets the cast down without visiting a center
        — and the directive is issued on the clearing tick. So a decision
        taken during the beat used to be spent as the first PLAY command of
        the NEXT maze: computed against a cleared board where every
        candidate prices at infinity and `_rank` falls through to the raw
        `Direction` tie-break, then applied at a spawn tile it never saw,
        overriding the westward opening heading `_place_for_build` sets on
        purpose. Dropping it here is the narrowest seam that fixes it —
        narrower than bumping `seq` in `place()`, which would redefine a
        PUBLIC counter that means "centers visited" for the drift readers,
        the replay snapshots and the ghosts' own reversal rules as well.

        The ROUTING goes with it, which is the free half: the sim validates
        these inputs and discards them (spec §5), so 51 frames a minute
        were paying for a guard, a tour and up to four searches to produce a
        command nothing could spend. What still runs is the bookkeeping that
        must not skip a beat — the rampage latch above, and the pacing
        hysteresis here — because a stance machine that stopped watching
        would come back to `play` with a stale flag and turn the first tick
        into a spurious reversal.
        """
        self._pacing(state)
        self._latch = None
        return MazeInput()

    def _plan(
        self, state: MazeState, directive: Directive | None, now: float
    ) -> MazeInput:
        """One fresh decision: the filters, then the stance, then the
        fallback ladder — safe continuation, safe reversal, hold.

        Both filters run in every stance and the reversal is held to them
        too; only the order of preference is the stance's business. The
        reversal is otherwise kept OUT of the ordinary candidates, because
        reversing without a reason is the tell that gives a rigged muncher
        away — the one reason being the clock, below.
        """
        stance = self._stance(state, directive, now)
        chasing, behind = self._pacing(state)
        pivot, back = _departure(state)
        graph = state.maze.mgraph
        reserved, threatened = _reserved(state), _threatened(state)
        delivery = None
        if stance == ENDGAME:
            assert directive is not None, "the stance table selected on one"
            delivery = self._deliver(
                state,
                directive.deadline,
                now,
                pivot,
                # The maze ENDGAME may route through — minus the pivot's own
                # removal. Both filters refuse EDGES, and a muncher standing
                # inside a ghost's projection is a routine tick: cutting the
                # center it is departing FROM out of its own graph left it
                # with no route at all, which measured as two thirds of the
                # straggler sweep's decisions on one layout. The step this
                # returns is held to `blocked` below regardless.
                _without(graph, (reserved | threatened) - {pivot}),
                reserved,
                threatened,
            )
        elif stance == RAMPAGE:
            assert directive is not None, "the stance table selected on one"
            latched = self._rampage
            # The plan is latched in `decide`, before this runs, and the
            # stance's own clause is the one the latch is taken on.
            assert latched is not None, "the stance table selected on a plan"
            delivery = self._rampage_leg(
                state, latched[1], directive.deadline, now, pivot, reserved, threatened
            )
        if delivery is not None:
            # THE lift, spec §6's exemptions from the reservation filter —
            # and it is applied HERE, to the set both readings of that filter
            # are built from, rather than inside the stance. `blocked` below
            # is what lets the crossing be WALKED; `_rank`'s dot set is what
            # makes the muncher AIM at it. Lifting one without the other is a
            # muncher allowed over a center that never chooses to go there.
            reserved = reserved - delivery.lift
        blocked = reserved | threatened
        if delivery is not None:
            if delivery.target is None:
                return MazeInput(hold=True)
            assert delivery.target in graph[pivot], "the step is a graph edge"
            if delivery.target not in blocked:
                # A delivering stance overrules the no-reversal rule: the
                # stragglers are where they are, the quarry is where it is,
                # and the boundary is due.
                return MazeInput(turn=heading_to(pivot, delivery.target))
            # Safety refused the scheduled step. The ladder plays the tick
            # out — with the boundary already lifted when this was the
            # release, so a chase that finds another way round the covered
            # edge is still aiming at it.
        retreat = back is not None and back not in blocked
        candidates = [
            neighbor
            for neighbor in graph[pivot]
            if neighbor != back and neighbor not in blocked
        ]
        loitering = stance == PACE and not chasing
        if retreat and stance != PARK and ((chasing and behind) or loitering):
            # BEING BEHIND is a reason, so the turn back is scored like any
            # other continuation rather than waiting at the bottom of the
            # ladder. Without this the chase is not a descent at all: a dot
            # one edge behind stays unreachable until some loop happens to
            # come round to it, and on a real layout that is where whole
            # seconds of the minute go. `_rank` still makes it earn the
            # place — it wins only on a STRICTLY better walk, never a tie.
            #
            # A reversal does ABANDON the pivot, dot and all, which the
            # scoring cannot see (every candidate prices the pivot's own
            # dot at one edge either way). Refusing it over a dotted pivot
            # was written and then removed: across twelve simulated minutes
            # — six seeds, both layout kinds — no decision point ever came
            # up where a dotted pivot was the only thing standing between a
            # winning reversal and the muncher. See the task report.
            #
            # BEING AHEAD IS THE OTHER REASON (the dot-surplus ruling), and
            # it needs the retreat for the opposite purpose. Loitering means
            # walking where the dots are NOT, and the one tile guaranteed
            # not to have one is the tile just eaten — the one behind. On a
            # sixty-dot board that hardly mattered: by the time anyone was
            # ahead half the maze was cleared and there was always an empty
            # corridor forward. A board carrying a SURPLUS has none, so
            # excluding the retreat left every continuation dotted and the
            # loiter ate its way further ahead with each step. Measured at
            # surplus 24: the counter reached FOURTEEN dots ahead of the
            # clock, which is exactly as broken as fourteen behind.
            assert back is not None
            candidates.append(back)
        if candidates:
            # WHICH WAY to prefer, and it is the only thing the stance still
            # decides down here. PACE asks `_pacing`; PARK loiters
            # unconditionally (no target, no hysteresis, the reservation
            # filter behind it, park safety total by construction); ENDGAME
            # and RAMPAGE reach this line only when the stance had nothing
            # to say or safety refused the step it named, and chasing is the
            # honest fallback there — with a center lifted it is that
            # crossing being chased, and with everything still reserved it
            # is the pacing the stance was doing anyway.
            chosen = self._rank(
                state,
                pivot,
                candidates,
                _without(graph, blocked),
                reserved,
                chasing=chasing if stance == PACE else stance != PARK,
                back=back,
            )
            return MazeInput(turn=heading_to(pivot, chosen))
        if retreat:
            assert back is not None
            return MazeInput(turn=heading_to(pivot, back))
        return MazeInput(hold=True)

    def _pacing(self, state: MazeState) -> tuple[bool, bool]:
        """(chasing, behind) — the hysteresis flag, and whether the clock is
        ahead of the count.

        Read every decision whatever the stance, because it is a fact about
        the clock rather than about the stance: a session that spends a
        minute parked comes back to a flag that has been watching.

        The target is `_pace_target`'s — `min(59, floor(elapsed) + 2)` in
        the late band — and it is shared with the ghosts' elasticity so the
        two sides cannot drift.
        Chaining runs until `eaten` is more than two dots ahead, then
        loitering runs until the target has caught all the way up; half a
        band on each side would flap once a second.
        """
        target = _pace_target(state)
        if state.dots_eaten > target + _AHEAD_BAND:
            self._chasing = False
        elif state.dots_eaten <= target:
            self._chasing = True
        return self._chasing, state.dots_eaten < target

    def _stance(
        self, state: MazeState, directive: Directive | None, now: float
    ) -> str:
        """Spec §6's table, first match wins."""
        if directive is None:
            return PACE
        if directive.outcome != OUTCOME_MAZE_CLEAR and self._warned != directive.id:
            # The director asked for something this game does not know how
            # to cause. Not fatal — PACE ignores it — but it is a wiring
            # bug, so it is said out loud once per directive.
            self._warned = directive.id
            log.warning(
                "unknown_outcome",
                extra={"outcome": directive.outcome, "directive_id": directive.id},
            )
        lead = directive.deadline - now
        if _rampage_active(state, directive, now):
            # Row 1, and it outranks ENDGAME on purpose: this lead COVERS
            # ENDGAME's, so wherever that clause is true this one is too,
            # and every minute has its twenty seconds of frenzy to spend
            # first. The rampage ENDS by
            # falling through this row — nothing left but the boundary makes
            # it false — which is exactly the handoff spec §5 asks for.
            return RAMPAGE
        if directive.outcome == OUTCOME_MAZE_CLEAR and lead <= ENDGAME_LEAD_S:
            # The table's "unparked" clause is free here and so is not
            # re-tested: a parked deadline is more than PARK_THRESHOLD_S
            # out, which cannot sit inside a lead an order of magnitude
            # shorter. The tests pin that ordering so it stays free.
            return ENDGAME
        if lead > PARK_THRESHOLD_S:
            # The park reads the deadline ALONE: a stood-down session is
            # told to play on whatever the outcome says.
            return PARK
        return PACE

    def _deliver(
        self,
        state: MazeState,
        deadline: float,
        now: float,
        pivot: Tile,
        open_graph: dict[Tile, tuple[Tile, ...]],
        reserved: set[Tile],
        threatened: set[Tile],
    ) -> _Delivery | None:
        """ENDGAME's tick (spec §6): stragglers, then staging, then release.

        Three phases in order, because each is the next one's precondition.

        STRAGGLERS: while any ordinary dot is left, the boundary is not yet
        a straight line and `plan_final_approach` will not schedule one, so
        the stance walks `plan_tour`'s nearest-neighbour tour of them — a
        tour and not a re-aimed hop, because the lead is about thirty edges
        and a straggler field measured at nine to seventeen dots does not
        fit inside it twice.

        STAGING: with the boundary alone left, the planner names a center
        one to three edges off it and the stance walks there.

        RELEASE: standing on staging, every held tick asks whether a
        crossing STARTED NOW would RENDER inside the window —
        `in_window_acting(landing_now(now, t_rel), deadline)`, the planner's
        hard early edge, never a comparison of raw times. The first tick
        that says yes is the delivery; every tick before it is a hold, which
        is what makes the padding a WAIT rather than a lap of the maze.

        None means ENDGAME has nothing to say, and the ordinary ladder plays
        the tick out with the boundary still reserved: no reachable
        straggler, a deadline no release inside the horizon can land on (a
        miss, which the director's fallback owns), or the pellet's turn,
        which is RAMPAGE's. `plan_final_approach`
        answering None is a STATE and not an error — it says so both for
        that missed deadline and for a muncher whose geometric tile IS the
        boundary already — so nothing here re-plans against it.
        """

        def unsealed() -> dict[Tile, tuple[Tile, ...]]:
            """The whole maze minus the reservations: where to route when
            the safety filter has sealed the target off ENTIRELY.

            The same two-level reading `_rank` chases on, for the same
            reason. A roaming ghost's projection covers whole corridors, and
            on one measured layout it left two thirds of the straggler
            sweep's decisions with no reachable dot at all — a stance with
            no route wanders, where one walked up to the seal is standing
            where the dot is the moment the ghost moves on. Nothing is
            admitted by this: the step it produces is still held to
            `blocked` by the caller.
            """
            return _without(state.maze.mgraph, reserved - {pivot})

        if state.dots_remaining - reserved:
            # ...which is the RAMPAGE's sweep, and it is the same function:
            # both stances tour whatever ordinary dots are left, on the
            # safety-filtered maze first and the whole one only if safety
            # sealed the field off entirely.
            #
            # UNREACHABLE through the stance table since the user's change,
            # and kept for the same reason as the guard below: RAMPAGE's
            # lead now equals ENDGAME's and RAMPAGE is the earlier row, so
            # this stance is only ever selected once the boundary is the
            # only dot left — which is exactly when this branch does not
            # run. It stays because it is one line and because the leads
            # coinciding is a RULING, not a law; `_deliver` should not need
            # rewriting the day they part again.
            step = self._sweep(state, pivot, reserved, threatened, open_graph)
            return _Delivery(step) if step is not None else None
        if len(state.dots_remaining) != 1:
            # UNREACHABLE, and kept as a guard rather than deleted: with no
            # stragglers left, `dots_remaining` is either one dot or EMPTY,
            # and an empty one is the level-complete beat, where the sim
            # takes the tick before any stance is selected. If that ever
            # changes, this returns None instead of asking
            # `plan_final_approach` about a maze with no boundary in it.
            return None
        # THE BOUNDARY, read off the board rather than off the maze: with the
        # surplus thinned to one dot, that dot is the sixtieth by
        # construction (`maze.dots_on_board_target`).
        final = next(iter(state.dots_remaining))
        if not _on_center(state):
            # Mid-edge, the arithmetic belongs to the center AHEAD:
            # `plan_final_approach` re-derives staging from the GEOMETRIC
            # tile, which past the halfway mark is the center already left,
            # and staging is position-dependent — re-deciding on it here
            # would turn an approach, or a released crossing, around. So
            # stop on the center ahead and ask there. It costs nothing: the
            # edge in flight completes on the same tick either way.
            return _Delivery(None)
        approach = plan_final_approach(state, deadline, now)
        if approach is None:
            return None
        if pivot != approach.staging:
            route = shortest_path(open_graph, pivot, approach.staging)
            if route is None:
                route = shortest_path(unsealed(), pivot, approach.staging)
            if route is None or len(route) < 2:
                return None
            return _Delivery(route[1])
        t_rel = (len(approach.route) - 1) * EDGE_S
        if not in_window_acting(landing_now(now, t_rel), deadline):
            return _Delivery(None)  # the pad: hold, and ask again next tick
        return _Delivery(approach.route[1], frozenset({final}))

    def _rampage_leg(
        self,
        state: MazeState,
        plan: RampagePlan,
        deadline: float,
        now: float,
        pivot: Tile,
        reserved: set[Tile],
        threatened: set[Tile],
    ) -> _Delivery | None:
        """RAMPAGE's tick (spec §5's timeline): the pellet, the hunts, the sweep.

        THREE legs, and WHICH ONE this tick belongs to is read from public
        state rather than from a counter — so a catch, a re-issued directive
        or a fright that runs out early is just a leg that is over:

        - the pellet, while it is alive and still pays for itself. It is
          what makes the other two legs possible, so it outranks them.
        - a hunt, while one of the plan's targets is still prey, still worth
          the seconds, and near enough not to cost the sweep its dots.
        - the SWEEP otherwise: the nearest-first tour of whatever dots are
          left. This is the leg that makes the twenty-second rampage a rampage
          rather than a stall (spec §5, as ruled from the visual check) —
          the clock wants a dot a second out of these ten too.

        There is no leg for the boundary. Dot 59 has no leg of its own
        either: it is an ordinary dot the sweep collects like any other (as
        ruled from the visual check), and when the sweep runs out the
        stance's own clause goes false and ENDGAME takes the tick back with
        its staged release — so the last dot is eaten while the ghosts are
        still blue, which is the user's own sentence.

        The RESERVATION LIFT is that same leg order (spec §6), and there is
        one lift left to give: the pellet, on the leg that is for it. The
        boundary's lift belongs to ENDGAME's scheduled release and to
        nothing else, so no rampage leg can spend the minute early.

        The WALK is re-derived here every fresh decision rather than replayed
        off the plan, exactly as ENDGAME re-derives `plan_tour`: the plan
        fixes the targets and their order, but the corridor a safety detour
        left the muncher standing in is this tick's fact. Nothing is admitted
        by it — the step is held to `blocked` by the caller.

        THE PELLET LEG IS GIVEN UP once the pellet can no longer be reached
        before the handoff's own mark, and only then. A rampage that opened
        in the last second is not an opening at all — §12's gate is
        one-directional (a minute may eat its pellet only inside `[T-20, T)`,
        never that it must) — so the muncher takes what is left of its
        timeline instead. The cutoff is deliberately that late: measured over
        35 constructed rampages, giving the pellet up EARLY (as soon as the
        pellet plus the walk on from it no longer fit before `hunt_until`)
        delivered exactly the same minutes and cost ten of the sixteen
        catches, because the pellet is also what UNSEALS the maze — a hunting
        ghost's projection is what stands in the last corridor in the first
        place, and the fright is the only thing that takes it off.

        None means the rampage has nothing to say — no route to the target
        at all — and the ladder plays the tick out with everything still
        reserved.
        """
        maze = state.maze
        # Distance to the nearest DOT STILL OWED, for every center, measured
        # once and read by the hunt admission: a quarry is only worth chasing
        # while the walk back to useful work is still affordable.
        #
        # This used to be the distance to `final_dot`, a single fixed
        # boundary. With the surplus there is no such tile until the very
        # end, and "how far am I from the dots" is what that measure was
        # always standing in for — it reduces to exactly the old quantity
        # once one dot is left, which is when it binds hardest.
        to_final = bfs_from(maze.mgraph, state.dots_remaining)
        target: Tile | None = None
        lift: frozenset[Tile] = frozenset()
        if state.pellet_alive and self._pellet_pays(
            state, pivot, now, deadline, reserved
        ):
            target, lift = maze.pellet, frozenset({maze.pellet})
        else:
            # THE HUNT OUTRANKS THE SWEEP (a USER DESIGN CHANGE, in the
            # user's words: "when muncher is in frenzy he should also
            # actively hunt ghosts, not just continue eating pellets"). A
            # quarry the plan still admits is walked to WHEREVER it is; the
            # sweep is what happens when there is no affordable hunt left.
            #
            # What used to sit here was a three-edge detour cap, and it is
            # what made the hunting passive: a frightened ghost further off
            # than that was not considered a quarry at all, so the muncher
            # never TRAVELLED to hunt — it swept dots and took a ghost only
            # if one wandered into reach. The cap is gone rather than
            # raised, and TWO affordability questions stand in its place,
            # both of which a chase must pass:
            #
            #   `hunt_affordable` — does the catch, plus the walk home,
            #       still fit before `hunt_until`? (The boundary's budget.)
            #   `_chase_pays`     — would the counter still be inside the
            #       band when the catch lands? (The clock's budget.)
            #
            # The first was always here and is NOT enough on its own: it
            # was measured alone, and the muncher hunted magnificently
            # while the dot counter stopped reading as seconds. A distance
            # cap is a weaker, blunter statement of the second question,
            # which is why the second question replaced it rather than
            # joining it.
            hunt = self._quarry(state, plan, pivot, now, to_final)
            if hunt is not None and self._chase_pays(
                state, pivot, hunt[0], hunt[1], now, reserved
            ):
                target = state.tile(hunt[0])
            else:
                target = self._sweep(state, pivot, reserved, threatened)
        if target is None:
            return None  # nothing left but the boundary: ENDGAME's tick
        if target == pivot:
            return None  # standing on it: this tick is the sim's to resolve
        keep = reserved - lift
        # THROUGH the dots, not past them (spec §5, as ruled): the rampage
        # owns twenty of the minute's sixty seconds and the clock wants a dot
        # out of each of them, so every leg is walked by `dotted_path` —
        # shortest first, most dots second. Nothing is spent on it: a route
        # that ate one more dot for one more edge would be spending the
        # boundary's own walking time.
        eating = state.dots_remaining - keep
        # Safety first and the whole maze only if safety sealed the target
        # off ENTIRELY — `_deliver`'s two-level reading, for its reasons: a
        # stance with no route wanders, where one walked up to the seal is
        # standing where the target is the moment the ghost moves on.
        route = dotted_path(
            _without(maze.mgraph, (keep | threatened) - {pivot}), pivot, target, eating
        )
        if route is None:
            route = dotted_path(
                _without(maze.mgraph, keep - {pivot}), pivot, target, eating
            )
        if route is None or len(route) < 2:
            return None
        return _Delivery(route[1], lift)

    def _chase_pays(
        self,
        state: MazeState,
        pivot: Tile,
        ghost: int,
        catch: Catch,
        now: float,
        reserved: set[Tile],
    ) -> bool:
        """Can the CLOCK afford this chase? (spec §6, as ruled.)

        `hunt_affordable` asks whether the catch fits before the boundary's
        own seconds. This asks the other question, the one the game exists
        to answer: the muncher owes about a dot a second, and a chase across
        the maze is walked over corridor it has usually already eaten, so a
        long one is paid for in dots that never arrive.

        The rule is the band, not a new number: project the counter to the
        instant the chase ENDS — pessimistically, crediting the detour with
        no dots at all — and refuse the chase if it would leave the count
        below the band's low edge. `_pace_target_at` is the pacing's own
        formula, so the gate and the schedule cannot disagree about what
        being behind means.

        A near quarry skips the question entirely (`_FREE_CHASE_EDGES`): its
        detour is about a second and the dots on the way are collected by
        `dotted_path`, which is the opportunistic hunting that always worked.
        """
        graph = _without(state.maze.mgraph, reserved - {pivot})
        reach = bfs_dist(graph, pivot) if pivot in graph else {}
        if reach.get(state.tile(ghost), math.inf) <= _FREE_CHASE_EDGES:
            return True
        ends_at = state.elapsed_in_level + max(0.0, catch.when - now)
        return state.dots_eaten >= _pace_target_at(ends_at) - _AHEAD_BAND

    def _sweep(
        self,
        state: MazeState,
        pivot: Tile,
        reserved: set[Tile],
        threatened: set[Tile],
        open_graph: dict[Tile, tuple[Tile, ...]] | None = None,
    ) -> Tile | None:
        """The next dot the rampage eats while it waits for its next leg.

        ENDGAME's own router (`plan_tour`), pointed at whatever ordinary
        dots are left: the rampage is the last twenty seconds of the pacing as
        much as it is the hour's ceremony, and those dots are what the clock
        is counting. Safety first, the whole maze if safety sealed the field
        off entirely — the two-level reading `_deliver` uses, for the same
        reason: a stance with no route wanders.

        None when nothing ordinary is left to eat, which is when the rampage
        has only its own two centers to spend.
        """
        graph = state.maze.mgraph
        dots = state.dots_remaining - reserved
        if not dots:
            return None
        # `open_graph` is the safety-filtered maze, passed in by any caller
        # that has already built it (ENDGAME has) and built here otherwise.
        if open_graph is None:
            open_graph = _without(graph, (reserved | threatened) - {pivot})
        tour = plan_tour(open_graph, pivot, dots)
        if len(tour) > 1:
            return tour[1]
        # The whole maze, and only now: the second level is not built unless
        # safety sealed the field off entirely.
        tour = plan_tour(_without(graph, reserved - {pivot}), pivot, dots)
        return tour[1] if len(tour) > 1 else None

    def _pellet_pays(
        self,
        state: MazeState,
        pivot: Tile,
        now: float,
        deadline: float,
        reserved: set[Tile],
    ) -> bool:
        """Can the pellet still be eaten before the handoff's own mark?

        Optimistic on purpose — the walk is priced on the maze the
        reservations leave, with no ghost in it — because this decides
        whether to GIVE UP on the rampage's opening, and pessimism here
        would give it up while it was still there for the taking.
        """
        pellet = state.maze.pellet
        graph = _without(state.maze.mgraph, reserved - {pellet})
        reach = bfs_dist(graph, pivot) if pivot in graph else {}
        return now + reach.get(pellet, math.inf) * EDGE_S <= deadline - HANDOFF_LEAD_S

    def _quarry(
        self,
        state: MazeState,
        plan: RampagePlan,
        pivot: Tile,
        now: float,
        to_final: dict[Tile, int],
    ) -> tuple[int, Catch] | None:
        """Which of the plan's hunts this tick belongs to, and its intercept.

        In the plan's order, and each one is dropped for one of two reasons
        only: the ghost is no longer prey (eaten, or the fright ran out under
        it), or the intercept has stopped paying — the catch plus the walk
        from it to the BOUNDARY would run past `hunt_until`, which is the
        delivery's own seconds. The check is the planner's, re-run against where the
        ghost has actually got to, so it is the same arithmetic that admitted
        the hunt rather than a second opinion about it.

        Never ADDS a target: the plan is latched, and a muncher that took up
        a hunt the ghosts never agreed to would be hunting one that is not
        running its escape route.
        """
        # The ghosts' own graph, and `escape_ahead` is their own rule: what
        # is priced here is the walk the quarry is ACTUALLY going to make
        # from where it now stands, which after a pellet leg of any length
        # is rarely the route's own beginning. Both graphs are per-MAZE
        # facts, memoized by the planner rather than rebuilt per decision.
        fleeing = fleeing_maze(state.maze)
        # ...and the muncher's own is `hunting_maze` — the same graph
        # `rampage_plan` admitted the hunt on, because a live check run on
        # the unrestricted maze would re-make the optimism it is here to
        # catch.
        hunting_graph = hunting_maze(state.maze)
        for ghost in plan.hunt:
            if state.mode(ghost) != FRIGHTENED:
                continue
            catch = plan_catch(
                hunting_graph,
                pivot,
                escape_ahead(fleeing, plan.escape_routes[ghost], state.tile(ghost)),
                muncher_at=now,
                ghost_at=now,
            )
            if catch is None:
                continue
            if not hunt_affordable(catch, to_final, plan.hunt_until):
                continue
            # The CATCH goes back with the ghost: `_chase_pays` prices the
            # detour against the dot schedule and needs the instant this
            # intercept lands, which is exactly what was just computed.
            return ghost, catch
        return None

    def _rank(
        self,
        state: MazeState,
        pivot: Tile,
        candidates: list[Tile],
        open_graph: dict[Tile, tuple[Tile, ...]],
        reserved: set[Tile],
        *,
        chasing: bool,
        back: Tile | None,
    ) -> Tile:
        """The one comparison both PACE modes and PARK are made of.

        A continuation is scored by the walk left to the nearest dot it may
        actually eat, measured from the center it ENDS on: chaining takes
        the smallest, loitering the largest (which is the same thing as
        drifting down cleared corridor, without needing a second notion of
        "cleared").

        CHAINING MEASURES ON `open_graph` — the maze this tick's filters
        leave walkable — and only breaks ties on the whole maze. Measuring
        the whole maze alone was a real defect, not a nicety: the muncher
        would price a dot two edges away through a corridor a ghost had
        sealed, walk in, be refused at the seal, and come straight back out
        to the same verdict. That loop ran for whole half-minutes and is
        where most of the back half of a minute went. With the walkable
        maze first, a sealed corridor prices at infinity and the chase goes
        where the dots can actually be eaten; the whole-maze tie-break is
        what still points somewhere sensible when EVERY dot is sealed off,
        so the muncher waits near the seal rather than wandering.

        Loitering keeps the whole maze, because "far from the dots" is a
        fact about the maze rather than about where a ghost stands this
        tick, and a loiterer that preferred sealed-off corridors would
        spend the minute hugging the ghosts.

        `back` — present only while the muncher is behind and chasing — is
        the turn it came from, and it is ranked LAST among equals: a
        reversal has to be strictly the better walk to be worth the look of
        it. Ties otherwise go by `Direction` order, so a replay walks the
        same corridor.

        `reserved` is PASSED IN rather than read here, and that is the whole
        point of the parameter: it is the second of the reservation filter's
        two readings — the first being the `blocked` set `_plan` builds the
        candidates from — and ENDGAME's release lifts the boundary out of
        both at once. Reading `_reserved(state)` here instead would give a
        muncher that is allowed over the boundary and never aims at it.
        """
        graph = state.maze.mgraph
        dots = state.dots_remaining - reserved
        # TWO searches, not two per candidate. "How far is this candidate
        # from the nearest dot" is symmetric on an undirected graph, so one
        # search seeded with the whole DOT SET answers for every candidate
        # at once — the same integer distances, so every tie-break below is
        # untouched. It used to run one search per candidate per graph, up
        # to eight a decision.
        from_dots = bfs_from(graph, dots)
        from_dots_open = bfs_from(open_graph, dots) if chasing else {}

        def score(candidate: Tile) -> tuple[float, float, bool, int]:
            whole = from_dots.get(candidate, math.inf)
            if chasing:
                first, second = from_dots_open.get(candidate, math.inf), whole
            else:
                first, second = -whole, 0.0
            return (
                first,
                second,
                candidate == back,
                heading_to(pivot, candidate),
            )

        return min(candidates, key=score)


# --- the ghosts (spec §6) ------------------------------------------------

CHASER = "chaser"
AMBUSHER = "ambusher"
PATROLLER = "patroller"

# The stances. Frightened is a sim MODE rather than a schedule window, but
# it is the same machine's third state: it decides the target the same way
# the other two do, and it is one of the flips that earns a reversal.
SCATTER = "scatter"
CHASE = "chase"
FRIGHTENED = "frightened"

# Spec §6's schedule, in seconds of `elapsed_in_level`: scatter for the
# first seven of every twenty, chase for the other thirteen.
SCATTER_S = 7.0
CYCLE_S = 20.0

# The four screen quarters' corners, indexed NW, NE, SW, SE — the order
# spec §6 breaks the patroller's quadrant ties by.
_QUADRANT_CORNERS: tuple[Tile, ...] = ((1, 1), (14, 1), (1, 12), (14, 12))
# Each personality's own corner: three of the four, so the three of them
# scatter to three different parts of the maze.
_SCATTER_CORNER: dict[str, Tile] = {
    CHASER: _QUADRANT_CORNERS[0],
    AMBUSHER: _QUADRANT_CORNERS[1],
    PATROLLER: _QUADRANT_CORNERS[2],
}
# How far ahead of the muncher the ambusher aims.
_AMBUSH_RAY = 4
# The "ahead" clause's neighbourhood: junctions this far off the muncher,
# scored by the dots this far off THEM.
_JUNCTION_RADIUS = 4
_JUNCTION_DEGREE = 3
# The guard's reach: no hunting ghost enters a tile this close to anything
# the muncher could reach in the coming tick. One edge is what makes the
# refusal cover the muncher's own next center as well as the one after it.
_GUARD_RADIUS = 1


def _stance_at(elapsed: float) -> str:
    """Spec §6's schedule, read off `elapsed_in_level` alone.

    A schedule and not a timer: every controller in the scene derives the
    same stance from the same tick's state, so the three ghosts flip
    together without a channel between them, and a reconstructed
    mid-minute start opens in the stance that minute is actually in.
    """
    return SCATTER if elapsed % CYCLE_S < SCATTER_S else CHASE


def _epoch_at(elapsed: float) -> int:
    """Which scatter-or-chase window this instant falls in, counted from
    the level's start — the key the patroller's waypoint is latched on."""
    cycle, phase = divmod(elapsed, CYCLE_S)
    return int(cycle) * 2 + (0 if phase < SCATTER_S else 1)


def _flips(previous: str | None, current: str) -> bool:
    """Is this tick a MODE FLIP — the one thing that earns a reversal?

    Spec §6 names two: the scatter/chase edge and the ONSET of fright.
    Coming out of fright is deliberately not one of them — a ghost that
    turned round the moment its timer ran out would spend the tick after
    every rampage walking back into the muncher it just fled.

    The first stance a controller ever sees is not a flip either: there is
    nothing behind a ghost that has not moved yet.
    """
    if previous is None or previous == current:
        return False
    return current == FRIGHTENED or previous != FRIGHTENED


def _elastic(directive: Directive | None, now: float) -> bool:
    """Is the DIRECTIVE elasticity in force this tick?

    Spec §6 calls it directive elasticity, and that is the whole gate: it is
    the director's schedule being defended, so it applies only where there
    IS a schedule to defend — a directive, unparked, asking for the outcome
    this game can cause. Everywhere else the ghosts run the plain
    scatter/chase cycle, which is what keeps pressure alive through a
    stand-down, through a session with no director at all, and through an
    outcome the muncher is ignoring anyway.

    The park test is the stance table's, read the same way (spec §6 reads
    the deadline ALONE for the park), so a parked session cannot be one
    thing to the muncher and another to the ghosts.
    """
    return (
        directive is not None
        and directive.outcome == OUTCOME_MAZE_CLEAR
        and directive.deadline - now <= PARK_THRESHOLD_S
    )


def _nearest_corridor(graph: dict[Tile, tuple[Tile, ...]], corner: Tile) -> Tile:
    """`corner` itself when it is corridor, else the nearest tile that is.

    §4 forbids any placement in ring 1, so every corner named here is
    corridor in every layout it ships — but a target that is not a node of
    the graph would make every distance infinite and the ghost's choice
    arbitrary, which is too sharp an edge to leave to a generator
    invariant. Manhattan distance then tile order, so the fallback is
    deterministic too.
    """
    if corner in graph:
        return corner
    return min(
        graph,
        key=lambda tile: (
            abs(tile[0] - corner[0]) + abs(tile[1] - corner[1]),
            tile,
        ),
    )


def _quadrant(tile: Tile) -> int:
    """NW=0, NE=1, SW=2, SE=3 — the screen quarters, in tie-break order."""
    return (0 if tile[0] < TILE_COLS // 2 else 1) + (
        0 if tile[1] < TILE_ROWS // 2 else 2
    )


def _ambush_tile(state: MazeState) -> Tile:
    """The ambusher's target: the last corridor tile before a wall on a ray
    of at most four tiles along the muncher's HEADING.

    Read in the muncher's own graph, so the ray never points into the pen,
    and through `_neighbor_toward`, so a ray down the tunnel row comes out
    of the far mouth rather than stopping at the seam. A muncher facing a
    wall ambushes its own center, which is the chaser's target — the two
    personalities converge exactly where the maze leaves no room to differ.
    """
    graph = state.maze.mgraph
    tile, heading = state.tile(0), state.heading(0)
    for _ in range(_AMBUSH_RAY):
        ahead = _neighbor(tile, heading, graph)
        if ahead is None:
            break
        tile = ahead
    return tile


def _gating_junction(state: MazeState) -> Tile | None:
    """The junction the hunters take when the muncher is AHEAD of the clock.

    Spec §6's taut side, and the director's own words for it: "ghosts cut
    off the route to remaining dots". The candidates are the junctions
    (degree 3 or more) within four edges of the muncher — the fork it is
    about to spend — and the one taken is the one with the most remaining
    dots within four edges of ITSELF, which is the dots it gates. Ties go
    by tile order, and they are common: a radius-4 ball holds several forks
    with the same count.

    None when the ball holds no junction at all — a corridor stretch with
    no fork in it, where there is nothing to cut off and the ordinary chase
    target stands.
    """
    graph = state.maze.mgraph
    dots = state.dots_remaining
    candidates = [
        tile
        for tile, edges in bfs_dist(graph, state.tile(0)).items()
        if edges <= _JUNCTION_RADIUS and len(graph[tile]) >= _JUNCTION_DEGREE
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda tile: (
            -len(_within(graph, {tile}, _JUNCTION_RADIUS) & dots),
            tile,
        ),
    )


def _danger(state: MazeState, could: frozenset[tuple[Tile, Tile]]) -> set[Tile]:
    """Every tile the spacing guard refuses to enter.

    `could` is `muncher_could_take(state)` — by its own consumer contract a
    COMPLETE set of the directed edges the muncher may be walking this
    tick, a superset and never a subset. This widens its far ends by one
    edge and adds the muncher's own center: a ghost that stays out of THIS
    cannot be on the muncher's tile at the end of the tick, and cannot be
    standing where the muncher's next decision would have to walk around
    it either. The second half is the point — a ghost parked one edge off
    the tile the muncher is about to want is a ghost camping on the
    delivery, which is a missed minute rather than a catch, and a guard
    that only refused the catch would leave it there.

    Measured on the GHOST graph, which is the one the ghosts walk and is a
    supergraph of the muncher's: distances through the pen can only be
    shorter, and a wider ball can only make a ghost hold.
    """
    return _within(
        state.maze.ggraph, {far for _, far in could}, _GUARD_RADIUS
    ) | {state.tile(0)}


class GhostController:
    """One ghost — the platform `Controller` protocol.

    Spec §6's ghosts are one machine three times over: the stance and the
    guard are identical for all three, and `personality` chooses nothing
    but the target function. `index` is the entity this drives (1 chaser,
    2 ambusher, 3 patroller in the sim's fixed order).
    """

    def __init__(self, index: int, personality: str, rng: random.Random) -> None:
        if personality not in _SCATTER_CORNER:
            raise ValueError(f"unknown ghost personality: {personality!r}")
        self._index = index
        self._personality = personality
        # Unspent, and deliberately: every tie-break here is tile or
        # `Direction` order, so two readers of the same state agree without
        # a draw — the rampage's escape routes included, which is what lets
        # four controllers latch one plan. Held only because the scene wires
        # one rng per controller (the replay contract's draw order).
        self._rng = rng
        self._stance: str | None = None
        self._waypoint_latch: tuple[int, Tile] | None = None
        self._rampage: tuple[int, RampagePlan] | None = None

    def decide(
        self,
        state: MazeState,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> MazeInput:
        """One turn (or a hold) for the coming tick.

        `directive` and `now` are read for ONE thing: whether the directive
        elasticity applies at all (`_elastic`). Its magnitude is public
        state — `dots_eaten` against `_pace_target` — so no channel between
        the four controllers is ever needed, and a stand-down or a
        director-less session simply runs the plain scatter/chase cycle
        instead of guessing at a schedule that does not exist. `dt` is not
        read: every decision here is a fact about the maze at this instant.

        Two things are latched across ticks: the patroller's waypoint, and
        the rampage plan — which is latched FIRST, before the mode check
        below, because spec §6's live latch is a fact about the TICK. A
        ghost on its way home as eyes still has to take the same plan the
        other three took, or a controller that came back to the field
        mid-rampage would be reading a different one.

        Otherwise nothing is. A ghost is mid-edge almost always (its edge is
        4/9 s, never a whole number of ticks), and the guard has to be
        re-examined every one of them: the muncher moves under it, and the
        answer that matters is the one held at the instant the sim spends
        the latch.
        """
        self._rampage = _latch_rampage(self._rampage, state, directive, now)
        stance = _stance_at(state.elapsed_in_level)
        if state.mode(self._index) == FRIGHTENED:
            stance = FRIGHTENED
        flipped = _flips(self._stance, stance)
        self._stance = stance
        if state.phase != "play":
            # The muncher's seam, for the same reason and with the same
            # split: the stance bookkeeping above must not skip a beat, and
            # everything below it is routing the sim will discard. The
            # PATROLLER's waypoint goes with the latch — it is keyed on the
            # scatter/chase epoch, which the clear resets, so one latched
            # during the beat is a quadrant chosen from a maze with no dots
            # in it, and it would otherwise be spent on the next one.
            self._waypoint_latch = None
            return MazeInput()
        if state.mode(self._index) not in ("normal", FRIGHTENED):
            # Eyes and a respawning ghost are the SIM's to drive (spec §5),
            # and it ignores whatever is sent here. Saying nothing is the
            # honest way to say that.
            return MazeInput()
        graph = state.maze.ggraph
        pivot, back = _pivot(state, self._index, graph)
        legal = self._steps(state.maze, pivot)
        # The way back is read on the UNDIRECTED graph, because it is where
        # the ghost physically came from — and a ghost filing out of the pen
        # came from a door tile it may not re-enter. The sim would apply
        # that rule to a latched turn and quietly carry on, but a MID-EDGE
        # reversal it applies geometrically and unchecked, which would put
        # the ghost back through the one-way door. So the reversal is held
        # to the legal steps like any other.
        if back is not None and back not in legal:
            back = None
        candidates = [neighbor for neighbor in legal if neighbor != back]
        if stance == FRIGHTENED:
            escape = self._escape(state, pivot, legal)
            if escape is not None:
                return MazeInput(turn=heading_to(pivot, escape))
            return self._flee(state, pivot, back, candidates, flipped)
        could = muncher_could_take(state)
        danger = _danger(state, could)

        def safe(step: Tile) -> bool:
            """The guard, in one line: not into the muncher's shadow, and
            never down an edge it might be walking the other way.

            The second clause is spec §6's, and it is the sim's OTHER
            contact rule — two entities that swap ends of one edge pass
            through each other and are caught out for it, tunnel seam and
            all. At the radius the first clause is drawn to, the ball has
            already eaten it: `(step, pivot)` being an edge the muncher
            could walk makes `step` either its own center or one edge off
            one, and both are in `danger`. Written out anyway, because a
            reader checking the guard against the spec should find both
            clauses, and because the two are independent rules that happen
            to overlap rather than one rule said twice.
            """
            return step not in danger and (step, pivot) not in could

        retreat = back is not None and safe(back)
        if retreat and (flipped or pivot in danger):
            # The two reasons a ghost may turn round. The flip is the
            # genre's; the second is the guard OUTRANKING the no-reversal
            # rule — the center ahead has become the muncher's while this
            # edge was being walked, and a reversal is the only thing that
            # gets out of it, because a mid-segment turn is applied where
            # the ghost STANDS and never reaches that center at all.
            assert back is not None
            return MazeInput(turn=heading_to(pivot, back))
        survivors = [step for step in candidates if safe(step)]
        if survivors:
            reach = ghost_reach(
                state.maze, self._target(state, stance, directive, now)
            )
            chosen = min(
                survivors,
                key=lambda step: (
                    reach.get(step, math.inf),
                    heading_to(pivot, step),
                ),
            )
            return MazeInput(turn=heading_to(pivot, chosen))
        if retreat:
            assert back is not None
            return MazeInput(turn=heading_to(pivot, back))
        return MazeInput(hold=True)

    def _walkable(self, maze: Maze) -> dict[Tile, tuple[Tile, ...]]:
        """The maze this ghost may actually walk — the sim's own one-way
        door rule, which is a fact about the LAYOUT and derived once per
        maze, not once per tick.

        Routing on the undirected graph and letting the sim refuse the
        illegal step would not do: a refused latch falls back to the
        heading, and a ghost beside the pen whose target lies beyond it
        would stall on its center for as long as that stayed true.

        Deferred to `planner.fleeing_maze`, which memoizes it per maze for
        the pure planning path as well: one derivation, four controllers and
        the rampage plan sharing it.
        """
        return fleeing_maze(maze)

    def _steps(self, maze: Maze, pivot: Tile) -> tuple[Tile, ...]:
        """The graph edges this ghost may walk out of `pivot`."""
        return self._walkable(maze)[pivot]

    def _escape(
        self, state: MazeState, pivot: Tile, legal: tuple[Tile, ...]
    ) -> Tile | None:
        """This ghost's step along the rampage plan's escape route, or None
        when it has none to walk — which is every ghost the plan does not
        hunt, every tick outside a rampage, and a target that has already
        reached the pen door the route ends on.

        The route is followed while the ghost is ON it and walked back TO
        when a mid-edge reversal or a filed-out spawn has left it elsewhere,
        because what the plan actually promises the muncher is the pen side:
        the flight is a destination, not a script, and a ghost that gave up
        on being lost would be a ghost the hunt cannot find.

        Held to the legal steps like every other turn (Task 9's door rule):
        the route is built on the one-way graph, so this can only bite on a
        route the plan built for a different tick, and a ghost that reversed
        through the pen door would be the sim's rule broken geometrically.
        """
        latched = self._rampage
        if latched is None:
            return None
        route = latched[1].escape_routes.get(self._index)
        if route is None or pivot == route[-1]:
            return None
        left = escape_ahead(self._walkable(state.maze), route, pivot)
        if len(left) < 2:
            return None
        return left[1] if left[1] in legal else None

    def _flee(
        self,
        state: MazeState,
        pivot: Tile,
        back: Tile | None,
        candidates: list[Tile],
        flipped: bool,
    ) -> MazeInput:
        """Frightened: put as much maze as possible between the two.

        The spacing guard does NOT run here, and that is the whole point of
        the branch: a frightened ghost is prey, the muncher's own safety
        filter has already stopped counting it as a threat, and a guard
        that kept it two edges clear would make the rampage's hunt
        impossible to land.

        This is the branch for a ghost the rampage plan does NOT hunt (spec
        §6: "non-target ghosts flee normally") and for a hunted one that has
        run its escape route out — `_escape` above owns the rest, and a
        rampage that scripted the whole board would have no game left in it.
        """
        if flipped and back is not None:
            return MazeInput(turn=heading_to(pivot, back))
        if not candidates:
            if back is None:
                return MazeInput(hold=True)
            return MazeInput(turn=heading_to(pivot, back))
        reach = ghost_reach(state.maze, state.tile(0))
        chosen = min(
            candidates,
            key=lambda step: (
                -reach.get(step, math.inf),
                heading_to(pivot, step),
            ),
        )
        return MazeInput(turn=heading_to(pivot, chosen))

    def _target(
        self,
        state: MazeState,
        stance: str,
        directive: Directive | None,
        now: float,
    ) -> Tile:
        """Where this ghost is aiming — the whole of its personality.

        The elasticity is GATED on the directive (`_elastic`) and then
        comes FIRST, because spec §6's two schedule clauses override the
        mode rather than colouring it. The behind clause says so in as many
        words ("regardless of mode"), and the ahead clause is read the same
        way: pressure that went quiet for the seven scatter seconds of every
        twenty would be pressure the director cannot lean on, and the two
        clauses are the same mechanism pointing opposite ways.

        Its MAGNITUDE is read from public state — `dots_eaten` against
        `_pace_target`, the same capped one-a-second target PACE paces to,
        so an over-running minute (where `dots_eaten` saturates at 59 and
        the clock does not) reads as neither behind nor ahead and the plain
        cycle resumes. Only the formula is shared: the muncher's own
        predicates differ from these — its "behind" carries no band and its
        chase/loiter flip is hysteretic — and that is as it should be, since
        one side is deciding where to walk and the other how hard to press.
        """
        graph = state.maze.ggraph
        corner = _nearest_corridor(graph, _SCATTER_CORNER[self._personality])
        if _elastic(directive, now):
            eaten, wanted = state.dots_eaten, _pace_target(state)
            if eaten < wanted - _AHEAD_BAND:
                # Behind: the pressure comes off, all go home.
                #
                # AIMING AT VACANCY INSTEAD was built and measured under the
                # same ruling as the elastic speed, on the theory that a
                # corner says nothing about where the dots are and can sit
                # at the end of the corridor the muncher still has to walk.
                # It is NOT kept: over a full §12 corpus it cost deliveries
                # rather than buying them.
                #
                #   arm                       delivered  ghosts  2-3 catches
                #   elastic speed alone           48/432     581         216
                #   + vacate, whole board         45/432     611         234
                #   + vacate, per quarter         42/432     611         236
                #
                # It does buy the hunting back that the speed lever costs,
                # which is a real trade and one the user may want — but this
                # round's question was how to FINISH ON TIME, and on that
                # question it loses. Recorded here rather than left behind a
                # flag: re-deriving it means re-running the corpus, and the
                # numbers above are what it would find.
                #
                # (Whole-board vacancy also has a defect the corpus does not
                # show: "farthest from the dots" usually has a unique
                # maximum, so all three ghosts pick the SAME tile and travel
                # as one blob. Per-quarter was the fix, and it delivers
                # worse still.)
                return corner
            if eaten > wanted + _AHEAD_BAND and self._personality != PATROLLER:
                junction = _gating_junction(state)
                if junction is not None:
                    return junction  # ahead: the hunters stand on the dots
        if stance == SCATTER:
            return corner
        if self._personality == CHASER:
            return state.tile(0)
        if self._personality == AMBUSHER:
            return _ambush_tile(state)
        return self._waypoint(
            state.maze, state.dots_remaining, _epoch_at(state.elapsed_in_level)
        )

    def _waypoint(self, maze: Maze, dots: frozenset[Tile], epoch: int) -> Tile:
        """The patroller's chase target, LATCHED for the epoch that drew it.

        The corner of the quadrant richest in remaining dots, ties by
        quadrant index — and the latch is the load-bearing half. The count
        shifts every time the muncher eats, so a waypoint re-derived every
        tick would flip between two corners several times a second and the
        patroller would walk nowhere at all. One draw per scatter-or-chase
        window instead: it commits to a quarter of the maze for as long as
        that window lasts, and asks again on the next.
        """
        latched = self._waypoint_latch
        if latched is not None and latched[0] == epoch:
            return latched[1]
        counts = [0, 0, 0, 0]
        for dot in dots:
            counts[_quadrant(dot)] += 1
        quadrant = min(range(4), key=lambda index: (-counts[index], index))
        waypoint = _nearest_corridor(maze.ggraph, _QUADRANT_CORNERS[quadrant])
        self._waypoint_latch = (epoch, waypoint)
        return waypoint
