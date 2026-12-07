"""Platform contracts, generic over game-defined input/state/event types.

The integrity rule is a design rule, and these Protocols carry only the
part of it that is mechanically checkable: they expose no mutation surface
beyond tick(), they make Directive reach controllers and nothing else, and
they type the wiring so a mismatched sim/controller/renderer trio fails the
strict mypy gate. What they cannot do is forbid a concrete sim from adding
extra mutators of its own — structural typing only requires that the listed
members exist. That half is held by review and by each sim's own tests (see
architecture.md, "Integrity rule").
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar

from arcade_clock.display.framebuffer import Canvas

if TYPE_CHECKING:
    from arcade_clock.games.scene import GameScene

StateT_co = TypeVar("StateT_co", covariant=True)
StateT_contra = TypeVar("StateT_contra", contravariant=True)
InputT_co = TypeVar("InputT_co", covariant=True)
InputT_contra = TypeVar("InputT_contra", contravariant=True)
EventT_co = TypeVar("EventT_co", covariant=True)

StateT = TypeVar("StateT")
InputT = TypeVar("InputT")
EventT = TypeVar("EventT")

Reachability = Literal["reachable", "unreachable", "unknown"]

# The platform's landing window: an outcome counts as delivered when it lands
# in [deadline, deadline + LANDING_WINDOW_S]. Late is a miss the director can
# recover from with a fallback swap; early is a lie about the time, so the
# window is one-sided. Games plan against this same constant — it is part of
# the timing contract, not a planner detail, so it lives here beside Directive.
LANDING_WINDOW_S = 0.100

# Float dust around the window's edges — the second half of the timing
# contract, and it lives here for the same reason the window does: the game
# plans landings against it and the director judges them against it, so a
# private copy on either side would be a silent disagreement about what "in
# the window" means.
#
# Deadlines and frame timestamps are both sums of 1/30, which is not
# representable, so a landing mathematically ON an edge computes a few ulps off
# it (measured: 6.2e-15 s). Where a comparison DECIDES AN ACTION whose early
# edge is a promise — the planner choosing to concede a rally — the dust is
# refused, because acting spends the rally and there is no way back. Where a
# comparison JUDGES SOMETHING THAT ALREADY HAPPENED or asks whether an outcome
# is still possible, the dust is absorbed on both edges.
#
# This does not soften "never early". Early is observable only on the frame
# grid: the score becomes visible at the frame that simulates it, frames are
# 33 ms apart, and this epsilon is seven orders of magnitude below one. A
# landing one frame early is as forbidden as ever; a landing 6 femtoseconds
# "early" is the deadline's own frame, and calling it early would swap the
# session over an arithmetic artifact.
#
# The value is absolute while a monotonic timestamp's ulp grows with uptime:
# past ~52 days (t ≈ 4.5e6 s) the ulp exceeds 1e-9 and the epsilon silently
# stops absorbing anything. That degradation is safe — the comparisons revert
# to their strict pre-epsilon form (an occasional spurious fallback arm), never
# to a wider early tolerance — but the absorption itself is only guaranteed at
# short uptimes.
EDGE_EPSILON = 1e-9


def in_landing_window(t: float, deadline: float) -> bool:
    """The JUDGING form of "in the window": dust absorbed at both edges.

    This is the comparison for anything that judges what already happened or
    asks whether an outcome can still land — the director accepting a
    delivery, `assess` reporting reachability, the sweep grading a landing.
    The policy above is the predicate, not just the numbers, so the one
    implementation lives here: a private copy on either side of the contract
    is a silent disagreement about what "in the window" means. Comparisons
    that DECIDE AN ACTION keep their hard early edge and stay game-side
    (see the planner's `_in_window`)."""
    return deadline - EDGE_EPSILON <= t <= deadline + LANDING_WINDOW_S + EDGE_EPSILON


def past_landing_window(t: float, deadline: float) -> bool:
    """Is `t` beyond the window's late edge — the "missed it" test, sharing
    the same dust tolerance so a landing planned as barely-in-window can
    never be judged as missed by an ulp."""
    return t > deadline + LANDING_WINDOW_S + EDGE_EPSILON


@dataclass(frozen=True)
class Directive:
    """An intent from the director: cause `outcome` by `deadline`.

    `deadline` is an absolute instant on the loop's monotonic clock; civil
    time never appears below the director. `id` lets controllers detect
    superseded intents and drop staged commitments.

    A deadline far beyond the game's commit horizon is the director's
    "stand down": the armed director parks a doomed minute by reissuing the
    directive an hour out (director/core.py `_PARK_S`), and controllers must
    read a distant deadline as "play on, nothing staged" — never chase it.
    The park is a far deadline rather than None because a controller with NO
    directive plays its natural game, engineered flubs included, and those
    flubs are real scoring events; a parked session must hold missless.
    """

    id: int
    outcome: str
    deadline: float


class Simulation(Protocol[StateT_co, InputT_contra, EventT_co]):
    """A game's rules: inputs in, state change and events out.

    tick() is the only mutator. Everything the game does happens because a
    tick consumed an input; there is no side channel for nudging the world.
    """

    @property
    def state(self) -> StateT_co:
        """A read-only view of the world: properties, no setters.

        Allocated once and returned every time, so callers may hold it
        across ticks. Renderers, controllers and observers all read through
        it and none of them can write through it.
        """
        ...

    def tick(
        self, inputs: Sequence[InputT_contra], dt: float
    ) -> tuple[EventT_co, ...]:
        """Advance the world by `dt` seconds and return this tick's events.

        `inputs` holds exactly one entry per controller, in controller
        order — the order the scene was constructed with, so index 0 is the
        first controller, index 1 the second, and so on.

        Raises ValueError on illegal inputs — a wrong count, or a value
        outside what the game defines. Bad input is a wiring bug, so it is
        loud rather than silently clamped.
        """
        ...


class Controller(Protocol[StateT_contra, InputT_co]):
    """Decides one player's input for the coming tick."""

    def decide(
        self,
        state: StateT_contra,
        directive: Directive | None,
        now: float,
        dt: float,
    ) -> InputT_co:
        """Return this controller's input for the tick about to run.

        `state` is the sim's read-only view; `directive` is the director's
        current intent, or None when it has none — controllers are its only
        consumers. `now` is the loop's monotonic clock, sampled once per
        update so every controller in a scene sees the same instant, and
        `dt` is the seconds of simulated time the coming tick will advance.
        """
        ...


class Renderer(Protocol[StateT_contra]):
    """Draws a state onto a canvas. Reads only; never advances the game."""

    def draw(self, state: StateT_contra, canvas: Canvas) -> None:
        """Paint `state` onto `canvas`. No mutation, no clock, no events."""
        ...


class Choreographer(Protocol[StateT, InputT, EventT]):
    """A game's clock encoding: how wall time becomes sessions and outcomes.

    Invariant type variables — state and events flow both in and out.
    Implementations own their rendering resources (fonts, sprites); the
    platform contract stays resource-free.
    """

    def new_session(
        self, civil: datetime, seed: int
    ) -> GameScene[StateT, InputT, EventT]:
        """A fresh session whose initial state displays `civil`'s time.

        The (civil, seed) pair fully determines the session — this is the
        replay entry point for logged swaps. No clock parameter, and that is
        the contract: the runtime drives the scene with `now=` on every
        update (spec §1's one authoritative timestamp), so a session built
        here never reads time on its own."""
        ...

    def outcome_for(self, boundary_civil: datetime) -> str:
        """The outcome string the boundary at `boundary_civil` requires."""
        ...

    def outcome_of(self, event: EventT) -> str | None:
        """Classify an event: None = irrelevant to the clock encoding;
        otherwise the outcome string this event realizes."""
        ...

    def decode(self, state: StateT) -> tuple[int, int]:
        """The (hour, minute) this state displays. The director compares it
        against its expected decode every tick."""
        ...

    def assess(
        self, state: StateT, outcome: str, deadline: float, now: float
    ) -> Reachability:
        """Can `outcome` still land in the window? "unknown" is a valid
        answer for games without a planner; the director treats it as
        reachable and relies on the missed-window fallback.

        `now` is THE INSTANT `state` CORRESPONDS TO — the timestamp of the
        frame at which this state is the starting world, not whatever the
        caller last sampled. Implementations may assume it and plan forward
        from it; making it true is the caller's job (the director adds the
        tick's `dt` to its sample, because it asks after the scene has
        advanced). Handing over a state and a `now` that disagree by one
        frame biases every prediction by one frame, in the direction that
        reports still-deliverable outcomes as unreachable."""
        ...
