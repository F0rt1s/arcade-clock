"""The director: one pending boundary, three verdicts, zero physics.

Outputs are signals, not actions: ClockSession executes swaps. ArmFallback
means "delivery will not happen; keep rendering the still-correct old
minute"; SwapNow means "replace the session this tick, before render".
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Generic, Literal

from arcade_clock.clock import ClockSample, WallClock, civil_of, next_minute_boundary
from arcade_clock.games.contract import (
    EDGE_EPSILON,
    LANDING_WINDOW_S,
    Choreographer,
    Directive,
    EventT,
    InputT,
    StateT,
    in_landing_window,
    past_landing_window,
)

log = logging.getLogger("clock.director")

_REISSUE_DRIFT_S = 1 / 30
# Armed: park controllers in HOLD far beyond the window — the Directive
# contract's "stand down" clause, which is why games may rely on it.
_PARK_S = 3600.0

# The edge policy is the contract's, not the director's: `in_landing_window`
# accepts deliveries and `past_landing_window` declares the window missed,
# both absorbing float dust (contract.EDGE_EPSILON — see its comment for why
# this can never accept a delivery a frame early). The director only ever
# JUDGES what already happened — the score is on screen when it looks — so
# refusing the dust here would not prevent anything, it would only trade a
# delivered minute for a wrong_event swap. The acting-side comparisons with
# the hard early edge live in the game's planner.


# Every reason a session can be replaced. Closed on purpose: the cabinet
# maps each one to a ceremony tier, and `get_args` makes that map's
# exhaustiveness a test rather than a habit.
SwapCause = Literal[
    "startup",
    "clock_corrected",
    "fallback",
    "missed_window",
    "hour_boundary",
    "wrong_event",
    "decode_mismatch",
]


@dataclass(frozen=True)
class SwapNow:
    cause: SwapCause


@dataclass(frozen=True)
class ArmFallback:
    reason: str


@dataclass(frozen=True)
class BoundaryNotice:
    """A minute genuinely delivered mid-hour, emitted only after the
    post-event decode validation passed (spec §3): never alongside a
    decode_mismatch or wrong_event verdict from the same tick."""

    sample: ClockSample
    boundary_civil: datetime


@dataclass(frozen=True)
class SwapNotice:
    """A session replacement, emitted by ClockSession post-commit: the new
    scene is installed and the director re-anchored before this fires.

    `old_decode`/`new_decode` mirror the session_swap log record and are
    pinned by tests. The decode pair is here for log-stream consumers and for
    content that wants to say what the swap replaced (M6+), not for anything
    the runtime does now.

    `boundary_civil` is the boundary the REPLACED session was serving — the
    minute it delivered, or failed to — and it is None only for `startup`,
    where there was no session and so no boundary. The Cabinet needs it
    because the same cause means different things at different boundaries: a
    minute that misses is dressed quietly, an HOUR that misses is still the
    clock's biggest beat and is dressed as one (spec §4, as ruled).
    """

    cause: SwapCause
    sample: ClockSample
    old_decode: tuple[int, int] | None
    new_decode: tuple[int, int]
    boundary_civil: datetime | None


RuntimeNotice = BoundaryNotice | SwapNotice
NoticeSink = Callable[[RuntimeNotice], None]


class Director(Generic[StateT, InputT, EventT]):
    def __init__(
        self,
        clock: WallClock,
        choreographer: Choreographer[StateT, InputT, EventT],
        *,
        on_notice: NoticeSink | None = None,
    ) -> None:
        self._clock = clock
        self._chor = choreographer
        self._on_notice = on_notice
        self._started = False
        self._armed = False
        self._boundary = 0.0
        self._boundary_civil = civil_of(0)
        self._directive: Directive | None = None
        self._expected: tuple[int, int] | None = None
        self._next_id = 1

    @property
    def directive(self) -> Directive | None:
        return self._directive

    @property
    def boundary_civil(self) -> datetime | None:
        """The boundary the CURRENT session is serving, or None before one.

        Read by `ClockSession` at swap time — BEFORE `on_session` re-anchors
        it — so a notice can say which boundary it is about. `None` while
        unstarted rather than the epoch's own midnight, which would read as
        an hour boundary to anyone who asked.
        """
        return self._boundary_civil if self._started else None

    def preflight(self, sample: ClockSample) -> SwapNow | None:
        if not self._started:
            return SwapNow("startup")
        if sample.correction_s is not None:
            # Spec §8's own record, distinct from the session_swap it causes:
            # the swap says the display was replaced, this says absolute time
            # moved under us and by how much. Only the clock can know the
            # delta, and only this tick still has it.
            log.warning("clock_corrected", extra={"delta_s": sample.correction_s})
            return SwapNow("clock_corrected")
        if self._armed:
            if sample.epoch >= self._boundary:
                return SwapNow("fallback")
            return None
        if self._directive is not None:
            deadline = self._clock.deadline_for(self._boundary, sample)
            if past_landing_window(sample.monotonic, deadline):
                return SwapNow("missed_window")
            if abs(deadline - self._directive.deadline) > _REISSUE_DRIFT_S:
                self._issue(deadline)  # slew moved the boundary: replan
        return None

    def on_session(self, sample: ClockSample, state: StateT) -> None:
        """Called by ClockSession after every swap, with the new session."""
        self._started = True
        self._armed = False
        self._expected = self._chor.decode(state)
        self._boundary = next_minute_boundary(sample.epoch)
        self._boundary_civil = datetime.fromtimestamp(self._boundary, sample.civil.tzinfo)
        self._issue(self._clock.deadline_for(self._boundary, sample))

    def observe(
        self,
        sample: ClockSample,
        events: tuple[EventT, ...],
        state: StateT,
        dt: float,
    ) -> SwapNow | ArmFallback | None:
        """Judge the tick that just ran.

        `state` is POST-tick — the scene already advanced by `dt` — while
        `sample` is the instant the tick was planned FROM. The two therefore
        answer different questions, and the split is deliberate: the tick's
        events became visible at the frame this sample timestamps, so the
        landing window is judged against `sample.monotonic`; but `state` is
        the world as it will be at the START of the next tick, which renders
        at `sample.monotonic + dt`. That later instant is the one `assess`
        must be given (see the Choreographer protocol: `now` is the instant
        `state` corresponds to). Pairing post-tick state with the pre-tick
        sample makes every predicted landing one frame early, which reads as
        "unreachable" on good minutes and arms the fallback for nothing.
        """
        delivered = False
        pending: list[BoundaryNotice] = []
        for event in events:
            outcome = self._chor.outcome_of(event)
            if outcome is None:
                continue
            d = self._directive
            if (
                d is not None
                and not self._armed
                and outcome == d.outcome
                and in_landing_window(sample.monotonic, d.deadline)
            ):
                delivered = True
                log.info(
                    "boundary_hit",
                    extra={
                        "expected": d.deadline,
                        "actual": sample.monotonic,
                        "error_ms": round((sample.monotonic - d.deadline) * 1000, 1),
                    },
                )
                if self._boundary_civil.minute == 0:
                    return SwapNow("hour_boundary")
                pending.append(
                    BoundaryNotice(sample=sample, boundary_civil=self._boundary_civil)
                )
                self._advance(sample)
                continue
            return SwapNow("wrong_event")
        if (
            not delivered
            and not self._armed
            and self._directive is not None
            and sample.monotonic
            >= self._directive.deadline + LANDING_WINDOW_S - EDGE_EPSILON
        ):
            # The final inclusive attempt produced nothing: swap NOW, not on
            # the next tick's preflight — that frame would render a stale
            # minute past the contract. The dust goes the other way here for
            # the same policy: a sample that computes a few ulps SHORT of the
            # endpoint is the endpoint, so the swap still happens on this
            # frame. Nothing is lost when an event does arrive on it — this
            # branch only runs when none did.
            return SwapNow("missed_window")
        if self._expected is not None and self._chor.decode(state) != self._expected:
            return SwapNow("decode_mismatch")
        # Deferred past the decode validation (spec §3): a tick whose
        # post-event decode is wrong advertised nothing genuine. An
        # ArmFallback below is about the NEXT minute and must not suppress.
        if self._on_notice is not None:
            for notice in pending:
                self._on_notice(notice)
        if not self._armed and self._directive is not None:
            d = self._directive
            if (
                self._chor.assess(state, d.outcome, d.deadline, sample.monotonic + dt)
                == "unreachable"
            ):
                if sample.epoch >= self._boundary:
                    return SwapNow("fallback")  # boundary already here: no arming frame
                self._armed = True
                log.warning(
                    "fallback_armed",
                    extra={"boundary": self._boundary, "reason": "unreachable"},
                )
                # Park the controllers in HOLD (missless) until the swap:
                # a far deadline keeps the stance machine out of delivery.
                self._issue(d.deadline + _PARK_S)
                return ArmFallback("unreachable")
        return None

    def _advance(self, sample: ClockSample) -> None:
        self._expected = (self._boundary_civil.hour, self._boundary_civil.minute)
        self._boundary = self._boundary + 60.0
        self._boundary_civil = datetime.fromtimestamp(self._boundary, sample.civil.tzinfo)
        self._issue(self._clock.deadline_for(self._boundary, sample))

    def _issue(self, deadline: float) -> None:
        self._directive = Directive(
            id=self._next_id,
            outcome=self._chor.outcome_for(self._boundary_civil),
            deadline=deadline,
        )
        self._next_id += 1
        log.info(
            "directive_issued",
            extra={
                "directive_id": self._directive.id,
                "outcome": self._directive.outcome,
                "boundary_civil": self._boundary_civil.isoformat(),
                "deadline": deadline,
            },
        )
