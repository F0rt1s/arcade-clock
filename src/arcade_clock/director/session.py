"""The root scene: samples time once, drives the game, executes swaps.

Update order is the design (spec section 5): sample -> preflight (startup,
correction, armed fallback) -> game step with the sample's monotonic ->
observe (delivery, wrong events, decode drift, arming) -> render exactly
one session. Swaps always land before render, so a wrong score is never
visible.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable
from typing import Generic

from arcade_clock.clock import ClockSample, WallClock
from arcade_clock.director.core import (
    ArmFallback,
    Director,
    NoticeSink,
    SwapNotice,
    SwapNow,
)
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.contract import (
    Choreographer,
    Directive,
    EventT,
    InputT,
    StateT,
)
from arcade_clock.games.scene import GameScene

log = logging.getLogger("clock.session")


def _random_seed() -> int:
    return secrets.randbits(32)


class ClockSession(Generic[StateT, InputT, EventT]):
    def __init__(
        self,
        clock: WallClock,
        director: Director[StateT, InputT, EventT],
        choreographer: Choreographer[StateT, InputT, EventT],
        *,
        seed_source: Callable[[], int] = _random_seed,
        on_notice: NoticeSink | None = None,
    ) -> None:
        self._clock = clock
        self._director = director
        self._chor = choreographer
        self._seed_source = seed_source
        self._on_notice = on_notice
        self._scene: GameScene[StateT, InputT, EventT] | None = None
        self._last_sample: ClockSample | None = None

    @property
    def last_sample(self) -> ClockSample:
        """The sample this tick was planned from — the tick's one timestamp.

        Readable only after the first update: before that there is no tick to
        speak for, and a caller asking is asking about nothing.
        """
        assert self._last_sample is not None, "last_sample read before first update"
        return self._last_sample

    def update(
        self, dt: float, directive: Directive | None = None
    ) -> tuple[EventT, ...]:
        # The loop passes no directive; the director owns intent.
        sample = self._clock.sample()
        self._last_sample = sample
        swap = self._director.preflight(sample)
        if swap is not None:
            self._swap(sample, swap)
        assert self._scene is not None  # preflight('startup') built it
        events = self._scene.update(dt, self._director.directive, now=sample.monotonic)
        # `dt` goes with the state: the scene has advanced past the sample by
        # exactly this much, and the director's reachability question is asked
        # about the world as it stands NOW, not as it stood at the sample.
        verdict: SwapNow | ArmFallback | None = self._director.observe(
            sample, events, self._scene.state, dt
        )
        if isinstance(verdict, SwapNow):
            self._swap(sample, verdict)
        # An ArmFallback needs nothing done here, and that is the design, not
        # an omission: it means "this minute will not be delivered", and the
        # session on screen still shows the CORRECT minute until the boundary.
        # The director has already parked the directive so the controllers
        # stop steering; the swap it wants comes later, from preflight, on the
        # first sample at or after the boundary. Acting on it now would put
        # the next minute on screen early — the one thing the clock may never
        # do.
        return events

    def render(self, canvas: Canvas) -> None:
        if self._scene is not None:
            self._scene.render(canvas)

    def _swap(self, sample: ClockSample, swap: SwapNow) -> None:
        old = None if self._scene is None else self._chor.decode(self._scene.state)
        # Read BEFORE `on_session` below re-anchors it: the notice is about
        # the boundary the OUTGOING session was serving, not the incoming
        # one's next.
        boundary_civil = self._director.boundary_civil
        seed = self._seed_source()
        # `clock=` is deliberately NOT forwarded. It exists for standalone use
        # of a game session; under this runtime the scene never reads it,
        # because update() below always passes `now=sample.monotonic`. Handing
        # it a clock here would install a second time source that agrees with
        # the sample only by luck — and spec §1's one-authoritative-timestamp
        # rule is exactly the promise that no such second source exists.
        self._scene = self._chor.new_session(sample.civil, seed)
        # Every swap leaves the director's boundary, directive and armed
        # state stale by design; this call is what re-anchors them. Skipping
        # it on any path re-fires the same verdict forever.
        self._director.on_session(sample, self._scene.state)
        new_decode = self._chor.decode(self._scene.state)
        log.info(
            "session_swap",
            extra={
                "cause": swap.cause,
                "seed": seed,
                "old_decode": old,
                "new_decode": new_decode,
                "civil": sample.civil.isoformat(),
            },
        )
        # Post-commit (spec §3): the scene is installed, the director has
        # re-anchored, and the swap is on the record. Only now may a sink
        # hear about it — anything it does in response is describing a
        # transition that has already happened, not steering one in flight.
        if self._on_notice is not None:
            self._on_notice(
                SwapNotice(
                    cause=swap.cause,
                    sample=sample,
                    old_decode=old,
                    new_decode=new_decode,
                    boundary_civil=boundary_civil,
                )
            )
