"""Attract-mode runtime above ClockSession (spec: 2026-08-14-milestone-5).

This module is presentation policy only. Swaps stay instant inside
ClockSession; the director never learns transitions exist.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import numpy.typing as npt

from arcade_clock.cards import DURATIONS, CardRenderer, load_splash
from arcade_clock.splash_animation import SplashAnimation, load_splash_animation
from arcade_clock.clock import ClockSample, WallClock
from arcade_clock.config import Config, ConfigError, NightConfig
from arcade_clock.director.core import (
    Director,
    RuntimeNotice,
    SwapCause,
    SwapNotice,
)
from arcade_clock.director.session import ClockSession
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.contract import Directive
from arcade_clock.games.registry import GameEntry

log = logging.getLogger("clock.cabinet")

_MINUTES_PER_DAY = 24 * 60

# Typed divisor built once: matching the operand dtype keeps the divide on the
# plain uint16 loop instead of re-resolving a weak Python int each frame.
_PERCENT = np.uint16(100)


def night_minutes(value: str) -> int:
    """Validated-'HH:MM' (config guarantees the format) -> minutes of day."""
    return int(value[:2]) * 60 + int(value[3:])


def _rotation_slot(civil: datetime, minutes: int) -> int:
    """Wall-clock interval containing ``civil``, anchored at local midnight."""
    civil_minute = (
        civil.toordinal() * _MINUTES_PER_DAY + civil.hour * 60 + civil.minute
    )
    return civil_minute // minutes


def in_night_window(civil: datetime, start_min: int, end_min: int) -> bool:
    """Half-open [start, end) on civil minutes of day; wraps midnight when
    start > end. Civil comparison makes DST a non-event: repeated autumn
    times stay inside, skipped spring times never occur (spec §6)."""
    m = civil.hour * 60 + civil.minute
    if start_min < end_min:
        return start_min <= m < end_min
    return m >= start_min or m < end_min


@dataclass(frozen=True)
class NightPolicy:
    enabled: bool
    mode: str
    brightness: int
    start_min: int
    end_min: int

    @classmethod
    def from_config(cls, cfg: NightConfig) -> "NightPolicy":
        enabled = cfg.start != ""            # config validated the pairing
        if not enabled:
            # An empty window, not 0/0. Config rejects start == end, so the
            # degenerate full-day window is reachable only through this
            # disabled branch — and 0/0 takes the wrapping branch below,
            # where `m >= 0 or m < 0` is True at every instant. Storing
            # [24:00, 00:00) instead makes "disabled" mean never-night in
            # the window arithmetic itself, so active()'s `enabled` guard is
            # belt-and-braces rather than the only thing standing between
            # the default config and permanent night.
            return cls(False, cfg.mode, cfg.brightness, _MINUTES_PER_DAY, 0)
        return cls(
            enabled=True,
            mode=cfg.mode,
            brightness=cfg.brightness,
            start_min=night_minutes(cfg.start),
            end_min=night_minutes(cfg.end),
        )

    def active(self, civil: datetime) -> bool:
        return self.enabled and in_night_window(civil, self.start_min, self.end_min)

    # The two modes as predicates, so call sites ask what night DOES here
    # rather than reassembling enabled + mode + window each time. active()
    # already carries the `enabled` test, so neither needs to repeat it.

    def dimming(self, civil: datetime) -> bool:
        return self.mode == "dim" and self.active(civil)

    def breathing(self, civil: datetime) -> bool:
        return self.mode == "breathe" and self.active(civil)


class DimFilter:
    """Scale the canvas by `v * brightness // 100` in place, allocating nothing.

    Widen once into a persistent uint16 scratch, scale with same-dtype
    ufuncs, narrow back. Every pass then stays on numpy's unbuffered
    contiguous loops: ~100 B per frame (spec §6). Config bounds brightness
    to 1..100, so the widened product tops out at 25500 and the narrowing
    cast never wraps. The scratch takes its geometry from the first canvas
    it sees rather than hardcoding 64x64 — one allocation on the first
    dimmed frame, none in steady state.

    Do not reintroduce `np.take(lut, buffer, out=scratch)`: numpy promotes
    the uint8 index array to intp first, costing ~110 KB per frame, and it
    is 2x slower. Nor may the widening be folded into the multiply
    (`np.multiply(buffer, scale, out=scratch)`) — an in-ufunc cast pulls in
    an NpyIter buffer of `np.getbufsize()` elements, ~16 KB per frame.
    """

    def __init__(self, brightness: int) -> None:
        self._scale = np.uint16(brightness)
        self._scratch: npt.NDArray[np.uint16] | None = None

    def apply(self, canvas: Canvas) -> None:
        scratch = self._scratch
        if scratch is None:
            scratch = np.empty(canvas.buffer.shape, dtype=np.uint16)
            self._scratch = scratch
        np.copyto(scratch, canvas.buffer)
        np.multiply(scratch, self._scale, out=scratch)
        np.floor_divide(scratch, _PERCENT, out=scratch)
        np.copyto(canvas.buffer, scratch, casting="unsafe")


# Ceremony tiers, weakest first. A running ceremony is replaced only by a
# STRICTLY stronger one (spec §4): equal tiers are absorbed, so a burst of
# short-tier swaps dresses as one card rather than restarting the phase clock.
# `quiet` is a tier with no card at all — see `_VARIANT_OF_CAUSE` — and
# `celebrate` shares `full`'s tier because they dress the same beat: two
# ceremonies for one hour would be one ceremony too many either way.
# `rotation` has its own artwork-capable card but the same replacement
# strength, so an equal-tier notice is still absorbed instead of restarting.
_PRECEDENCE = {
    "quiet": 0,
    "short": 1,
    "boot": 2,
    "manual": 2,
    "celebrate": 3,
    "full": 3,
    "rotation": 3,
}
# Every SwapNotice cause the runtime can emit, mapped to the ceremony that
# dresses it. Exhaustive by construction: an unmapped cause raises KeyError
# here rather than silently rendering the boot card.
#
# A USER DESIGN RULING from the visual check: a minute that misses is not a
# GAME OVER. `fallback` and `missed_window` are the two causes that mean
# "this session did not deliver its minute in time", and both dress QUIETLY
# — no card, the incoming session on screen from the very next frame. What
# is left under the red card is the game being BROKEN (`wrong_event`,
# `decode_mismatch`) or the clock itself jumping (`clock_corrected`); boot
# keeps its boot card and a rotation handoff keeps its own. The ruling is
# about the ordinary MINUTE, and it applies to every game in the cabinet.
_VARIANT_OF_CAUSE: dict[SwapCause, str] = {
    "startup": "boot",
    "hour_boundary": "full",
    "fallback": "quiet",
    "missed_window": "quiet",
    "wrong_event": "short",
    "decode_mismatch": "short",
    "clock_corrected": "short",
}
# The tier that draws nothing. `cards.py` has never heard of it — no card
# means no duration and no phase table, and `DURATIONS` stays a table of
# card lengths that are all real.
_QUIET = "quiet"
# ...and the tier the HOUR is never allowed to fall below. The cause alone
# cannot tell an hour from any other minute, so the quiet dressing above
# would have silenced a MISSED hour too — the clock's biggest beat
# vanishing on exactly the minutes the game had most trouble with. Ruled:
# the hour is ALWAYS dressed. A delivered hour keeps the full ceremony; a
# missed one is promoted from quiet to this celebration, which is the full
# card with its GAME OVER phase removed (`cards.py`) — the beat is kept and
# the red card, which the first ruling took off the minute, does not come
# back in through the hour's door.
_CELEBRATE = "celebrate"


def _dresses(notice: SwapNotice) -> str:
    """The ceremony variant a swap notice dresses as (spec §4, as ruled).

    A function of the cause AND of the boundary the replaced session was
    serving: everything but the quiet tier is the cause's business alone,
    and the quiet tier is the one the hour overrides.
    """
    variant = _VARIANT_OF_CAUSE[notice.cause]
    if variant == _QUIET and _on_the_hour(notice):
        return _CELEBRATE
    return variant


def _on_the_hour(notice: SwapNotice) -> bool:
    """Was the swap's own boundary a `:00`?

    Only ever asked of a QUIET cause, and a quiet cause always has a
    boundary behind it: `fallback` and `missed_window` both replace a
    session that was serving one. `startup` is the only cause whose
    `boundary_civil` is None and it dresses as `boot`, so the None case
    cannot reach here — the assert says so, where a
    `is not None and ...` would read as a live branch nothing can take.
    """
    assert notice.boundary_civil is not None, notice.cause
    return notice.boundary_civil.minute == 0


def _tier(notice: SwapNotice) -> int:
    """Precedence of the ceremony a swap notice dresses as."""
    return _PRECEDENCE[_dresses(notice)]


@dataclass
class _Ceremony:
    variant: str
    cause: str
    started: float  # sample.monotonic at ceremony start (C4)
    game_from: str | None
    game_to: str


class Cabinet:
    """Root scene: ceremonies, rotation and night above ClockSession.

    Swaps stay instant underneath: the session is already replaced when a
    SwapNotice arrives, and the ceremony is a card drawn OVER the new
    session for a fixed duration. Nothing here can delay, veto or reorder a
    swap — the cabinet only decides what the frame looks like afterwards.
    """

    def __init__(
        self, cfg: Config, clock: WallClock, games: dict[str, GameEntry]
    ) -> None:
        if cfg.display.scene not in games:
            # config validates scene names against the registry, which also
            # admits non-game scenes (test_pattern). Reaching the cabinet with
            # one is a wiring error, and `keys.index` below would otherwise
            # report it as a bare ValueError from a list operation.
            raise ConfigError(
                f"[display] scene {cfg.display.scene!r} is not one of the "
                f"cabinet's games: {sorted(games)}"
            )
        self._clock = clock
        self._games = games
        self._minutes = cfg.rotation.minutes
        self._night = NightPolicy.from_config(cfg.night)
        # Only dim mode ever scales a frame; breathe and night-off would own
        # a filter they never call.
        self._dim = (
            DimFilter(cfg.night.brightness)
            if self._night.enabled and self._night.mode == "dim"
            else None
        )
        if self._minutes <= 0:
            # Rotation off: no other game is reachable, so none of them pays
            # title rasterization or fit validation here (__main__ scopes its
            # fps validation to the same set for the same reason).
            self._order = [cfg.display.scene]
        else:
            keys = list(cfg.rotation.games or games)
            start = keys.index(cfg.display.scene)
            self._order = keys[start:] + keys[:start]
        self._index = 0
        # Built once, here: construction rasterizes every reachable title
        # mask, and the first ceremony must not pay that mid-frame.
        splashes: dict[str, npt.NDArray[np.uint8]] = {}
        animations: dict[str, SplashAnimation] = {}
        for key in self._order:
            filename = games[key].splash
            if filename is not None:
                splashes[key] = load_splash(filename)
                animation = load_splash_animation(games[key].splash_animation)
                if animation is not None:
                    animations[key] = animation
        self._cards = CardRenderer(
            {key: games[key].title for key in self._order},
            splashes=splashes,
            animations=animations,
        )
        self._batch: list[RuntimeNotice] = []
        self._session: ClockSession[object, object, object] | None = None
        self._state: Literal["boot", "game", "night"] = "boot"
        self._ceremony: _Ceremony | None = None
        # One-frame render override.
        self._handoff: Literal["black", "breathe"] | None = None
        self._cab_sample: ClockSample | None = None
        self._breathe_start = 0.0
        self._tenure_start = 0.0
        self._last_rotation_slot: int | None = None
        # None = no rotation pending; a value = the payoff sample's epoch,
        # the instant the rotation was decided.
        self._rotation_latch: float | None = None
        self._dim_was_active = False
        self._manual_wake = False
        self._skip_boot_card = False
        self._arrival: tuple[str, str] | None = None
        self._external_rotation_requested = False
        self._external_rotation_ready = False

    @property
    def current_game(self) -> str:
        return self._game()

    @property
    def sleeping(self) -> bool:
        return self._state == "night"

    @property
    def manually_awake(self) -> bool:
        return self._manual_wake

    def request_external_rotation(self) -> None:
        """Let a mixed-face owner hand off after this game's visible payoff."""
        self._external_rotation_requested = True

    @property
    def external_rotation_ready(self) -> bool:
        return self._external_rotation_ready

    def start_immediately(self) -> None:
        """Wake this session and skip its boot ceremony on a manual start."""
        self._manual_wake = True
        self._skip_boot_card = True

    def start_with_splash(self) -> None:
        """Wake a web-selected game with its artwork, without GAME OVER."""
        self.start_immediately()
        self._arrival = ("manual", self._game())

    def start_rotation_from(self, previous: str) -> None:
        """Dress an incoming mixed-face game with the normal rotation card."""
        self._arrival = ("rotation", previous)

    def _breathing(self, civil: datetime) -> bool:
        if self._manual_wake and not self._night.active(civil):
            self._manual_wake = False
        return self._night.breathing(civil) and not self._manual_wake

    # -- frame entry points -------------------------------------------------

    def update(self, dt: float, directive: Directive | None = None) -> tuple[()]:
        # The loop passes no directive and the cabinet has none to give: the
        # parameter exists so the root scene matches the scene contract the
        # loop drives. Intent belongs to the director, one level down.
        self._handoff = None
        if self._state == "boot":
            self._boot_frame()
            return ()
        if self._state == "night":
            self._night_frame()
            return ()
        rotated_from: str | None = None
        if self._rotation_latch is not None:
            latch = self._rotation_latch
            self._rotation_latch = None
            rotated_from = self._rotate(latch)  # must precede the clear below
        self._batch.clear()
        assert self._session is not None
        self._session.update(dt)
        sample = self._session.last_sample
        self._cab_sample = sample  # C2: one sample, one owner, every frame
        self._bookkeep()
        self._present(sample, rotated_from)
        self._log_dim_edges(sample.civil)
        return ()

    def render(self, canvas: Canvas) -> None:
        if self._handoff == "black":
            canvas.clear()
            return
        if self._state == "night" or self._handoff == "breathe":
            self._render_breathe(canvas)
            return
        assert self._session is not None
        # C4: the ceremony's phase is `now - started` on the tick's own
        # sample, never a frame count — a stalled frame lands on the phase
        # the wall clock says it is in, and a fast one repeats no phase.
        sample = self._frame_sample()
        if self._ceremony is not None:
            c = self._ceremony
            self._cards.draw(
                canvas, c.variant, sample.monotonic - c.started, c.game_to, sample.civil
            )
        else:
            self._session.render(canvas)
        if self._dim is not None and self._night.dimming(sample.civil):
            self._dim.apply(canvas)

    # -- frame kinds --------------------------------------------------------

    def _boot_frame(self) -> None:
        """C2: the only frame the cabinet samples the clock itself.

        There is no session yet to own the tick's timestamp, so the cabinet
        takes one, decides which state to boot into, and hands the sampling
        duty over. The handoff frame renders black rather than the session's
        first frame: that session has not ticked, so it has nothing true to
        show, and the boot card starts next frame with a real elapsed base.
        """
        sample = self._clock.sample()  # C2: no live session this frame
        self._cab_sample = sample
        if self._breathing(sample.civil):
            self._enter_night()
            return
        self._session = self._build_session()
        self._state = "game"
        self._handoff = "black"

    def _night_frame(self) -> None:
        sample = self._clock.sample()      # C2: Cabinet samples in night
        self._cab_sample = sample
        if sample.correction_s is not None:
            # No Director is alive to log this (spec §6); wake rebuilds, so
            # the stale-schedule consequence is already handled by design.
            log.warning("clock_corrected", extra={"delta_s": sample.correction_s})
        if self._night.active(sample.civil):
            return
        log.info("night_exit", extra={"mode": self._night.mode})
        self._session = self._build_session()   # C1: wake by rebuilding
        self._state = "game"
        self._handoff = "breathe"               # one final breathing frame

    # -- notice processing (spec §4) ---------------------------------------

    def _bookkeep(self) -> None:
        """Phase 1: unconditional, every notice, arrival order.

        Runs before any presentation decision, so what the cabinet KNOWS is
        never a function of what it chose to SHOW — a notice absorbed by a
        stronger ceremony still counts here.
        """
        for notice in self._batch:
            if isinstance(notice, SwapNotice) and notice.cause == "startup":
                self._tenure_start = notice.sample.epoch
                if self._minutes > 0:
                    self._last_rotation_slot = _rotation_slot(
                        notice.sample.civil, self._minutes
                    )

    def _present(self, sample: ClockSample, rotated_from: str | None = None) -> None:
        """Phase 2: completion, then night (C3), then rotation, then tiers."""
        c = self._ceremony
        if c is not None and sample.monotonic - c.started >= DURATIONS[c.variant]:
            self._end_ceremony("completed")
        if self._breathing(sample.civil):
            self._enter_night()
            return
        if self._arrival is not None:
            variant, previous = self._arrival
            self._arrival = None
            self._skip_boot_card = False
            self._start_ceremony(
                variant, "rotation" if variant == "rotation" else "manual_start",
                sample.monotonic, previous, self._game(),
            )
            return
        if rotated_from is not None:  # rotation handoff frame
            self._start_rotation_ceremony(rotated_from)
            return
        if (self._external_rotation_requested and self._ceremony is None
                and self._beat_landed()):
            self._external_rotation_ready = True
            return  # The mixed-face owner advances on the following frame.
        if (
            self._ceremony is None
            and self._rotation_due(sample)
            and self._beat_landed()
        ):
            self._rotation_latch = sample.epoch  # payoff frame: no ceremony
            return
        request = self._strongest_request()
        if self._skip_boot_card:
            self._skip_boot_card = False
            if request is not None and request.cause == "startup":
                return
        if request is None:
            return
        variant = _dresses(request)
        if variant == _QUIET:
            # Dressed quietly: the swap already happened underneath, and the
            # incoming session renders THIS frame. Nothing starts, so nothing
            # can be superseded or absorbed later either — a quiet cause
            # never touches a running ceremony, which is the same rule the
            # tier table gives it (weakest, so absorbed by anything).
            return
        if self._ceremony is not None:
            if _PRECEDENCE[variant] <= _PRECEDENCE[self._ceremony.variant]:
                return  # equal or lower: absorbed (bookkeeping already ran)
            self._end_ceremony("superseded")
        self._start_ceremony(
            variant,
            request.cause,
            sample.monotonic,
            self._game(),
            self._game(),
        )

    def _strongest_request(self) -> SwapNotice | None:
        best: SwapNotice | None = None
        for notice in self._batch:
            if not isinstance(notice, SwapNotice):
                continue
            if best is None or _tier(notice) >= _tier(best):
                best = notice  # >=: latest of the strongest tier
        return best

    # -- ceremonies ---------------------------------------------------------

    def _start_ceremony(
        self,
        variant: str,
        cause: str,
        started: float,
        game_from: str | None,
        game_to: str,
    ) -> None:
        self._ceremony = _Ceremony(variant, cause, started, game_from, game_to)
        log.info(
            "ceremony_start",
            extra={
                "tier": variant,
                "cause": cause,
                "game_from": game_from,
                "game_to": game_to,
            },
        )

    def _end_ceremony(self, status: str) -> None:
        log.info("ceremony_end", extra={"status": status})
        self._ceremony = None

    # -- helpers ------------------------------------------------------------

    def _game(self) -> str:
        return self._order[self._index]

    def _build_session(self) -> ClockSession[object, object, object]:
        chor = self._games[self._game()].build()
        director: Director[object, object, object] = Director(
            self._clock, chor, on_notice=self._batch.append
        )
        return ClockSession(self._clock, director, chor, on_notice=self._batch.append)

    def _beat_landed(self) -> bool:
        """Every RuntimeNotice kind counts as a scoring beat (spec §5)."""
        return bool(self._batch)

    def _rotation_due(self, sample: ClockSample) -> bool:
        """Has the visible local clock entered its next configured slot?"""
        return (
            self._minutes > 0
            and self._last_rotation_slot is not None
            and _rotation_slot(sample.civil, self._minutes)
            > self._last_rotation_slot
        )

    def _rotate(self, latch_epoch: float) -> str:
        """Rotation handoff step 1 (spec §4): discard, advance, rebuild.

        Runs at update() entry, before any sampling — C2 holds because the
        old session never samples this frame. It also runs before
        `_batch.clear()`, so the batch still holds the PAYOFF frame's
        notices: nothing here may read it. The tenure it reports is
        measured to `latch_epoch`, the payoff frame's own sample, because
        that is the instant the rotation was decided.

        Returns the game rotated away FROM — the one thing the rest of this
        frame still needs, handed over rather than parked in a field.
        """
        prev = self._game()
        self._index = (self._index + 1) % len(self._order)
        log.info(
            "rotation",
            extra={
                "game_from": prev,
                "game_to": self._game(),
                "tenure_s": round(latch_epoch - self._tenure_start, 1),
            },
        )
        self._session = self._build_session()
        return prev

    def _start_rotation_ceremony(self, prev: str) -> None:
        """Steps 2-3: the new session's first update already ran, so its
        startup notice is in the (freshly cleared and refilled) batch.
        Suppress its Boot request and start the full ceremony anchored at
        that notice's sample — the replacement session's own current
        timestamp, never the payoff frame's stale one (spec §4).

        A missing notice is not a case to tolerate: a session that just
        ticked for the first time always swapped on `startup`, and the
        StopIteration would say the handoff ran against the wrong session.
        """
        started = next(
            n.sample.monotonic
            for n in self._batch
            if isinstance(n, SwapNotice) and n.cause == "startup"
        )
        self._start_ceremony("rotation", "rotation", started, prev, self._game())

    def _frame_sample(self) -> ClockSample:
        """The frame's single authoritative sample (C2), whoever took it.

        Boot and night frames sample the clock themselves; game frames store
        the session's sample here too. One owner, so no caller has to know
        which state the frame ran in — nor that on a handoff frame the
        session exists but has never ticked."""
        assert self._cab_sample is not None
        return self._cab_sample

    def _enter_night(self) -> None:
        """C3: breathe preempts everything; the session is discarded now
        because wake rebuilds from scratch (C1). The frame's sample outlives
        the discard — _cab_sample holds it whoever took it."""
        if self._ceremony is not None:
            self._end_ceremony("night_preempted")
        self._session = None
        self._rotation_latch = None
        self._arrival = None
        self._state = "night"
        self._breathe_start = self._frame_sample().monotonic
        log.info("night_enter", extra={"mode": self._night.mode})

    def _render_breathe(self, canvas: Canvas) -> None:
        t = self._frame_sample().monotonic - self._breathe_start
        env = 0.08 + 0.42 * 0.5 * (1.0 + math.sin(2.0 * math.pi * t / 4.0))
        canvas.clear()
        canvas.set_pixel(
            canvas.width // 2 - 1,
            canvas.height // 2 - 1,
            (int(255 * env), int(140 * env), int(20 * env)),
        )

    def _log_dim_edges(self, civil: datetime) -> None:
        # No guard needed: dimming() is False whenever night is off or
        # breathing, so no edge can fire outside dim mode.
        active = self._night.dimming(civil)
        if active != self._dim_was_active:
            log.info("night_enter" if active else "night_exit", extra={"mode": "dim"})
            self._dim_was_active = active
