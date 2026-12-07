"""Breakout: the platform's content-only acceptance test.

Everything this game needs lives under this package plus one registry
entry — that diff boundary is the content-only claim itself. The canonical
seed derivation lives here, in Pong's shape: `new_level` turns a seed into
the sim/controller pair, `new_session` puts that pair behind the scene
contract, and the choreographer above them owns the clock encoding.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.breakout.ai import PaddleController
from arcade_clock.games.breakout.render import BreakoutRenderer
from arcade_clock.games.breakout.sim import (
    BreakoutEvent,
    BreakoutInput,
    BreakoutSim,
    BreakoutState,
)
from arcade_clock.games.scene import GameScene


def new_level(
    seed: int,
    *,
    level_h: int,
    level_m: int,
    elapsed_s: float = 0.0,
) -> tuple[BreakoutSim, list[PaddleController]]:
    """The canonical seed -> (sim, controllers) derivation.

    The draw order — sim first, then the paddle — is the replay contract: a
    logged seed reproduces a session only while this order stands, so every
    consumer (the choreographer, the delivery harness, tests) must build
    levels here rather than hand-rolling the derivation. The paddle draws a
    generator it does not currently use, and that too is the contract: give
    it one later and a replay must still land on the same wall.

    The level pair and `elapsed_s` are the clock-derived-state seam — the
    sim opens already displaying `level_h:level_m` on a wall depleted to
    match how much of that minute is gone.
    """
    master = random.Random(seed)
    sim = BreakoutSim(
        random.Random(master.getrandbits(64)),
        level_h=level_h,
        level_m=level_m,
        elapsed_s=elapsed_s,
    )
    paddle = PaddleController(random.Random(master.getrandbits(64)))
    return sim, [paddle]


def new_session(
    seed: int,
    font: Font,
    *,
    observer: Callable[[tuple[BreakoutEvent, ...], BreakoutState], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    level_h: int = 0,
    level_m: int = 0,
    elapsed_s: float = 0.0,
) -> tuple[GameScene[BreakoutState, BreakoutInput, BreakoutEvent], BreakoutSim]:
    """One playable Breakout session behind the scene contract.

    Returns the sim alongside the scene so callers can read initial state
    (session logging) or the final board (tests). This function is also the
    static pairing proof: its return annotation only type-checks while the
    real sim/controller/renderer trio satisfies the platform Protocols.
    The level and elapsed seconds pass straight through to `new_level`: the
    choreographer fills them from civil time, so a session opens already
    displaying it.
    """
    sim, controllers = new_level(
        seed, level_h=level_h, level_m=level_m, elapsed_s=elapsed_s
    )
    scene = GameScene(
        sim, controllers, BreakoutRenderer(font), observer=observer, clock=clock
    )
    return scene, sim
