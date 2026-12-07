"""Pong: the platform's reference game, and its canonical session wiring."""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.pong.ai import PaddleController
from arcade_clock.games.pong.render import PongRenderer
from arcade_clock.games.pong.sim import PongSim, PongState, RallyWon
from arcade_clock.games.scene import GameScene


def new_match(
    seed: int,
    *,
    width: float = 64.0,
    height: float = 64.0,
    left_score: int = 0,
    right_score: int = 0,
) -> tuple[PongSim, list[PaddleController]]:
    """The canonical seed -> (sim, controllers) derivation.

    The draw order — sim, left, right — is the replay contract: a logged
    seed reproduces a session only while this order stands, so every
    consumer (entry point, tests, the M3 session lifecycle) must build
    matches here rather than hand-rolling the derivation. Initial scores
    are the M3 clock-derived-state seam.
    """
    master = random.Random(seed)
    sim = PongSim(
        random.Random(master.getrandbits(64)),
        width=width,
        height=height,
        left_score=left_score,
        right_score=right_score,
    )
    left = PaddleController("left", random.Random(master.getrandbits(64)))
    right = PaddleController("right", random.Random(master.getrandbits(64)))
    return sim, [left, right]


def new_session(
    seed: int,
    font: Font,
    *,
    observer: Callable[[tuple[RallyWon, ...], PongState], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    left_score: int = 0,
    right_score: int = 0,
) -> tuple[GameScene[PongState, float, RallyWon], PongSim]:
    """One playable Pong session behind the scene contract.

    Returns the sim alongside the scene so callers can read initial state
    (session logging) or final scores (tests). This function is also the
    static pairing proof: its return annotation only type-checks while the
    real sim/controller/renderer trio satisfies the platform Protocols.
    Initial scores pass straight through to `new_match`: the choreographer
    seeds them from civil time, so a session opens already displaying it.
    """
    sim, controllers = new_match(seed, left_score=left_score, right_score=right_score)
    scene = GameScene(
        sim, controllers, PongRenderer(font), observer=observer, clock=clock
    )
    return scene, sim
