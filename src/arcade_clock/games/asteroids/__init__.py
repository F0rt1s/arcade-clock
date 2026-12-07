"""Asteroids: the roster's second content-only game (M7), and its wiring.

The package namespace is also the canonical seed -> session derivation, the
same shape Pong's is: everything that builds an Asteroids session goes
through here so the replay contract has one owner.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.asteroids.ai import ShipController
from arcade_clock.games.asteroids.render import AsteroidsRenderer
from arcade_clock.games.asteroids.sim import (
    AsteroidsEvent,
    AsteroidsInput,
    AsteroidsSim,
    AsteroidsState,
)
from arcade_clock.games.scene import GameScene


def new_wave(
    seed: int,
    *,
    wave_h: int,
    wave_m: int,
    elapsed_s: float = 0.0,
) -> tuple[AsteroidsSim, list[ShipController]]:
    """The canonical seed -> (sim, controller) derivation.

    The draw order — sim, then ship — is the replay contract: a logged seed
    reproduces a session only while this order stands, so every consumer
    (the choreographer, tests, the measurement harness) must build waves
    here rather than hand-rolling the derivation. The sim reads its stream
    exactly once (`wave_seed_base`), so the ship's stream is unaffected by
    how long the session runs or how many waves it clears.

    `wave_h`/`wave_m`/`elapsed_s` are the mid-minute construction seam: the
    counter is the time to display and the elapsed seconds ARE the kill
    count, so a wave opens already showing the second it was built in.
    """
    master = random.Random(seed)
    sim = AsteroidsSim(
        random.Random(master.getrandbits(64)),
        wave_h=wave_h,
        wave_m=wave_m,
        elapsed_s=elapsed_s,
    )
    ship = ShipController(random.Random(master.getrandbits(64)))
    return sim, [ship]


def new_session(
    seed: int,
    font: Font,
    *,
    observer: Callable[[tuple[AsteroidsEvent, ...], AsteroidsState], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    wave_h: int = 0,
    wave_m: int = 0,
    elapsed_s: float = 0.0,
) -> tuple[GameScene[AsteroidsState, AsteroidsInput, AsteroidsEvent], AsteroidsSim]:
    """One playable Asteroids session behind the scene contract.

    Returns the sim alongside the scene so callers can read initial state
    (session logging) or the final wave (tests). This function is also the
    static pairing proof: its return annotation only type-checks while the
    real sim/controller/renderer trio satisfies the platform Protocols. The
    wave counter and elapsed seconds pass straight through to `new_wave`:
    the choreographer seeds them from civil time, so a session opens
    already displaying it.
    """
    sim, controllers = new_wave(
        seed, wave_h=wave_h, wave_m=wave_m, elapsed_s=elapsed_s
    )
    scene = GameScene(
        sim, controllers, AsteroidsRenderer(font), observer=observer, clock=clock
    )
    return scene, sim
