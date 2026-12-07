"""Canonical seed-to-session wiring for Pixel Invasion."""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.invaders.ai import InvadersController
from arcade_clock.games.invaders.render import InvadersRenderer
from arcade_clock.games.invaders.sim import (
    InvadersEvent,
    InvadersInput,
    InvadersSim,
    InvadersState,
    Theme,
)
from arcade_clock.games.scene import GameScene


def new_wave(
    seed: int,
    *,
    wave_h: int,
    wave_m: int,
    elapsed_s: float = 0.0,
    excluded_theme: Theme | None = None,
) -> tuple[InvadersSim, list[InvadersController]]:
    master = random.Random(seed)
    sim_seed = master.getrandbits(64)
    sim = InvadersSim(
        wave_h=wave_h,
        wave_m=wave_m,
        seed=sim_seed,
        elapsed_s=elapsed_s,
        excluded_theme=excluded_theme,
    )
    controller = InvadersController(random.Random(master.getrandbits(64)))
    return sim, [controller]


def new_session(
    seed: int,
    font: Font,
    *,
    observer: Callable[[tuple[InvadersEvent, ...], InvadersState], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    wave_h: int = 0,
    wave_m: int = 0,
    elapsed_s: float = 0.0,
    excluded_theme: Theme | None = None,
) -> tuple[GameScene[InvadersState, InvadersInput, InvadersEvent], InvadersSim]:
    sim, controllers = new_wave(
        seed,
        wave_h=wave_h,
        wave_m=wave_m,
        elapsed_s=elapsed_s,
        excluded_theme=excluded_theme,
    )
    scene = GameScene(
        sim,
        controllers,
        InvadersRenderer(font),
        observer=observer,
        clock=clock,
    )
    return scene, sim
