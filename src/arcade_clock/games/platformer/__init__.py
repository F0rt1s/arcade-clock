"""Platformer: SIR PIXEL, a content-only game (spec 2026-08-15)."""

from __future__ import annotations

import random
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.platformer.ai import PlatformerController
from arcade_clock.games.platformer.render import PlatformerRenderer
from arcade_clock.games.platformer.sim import (
    PlatformerEvent, PlatformerSim, PlatformerState, RunnerInput,
)
from arcade_clock.games.scene import GameScene


def new_session(
    seed: int,
    font: Font,
    *,
    observer: Callable[[tuple[PlatformerEvent, ...], PlatformerState], None] | None = None,
    world_h: int,
    world_m: int,
    second: int,
) -> tuple[GameScene[PlatformerState, RunnerInput, PlatformerEvent], PlatformerSim]:
    """Canonical seed -> session derivation; the draw ORDER is the replay
    contract (sim session-seed first, controller rng second)."""
    master = random.Random(seed)
    sim = PlatformerSim(
        master.getrandbits(64), world_h=world_h, world_m=world_m, start_second=second
    )
    controller = PlatformerController(
        random.Random(master.getrandbits(64)), initial_second=second
    )
    scene = GameScene(sim, [controller], PlatformerRenderer(font), observer=observer)
    return scene, sim
