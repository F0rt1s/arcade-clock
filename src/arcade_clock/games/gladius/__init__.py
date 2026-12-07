"""Canonical seed-to-session wiring for Gladius."""

from __future__ import annotations

import random
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.scene import GameScene

from .ai import GladiusController
from .render import GladiusRenderer
from .sim import GladiusEvent, GladiusInput, GladiusSim, GladiusState
from .stages import stage_for_display


def new_session(
    seed: int,
    font: Font,
    *,
    renderer: GladiusRenderer | None = None,
    observer: Callable[[tuple[GladiusEvent, ...], GladiusState], None] | None = None,
    display_hour: int,
    display_minute: int,
    elapsed_s: float,
) -> tuple[GameScene[GladiusState, GladiusInput, GladiusEvent], GladiusSim]:
    """Build one replayable world session from the canonical seed split."""
    master = random.Random(seed)
    stage = stage_for_display(display_hour, display_minute)
    sim = GladiusSim(
        master.getrandbits(64),
        display_hour=display_hour,
        display_minute=display_minute,
        elapsed_s=elapsed_s,
        stage=stage,
    )
    controller = GladiusController(
        master.getrandbits(64), initial_elapsed_s=elapsed_s, stage=stage
    )
    scene = GameScene(
        sim,
        [controller],
        GladiusRenderer(font, stage=stage) if renderer is None else renderer,
        observer=observer,
    )
    return scene, sim
