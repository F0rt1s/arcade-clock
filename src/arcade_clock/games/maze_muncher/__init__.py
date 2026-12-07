"""Maze Muncher: a content-only game — the platform is unchanged.

This module is the game's one seed -> session derivation; nothing else may
hand-roll it, because the derivation IS the replay contract.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from arcade_clock.display.fonts import Font
from arcade_clock.games.maze_muncher.ai import (
    AMBUSHER,
    CHASER,
    PATROLLER,
    GhostController,
    MuncherController,
)
from arcade_clock.games.maze_muncher.render import MazeMuncherRenderer
from arcade_clock.games.maze_muncher.sim import (
    MazeInput,
    MazeMuncherEvent,
    MazeMuncherSim,
    MazeState,
)
from arcade_clock.games.scene import GameScene


def new_maze_session(
    seed: int,
    font: Font,
    *,
    observer: Callable[[tuple[MazeMuncherEvent, ...], MazeState], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    level_h: int = 0,
    level_m: int = 0,
    minute_ordinal: int = 0,
    elapsed_s: float = 0.0,
) -> tuple[GameScene[MazeState, MazeInput, MazeMuncherEvent], MazeMuncherSim]:
    """One playable Maze Muncher session behind the scene contract.

    The draw order — sim, muncher, chaser, ambusher, patroller — is the
    replay contract: a logged seed reproduces a session only while this
    order stands, so every consumer (the choreographer, tests, the M3
    session lifecycle) must build sessions here rather than hand-rolling
    the derivation. `seed` is also the sim's `session_seed`, from which
    every successor maze is drawn as the ordinal advances — one number
    determines the whole session, mazes included.

    The controller LIST order is the sim's entity order and not a
    preference: input *i* drives actor *i*, so ghost `index` and list
    position must agree or each ghost would be steered toward another
    one's target.

    Returns the sim alongside the scene so callers can read initial state
    (session logging) or the final level (tests). This function is also the
    static pairing proof: its return annotation only type-checks while the
    real sim, controllers and renderer satisfy the platform Protocols.
    The clock-derived state — `level_h`, `level_m`, `minute_ordinal`,
    `elapsed_s` — passes straight through to the sim: the choreographer
    computes it from civil time, so a session opens already displaying it.
    """
    master = random.Random(seed)
    sim = MazeMuncherSim(
        random.Random(master.getrandbits(64)),
        session_seed=seed,
        level_h=level_h,
        level_m=level_m,
        minute_ordinal=minute_ordinal,
        elapsed_s=elapsed_s,
    )
    muncher = MuncherController(random.Random(master.getrandbits(64)))
    ghosts = [
        GhostController(index, personality, random.Random(master.getrandbits(64)))
        for index, personality in enumerate((CHASER, AMBUSHER, PATROLLER), start=1)
    ]
    scene = GameScene(
        sim,
        [muncher, *ghosts],
        MazeMuncherRenderer(font),
        observer=observer,
        clock=clock,
    )
    return scene, sim
