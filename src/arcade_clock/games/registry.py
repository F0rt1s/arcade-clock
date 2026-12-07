"""Game registry: scene name -> how to build (and safely run) that game.

Adding a game to the clock = one GameEntry here plus its games/<name>/
package. config validates scene names against this registry; M5 rotation
iterates it. Factories import lazily so validating a scene name never loads
a game stack. `required_fps` is the game's own constraint, declared where
the game is registered — the platform entry point enforces it without
knowing whose constraint it is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from arcade_clock.games.contract import Choreographer


def _pong() -> Choreographer[Any, Any, Any]:
    # Imported inside the factory, never at module scope: validating a scene
    # name must not drag in a game's stack (numpy, fonts, the sim).
    from arcade_clock.games.pong.choreographer import PongChoreographer

    return PongChoreographer()


def _breakout() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.breakout.choreographer import BreakoutChoreographer

    return BreakoutChoreographer()


def _platformer() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.platformer.choreographer import PlatformerChoreographer

    return PlatformerChoreographer()


def _asteroids() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.asteroids.choreographer import AsteroidsChoreographer

    return AsteroidsChoreographer()


def _maze_muncher() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.maze_muncher.choreographer import MazeMuncherChoreographer

    return MazeMuncherChoreographer()


def _gladius() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.gladius.choreographer import GladiusChoreographer

    return GladiusChoreographer()


def _invaders() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.invaders.choreographer import InvadersChoreographer

    return InvadersChoreographer()


def _frogger() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.frogger.choreographer import FroggerChoreographer

    return FroggerChoreographer()


def _dig_dug() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.dig_dug.choreographer import DigChoreographer

    return DigChoreographer()


def _bubble_bloom() -> Choreographer[Any, Any, Any]:
    from arcade_clock.games.bubble_bloom.choreographer import BubbleChoreographer

    return BubbleChoreographer()


@dataclass(frozen=True)
class GameEntry:
    build: Callable[[], Choreographer[Any, Any, Any]]
    title: str  # attract-card display name, e.g. "PLONK!"
    required_fps: int | None = None  # None: the game runs at any loop rate
    fps_reason: str = ""  # shown in the ConfigError when the rate mismatches
    splash: str | None = None  # optional 64x64 transition artwork filename
    splash_animation: str | None = None  # optional preloaded RGB frame archive


GAMES: dict[str, GameEntry] = {
    # Pong's planner quantizes every landing to a 1/30 s tick: 1/required_fps
    # IS planner.DT, and planner.py's DT comment explains why the failure at
    # any other rate is directional (below 30 fps a score can render BEFORE
    # the boundary). Change one, change both.
    "pong": GameEntry(
        _pong,
        title="PLONK!",
        splash="pong.png",
        required_fps=30,
        fps_reason="the rigging planner's tick is hardwired to 1/30 s",
    ),
    # Breakout prices every ghost's brick hit onto the same 1/30 s frame grid
    # before judging it against the landing window, so 1/required_fps IS
    # breakout/planner.py's DT, and that module's comment defers to this
    # entry for the guard. The failure is directional the same way: below
    # 30 fps a longer frame can show the wall clear BEFORE the boundary.
    "breakout": GameEntry(
        _breakout,
        title="BRICKTACULAR",
        splash="breakout.png",
        required_fps=30,
        fps_reason="the schedule controller's trip ETAs are planned on the 1/30 s tick",
    ),
    "platformer": GameEntry(
        _platformer,
        title="SIR PIXEL",
        splash="sir-pixel.png",
        required_fps=30,
        fps_reason="the route planner's arrival ETAs are planned on the 1/30 s tick",
    ),
    # Asteroids plans on the same grid for the same reason: every bullet ETA
    # and every per-second kill deadline is quantized to 1/30 s, and below
    # 30 fps a kill — the seconds register — can become visible early.
    "asteroids": GameEntry(
        _asteroids,
        title="METEORS",
        splash="asteroids.png",
        required_fps=30,
        fps_reason="bullet ETAs and kill pacing are planned on the 1/30 s tick",
    ),
    # Maze Muncher plans every dot arrival on the same 1/30 s grid, and its
    # tile edge is exactly ten of those ticks (EDGE_S = TILE_PX /
    # MUNCHER_SPEED = 1/3 s). At any other loop rate the ETAs quantize to a
    # grid the sim does not run on, and a clear can render before its
    # boundary — the one thing the clock may never do.
    "maze_muncher": GameEntry(
        _maze_muncher,
        title="MAZE MUNCHER",
        splash="maze-muncher.png",
        required_fps=30,
        fps_reason="dot-arrival ETAs are planned on the 1/30 s tick",
    ),
    "gladius": GameEntry(
        _gladius,
        title="GLADIUS",
        splash="gladius.png",
        required_fps=30,
        fps_reason="flight, boss damage, and minute delivery are planned on the 1/30 s tick",
    ),
    "invaders": GameEntry(
        _invaders,
        title="PIXEL INVASION",
        splash="pixel-invasion.png",
        required_fps=30,
        fps_reason="projectile and command-saucer delivery are planned on the 1/30 s tick",
    ),
    "frogger": GameEntry(
        _frogger,
        title="LILY CROSSING",
        splash="frogger.png",
        required_fps=30,
        fps_reason="log carry and joystick routes run on the 1/30 s tick",
    ),
    "dig_dug": GameEntry(
        _dig_dug,
        title="DEEP DIG",
        splash="deep-dig.png",
        splash_animation="deep-dig-animation.npz",
        required_fps=30,
        fps_reason="digging and rock-drop arrivals run on the 1/30 s tick",
    ),
    "bubble_bloom": GameEntry(
        _bubble_bloom,
        title="BUBBLE BLOOM",
        splash="bubble-bloom.png",
        splash_animation="bubble-bloom-animation.npz",
        required_fps=30,
        fps_reason="platform jumps, bubbles and camera easing run on the 1/30 s tick",
    ),
}


def scene_names() -> set[str]:
    # The [display] scene vocabulary: every game, the diagnostic pattern,
    # and "random" — resolved to a real game once at boot by the entry point.
    return set(GAMES) | {"test_pattern", "random"}
