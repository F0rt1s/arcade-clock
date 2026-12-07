"""Entry point: ``uv run arcade-clock`` or ``python -m arcade_clock``.

Startup order matters: bootstrap logging first so even config errors are
JSONL. One error boundary wraps init and loop — no traceback ever escapes
as plaintext, shutdown is always logged, the return value is the exit code.
"""

import logging
import platform
import random
import threading
from dataclasses import replace
from contextlib import ExitStack

from arcade_clock import __version__
from arcade_clock.cabinet import Cabinet
from arcade_clock.cards import load_splash
from arcade_clock.clock import WallClock
from arcade_clock.config import Config, ConfigError, load_config
from arcade_clock.control import ControlStore, ControlledScene, load_saved_settings
from arcade_clock.display.backend import MatrixBackend, select_driver
from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.registry import GAMES
from arcade_clock.faces import FACES, close_scene, enabled_faces
from arcade_clock.jsonl_logging import setup_logging
from arcade_clock.loop import install_signal_handlers, run
from arcade_clock.scenes.splash_preview import SplashPreviewScene
from arcade_clock.scenes.startup_splash import Scene, StartupSplashScene
from arcade_clock.scenes.test_pattern import ClockPatternScene
from arcade_clock.splash_animation import load_splash_animation


def _build_scene(cfg: Config) -> Scene:
    preview_key = cfg.display.splash_preview
    if preview_key:
        entry = GAMES[preview_key]
        if entry.splash is None:
            raise ConfigError(f"scene {preview_key!r} has no splash artwork")
        clock = WallClock(
            timezone=cfg.clock.timezone,
            time_scale=cfg.clock.time_scale,
            start_at=cfg.clock.start_at,
        )
        return SplashPreviewScene(
            preview_key,
            entry.title,
            load_splash(entry.splash),
            clock,
            animation=load_splash_animation(entry.splash_animation),
        )
    if cfg.display.scene == "test_pattern":
        return ClockPatternScene(Font.builtin("5x7"))
    drawn = cfg.display.scene == "random"
    # With rotation on, every registry game is reachable, so a rate that only
    # suits the configured scene is not enough: hours in, the cabinet rotates
    # to a game planning against a tick it never gets and quietly lies about
    # the time — nothing raises. Validate every pairing up front (spec §5).
    # A random scene is validated the same way, BEFORE the draw: any game can
    # be drawn, and a bad pairing should refuse every boot, not one boot in N.
    # Rotation off: only the chosen scene can ever run, so only it is checked.
    # Keep the supplied game registry authoritative for game metadata and draws.
    faces = {**GAMES, 'landscape': FACES['landscape']}
    roster = {key: faces[key] for key in enabled_faces(cfg, GAMES)}
    reachable = (
        roster if cfg.rotation.minutes > 0 or drawn
        else {cfg.display.scene: faces[cfg.display.scene]}
    )
    for name, entry in reachable.items():
        if entry.required_fps is not None and cfg.loop.fps != entry.required_fps:
            # A game that declares a rate plans real time against that tick;
            # running it at another rate lies about the time. Refuse the
            # pairing at the wiring seam — the reason is the game's own, from
            # its entry, and the name is the offender's, not the config's.
            raise ConfigError(
                f"[loop] fps must be {entry.required_fps} for scene "
                f"{name!r} ({entry.fps_reason}), got {cfg.loop.fps}"
            )
    if drawn:
        # Resolved ONCE, here: the cabinet and everything below see only a
        # real game name, so "random" cannot leak into rotation order, night
        # wake rebuilds, or logs that name the running game. Sorted so the
        # draw is over a stable ordering, not dict insertion order.
        choice = random.choice(sorted(roster))
        logging.getLogger("clock").info("scene_drawn", extra={"scene": choice})
        cfg = replace(cfg, display=replace(cfg.display, scene=choice))
    clock = WallClock(time_scale=cfg.clock.time_scale, start_at=cfg.clock.start_at, timezone=cfg.clock.timezone)
    if 'landscape' in reachable:
        from arcade_clock.face_runtime import FaceRuntime

        return FaceRuntime(cfg, clock)
    return Cabinet(cfg, clock, GAMES)


def main() -> int:
    setup_logging()  # bootstrap: stdout, INFO
    log = logging.getLogger("clock")
    exit_code = 0
    try:
        cfg = load_saved_settings(load_config(None))
        setup_logging(level=cfg.logging.level, file_path=cfg.logging.file or None)

        driver = select_driver(cfg.display.driver)
        scene: Scene = StartupSplashScene(_build_scene(cfg), __version__)
        backend = MatrixBackend(
            driver,
            cfg.display.brightness,
            gpio_slowdown=cfg.display.gpio_slowdown,
        )
        canvas = Canvas(hour_format=cfg.clock.hour_format)
        stop = threading.Event()
        install_signal_handlers(stop)

        log.info(  # first record of the run, before any per-scene logging
            "startup",
            extra={
                "version": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "driver": driver,
                "fps": cfg.loop.fps,
                "brightness": cfg.display.brightness,
                "scene": cfg.display.scene,
                "splash_preview": cfg.display.splash_preview,
                "time_scale": cfg.clock.time_scale,
                "start_at": cfg.clock.start_at,
            },
        )
        with ExitStack() as services:
            if cfg.web.enabled:
                from arcade_clock.web.server import ControlServer

                store = ControlStore(cfg)
                scene = ControlledScene(scene, store, backend, _build_scene)
                services.enter_context(ControlServer(store, host=cfg.web.host, port=cfg.web.port))
            services.callback(close_scene, scene)
            run(scene, backend, canvas, cfg.loop.fps, stop)
    except ConfigError:
        log.exception("config_error")
        exit_code = 2
    except KeyboardInterrupt:
        pass
    except Exception:
        log.exception("fatal_error")
        exit_code = 1
    finally:
        log.info("shutdown")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
