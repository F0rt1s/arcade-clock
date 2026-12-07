"""The only module allowed to import rpi-rgb-led-matrix / RGBMatrixEmulator.

Also owns the emulator workarounds: enabling the browser tab
(open_immediately defaults to false in 0.19) and normalizing the RGBME
logger, which attaches a plaintext handler at import time.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
from pathlib import Path

from PIL import Image

from arcade_clock.display.framebuffer import Canvas


class BackendError(Exception):
    pass


def select_driver(configured: str) -> str:
    if configured == "emulator":
        return "emulator"
    try:
        importlib.import_module("rgbmatrix")
        return "hardware"
    except ImportError as e:
        if configured == "hardware":
            raise BackendError(
                "driver forced to 'hardware' but rgbmatrix is not installed"
            ) from e
        return "emulator"


def normalize_emulator_logging() -> None:
    logger = logging.getLogger("RGBME")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = True


def ensure_browser_opens(path: Path = Path("emulator_config.json")) -> None:
    # Internal import is version-locked behavior, acceptable inside this module.
    from RGBMatrixEmulator.internal.emulator_config import RGBMatrixEmulatorConfig

    original = None
    try:
        original = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        pass  # missing, corrupt or unreadable: rebuild from library defaults

    config = copy.deepcopy(
        original if isinstance(original, dict) else RGBMatrixEmulatorConfig.DEFAULT_CONFIG
    )
    browser = config.get("browser")
    if not isinstance(browser, dict):
        browser = {}
        config["browser"] = browser
    browser["open_immediately"] = True

    if config != original:  # write only when normalization changed something
        path.write_text(json.dumps(config, indent=4), encoding="utf-8")


def _create_matrix(driver: str, brightness: int, gpio_slowdown: int) -> object:
    if driver == "hardware":
        rgbmatrix = importlib.import_module("rgbmatrix")
        matrix_cls, options_cls = rgbmatrix.RGBMatrix, rgbmatrix.RGBMatrixOptions
    else:
        ensure_browser_opens()
        emulator = importlib.import_module("RGBMatrixEmulator")
        normalize_emulator_logging()
        matrix_cls, options_cls = emulator.RGBMatrix, emulator.RGBMatrixOptions

    options = options_cls()
    options.rows = 64
    options.cols = 64
    options.hardware_mapping = (
        "adafruit-hat-pwm" if driver == "hardware" else "adafruit-hat"
    )
    options.brightness = brightness
    if driver == "hardware":
        options.gpio_slowdown = gpio_slowdown
        # The matrix library otherwise changes root to ``daemon`` as soon as
        # the hardware is initialized.  This application is installed in a
        # uv environment below the invoking user's home and intentionally
        # imports game modules lazily, so that account cannot load the first
        # game (or a later rotated one).  Keep the process identity stable;
        # the dedicated clock is already launched explicitly with sudo.
        options.drop_privileges = False
    return matrix_cls(options=options)


class MatrixBackend:
    def __init__(
        self,
        driver: str,
        brightness: int,
        *,
        gpio_slowdown: int = 1,
        matrix: object | None = None,
    ) -> None:
        self.driver = driver
        self._matrix = (
            matrix
            if matrix is not None
            else _create_matrix(driver, brightness, gpio_slowdown)
        )
        self._offscreen = self._matrix.CreateFrameCanvas()

    def present(self, canvas: Canvas) -> None:
        self._offscreen.SetImage(Image.fromarray(canvas.buffer))
        self._offscreen = self._matrix.SwapOnVSync(self._offscreen)

    def set_brightness(self, brightness: int) -> None:
        """Apply panel brightness on the render thread without recreating it."""
        if isinstance(brightness, bool) or not isinstance(brightness, int) or not 0 <= brightness <= 100:
            raise ValueError("brightness must be an integer from 0 to 100")
        self._matrix.brightness = brightness
