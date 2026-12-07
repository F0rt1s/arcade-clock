"""Fixed-timestep main loop. Frame time = update + render + present (no sleep).

Pacing targets an absolute per-frame deadline rather than sleeping for the
measured remainder: sleep overshoot and bookkeeping are absorbed by the next
frame instead of being added to every frame, which would push sustained fps
structurally below the target.

Overruns are counted, never compensated with extra updates — for a clock,
skipping frames is worse than drifting one frame. After a stall the deadline
re-anchors to the current time, so the loop resumes at the target rate
instead of bursting through the frames it missed.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable

import numpy as np

_RING_SIZE = 512
_STATS_INTERVAL = 5.0

log = logging.getLogger("clock.loop")


def install_signal_handlers(stop: threading.Event) -> None:
    def _handler(signum, frame):
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):  # not main thread / unsupported signal
            log.warning("signal_handler_not_installed", extra={"signal": sig})


def run(scene, backend, canvas, fps: int, stop: threading.Event, *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        ring_size: int = _RING_SIZE) -> None:
    """Drive `scene.update(dt, directive) -> render(canvas) -> backend.present`.

    `scene` and `backend` are duck-typed; `canvas` is passed through to them.
    """
    budget = 1.0 / fps
    frame_times = np.zeros(ring_size)
    frames = 0
    overruns = 0
    stats_marker = clock()
    frames_at_marker = 0
    overruns_at_marker = 0
    deadline = stats_marker + budget  # absolute, so overhead cannot accumulate

    while not stop.is_set():
        start = clock()
        scene.update(budget, None)
        scene.render(canvas)
        backend.present(canvas)
        now = clock()
        work = now - start

        frame_times[frames % ring_size] = work
        frames += 1
        if work > budget:
            overruns += 1

        if now - stats_marker >= _STATS_INTERVAL:
            window = frame_times[: min(frames, ring_size)]
            elapsed = now - stats_marker
            log.info(
                "frame_stats",
                extra={
                    "fps": round((frames - frames_at_marker) / elapsed, 1),
                    "p50_ms": round(float(np.percentile(window, 50)) * 1000, 2),
                    "p95_ms": round(float(np.percentile(window, 95)) * 1000, 2),
                    "p99_ms": round(float(np.percentile(window, 99)) * 1000, 2),
                    "max_ms": round(float(window.max()) * 1000, 2),
                    "overruns": overruns - overruns_at_marker,  # per-interval, like fps
                },
            )
            stats_marker = now
            frames_at_marker = frames
            overruns_at_marker = overruns

        remaining = deadline - clock()
        if remaining > 0:
            sleep(remaining)
        # Advance to the next deadline, but never behind the current time: a
        # stalled frame is dropped, not repaid with a burst of short frames.
        deadline = max(deadline + budget, clock())
