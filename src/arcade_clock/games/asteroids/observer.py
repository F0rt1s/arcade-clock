"""Asteroids' JSONL event producer — wired into GameScene by the choreographer.

Game-local facts only (spec §7). The observer is handed events and the
post-tick state and nothing else — no clock, no directive, no deadline — so
there is no timing here to judge: how late a kill landed against its second
is the measurement harness's question, and it has the timestamps to answer
it. Every field below reads the EVENT rather than the state, because the
clear tick makes the two disagree: it rolls the wave counter and resets the
kill register inside the tick that landed the 60th kill.
"""

from __future__ import annotations

import logging
from typing import assert_never

from arcade_clock.games.asteroids.sim import (
    AsteroidDestroyed,
    AsteroidsEvent,
    AsteroidsState,
    ShipDestroyed,
    ShipRespawned,
    WaveCleared,
)

log = logging.getLogger("clock.asteroids")


def log_events(events: tuple[AsteroidsEvent, ...], state: AsteroidsState) -> None:
    """One record per event. `state` is unread on purpose (see the module
    docstring); it stays in the signature because it is the GameScene
    observer contract."""
    for event in events:
        if isinstance(event, AsteroidDestroyed):
            # The event's counter, not the state's: on the clear tick the
            # register has already reset to 0 and this kill was the 60th.
            log.info(
                "asteroid_destroyed",
                extra={"size": event.size, "kills": event.kills},
            )
        elif isinstance(event, WaveCleared):
            # The NEW counter — the minute the display just advanced to.
            log.info(
                "wave_cleared",
                extra={"wave_h": event.wave_h, "wave_m": event.wave_m},
            )
        elif isinstance(event, ShipDestroyed):
            log.info("ship_destroyed")
        elif isinstance(event, ShipRespawned):
            log.info("ship_respawned")
        else:
            # The static gate: a new event class fails mypy here rather than
            # falling silently out of the log.
            assert_never(event)
