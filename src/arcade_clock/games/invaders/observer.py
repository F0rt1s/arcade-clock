"""Structured game-local event logging for Pixel Invasion."""

from __future__ import annotations

import logging
from typing import assert_never

from arcade_clock.games.invaders.sim import (
    AlienDestroyed,
    BunkerDamaged,
    FormationCleared,
    InvasionReachedBase,
    InvadersEvent,
    InvadersState,
    PlayerDefeated,
    PlayerHit,
    PlayerRespawned,
    SaucerDamaged,
    SaucerDestroyed,
    SaucerEntered,
    WaveComplete,
)

log = logging.getLogger("clock.invaders")


def log_events(
    events: tuple[InvadersEvent, ...], state: InvadersState
) -> None:
    for event in events:
        if isinstance(event, AlienDestroyed):
            log.info(
                "alien_destroyed",
                extra={
                    "alien_id": event.alien_id,
                    "rank": event.rank,
                    "points": event.points,
                },
            )
        elif isinstance(event, PlayerHit):
            log.info("player_hit", extra={"lives": event.lives})
        elif isinstance(event, PlayerRespawned):
            log.info("player_respawned", extra={"lives": event.lives})
        elif isinstance(event, BunkerDamaged):
            log.info(
                "bunker_damaged",
                extra={
                    "bunker_id": event.bunker_id,
                    "removed_pixels": event.removed_pixels,
                },
            )
        elif isinstance(event, FormationCleared):
            log.info("formation_cleared", extra={"points": event.points})
        elif isinstance(event, SaucerEntered):
            log.info("saucer_entered", extra={"side": event.side})
        elif isinstance(event, SaucerDamaged):
            log.info(
                "saucer_damaged", extra={"remaining_hp": event.remaining_hp}
            )
        elif isinstance(event, SaucerDestroyed):
            log.info("saucer_destroyed", extra={"points": event.points})
        elif isinstance(event, WaveComplete):
            log.info(
                "wave_complete",
                extra={
                    "wave_h": event.wave_h,
                    "wave_m": event.wave_m,
                    "points": event.points,
                },
            )
        elif isinstance(event, PlayerDefeated):
            log.info("player_defeated")
        elif isinstance(event, InvasionReachedBase):
            log.info("invasion_reached_base")
        else:
            assert_never(event)
