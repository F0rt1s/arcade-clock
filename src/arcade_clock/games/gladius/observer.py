"""Meaningful Gladius game events as exact JSONL logging payloads.

The observer receives no deadline or clock source. Delivery timing belongs
to the Director, so this module records only facts carried by an event or by
the post-tick displayed state. Routine enemy kills are intentionally quiet.
"""

from __future__ import annotations

import logging
from typing import assert_never

from .sim import (
    BarrierDestroyed,
    BossDefeated,
    CapsuleCollected,
    EnemyDestroyed,
    GladiusEvent,
    GladiusState,
    MiniLevelComplete,
    PowerActivated,
)

log = logging.getLogger("clock.gladius")


def log_events(
    events: tuple[GladiusEvent, ...], state: GladiusState
) -> None:
    for event in events:
        if isinstance(event, CapsuleCollected):
            log.info(
                "capsule_collected",
                extra={
                    "ordinal": event.ordinal,
                    "slot": event.slot.name.lower(),
                },
            )
        elif isinstance(event, PowerActivated):
            log.info(
                "power_activated",
                extra={
                    "slot": event.slot.name.lower(),
                    "option_count": event.option_count,
                },
            )
        elif isinstance(event, BarrierDestroyed):
            log.info(
                "barrier_destroyed",
                extra={
                    "display_hour": state.display_hour,
                    "display_minute": state.display_minute,
                },
            )
        elif isinstance(event, BossDefeated):
            log.info(
                "boss_defeated",
                extra={
                    "display_hour": state.display_hour,
                    "display_minute": state.display_minute,
                    "elapsed_s": state.elapsed_s,
                },
            )
        elif isinstance(event, MiniLevelComplete):
            log.info(
                "mini_level_complete",
                extra={
                    "completed_hour": event.completed_hour,
                    "completed_minute": event.completed_minute,
                    "next_hour": event.next_hour,
                    "next_minute": event.next_minute,
                },
            )
        elif isinstance(event, EnemyDestroyed):
            continue
        else:
            assert_never(event)
