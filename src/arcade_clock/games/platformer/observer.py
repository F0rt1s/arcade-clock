"""Platformer's JSONL event producer — wired by the choreographer."""
import logging

from arcade_clock.games.platformer.sim import (
    CoinCollected, EnemyStomped, FlagReached, PlatformerEvent, PlatformerState, RunnerDied,
)

log = logging.getLogger("clock.platformer")


def log_events(events: tuple[PlatformerEvent, ...], state: PlatformerState) -> None:
    for event in events:
        if isinstance(event, FlagReached):
            log.info("flag_reached", extra={"world_h": event.world_h, "world_m": event.world_m})
        elif isinstance(event, CoinCollected):
            log.info("coin_collected", extra={"second": event.second, "total": event.total})
        elif isinstance(event, EnemyStomped):
            log.info("enemy_stomped", extra={"x": round(event.x, 1)})
        elif isinstance(event, RunnerDied):
            log.info("runner_died", extra={"cause": event.cause})
